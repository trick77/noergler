package review

import (
	"context"
	"fmt"
	"net/http"
	"slices"
	"strings"
	"time"

	"github.com/trick77/noergler/internal/bitbucket"
	"github.com/trick77/noergler/internal/inference"
	"github.com/trick77/noergler/internal/store"
	"github.com/trick77/ship/kit/logging"
)

// Blocking rules (user, 2026-11-15): AGENTS.md marks a rule `[blocking]`
// (inference.ExtractBlockingRules), the model names the rule a finding
// violates, and code decides: a finding that passes inference.CheckBlocking
// is posted as a Bitbucket task on its line, which blocks the merge where
// the repo's "incomplete tasks" merge check is on. Everything else stays a
// plain comment, never dropped. At most inference.MaxBlockingTasks tasks a
// review; with the instance's or the team's task switch off, none at all
// and no task call (tasksOn).
//
// A task is a finding: deduped like one, so a task the author resolved is
// never posted again; settled once resolved, like a resolved thread
// (closeThreads); resolved by noergler when a fixed claim retires it
// (retireFixed) or its rule is gone from AGENTS.md (retireRemovedRules). A
// dispute in the thread changes nothing: author text is intent, never
// evidence.

// decideBlocking settles the model's blocking claims on the findings this
// run may post: a claim CheckBlocking accepts is a task for now; capTasks
// then applies the cap and the switches, before the sort, so the sort puts
// only a real task first among its severity and the comment cap never cuts
// it for a plain finding.
func decideBlocking(findings []inference.ReviewFinding, rules []inference.BlockingRule) []inference.ReviewFinding {
	out := slices.Clone(findings)
	for i := range out {
		if !out[i].Marked() {
			continue
		}
		rule, outcome, _ := inference.CheckBlocking(out[i], rules)
		out[i].Blocking = outcome
		if rule != nil {
			out[i].BlockingText = rule.Text
		}
	}
	return out
}

// capTasks downgrades the tasks past inference.MaxBlockingTasks, or every
// one when tasks are off. In the model's order, which is post order among
// tasks: every task is an `issue`, and the sort is stable.
func capTasks(findings []inference.ReviewFinding, tasksOn bool) {
	n := 0
	for i := range findings {
		if !findings[i].IsTask() {
			continue
		}
		switch {
		case !tasksOn:
			findings[i].Blocking = inference.BlockingTasksOff
		case n == inference.MaxBlockingTasks:
			findings[i].Blocking = inference.BlockingCap
		default:
			n++
		}
	}
}

// logBlocking writes one line per finding the model marked that this run
// tried to post (user, 2026-11-15: the threshold is to be tuned on these):
// rule, confidence and outcome. logBlockingNotPosted covers the rest, so
// every claim gets its line, and its entry on the run page (d).
func (r *Reviewer) logBlocking(ctx context.Context, d *store.Pipeline, findings []inference.ReviewFinding, ids []int) {
	for i, f := range findings {
		posted, code := "posted", "posted"
		if ids[i] == 0 {
			posted, code = "not posted (failed)", "failed"
		}
		r.logClaim(ctx, d, f, posted, code)
	}
}

// notPostedWhy is the log wording of a claim that never reached the post,
// by its run page code.
var notPostedWhy = map[string]string{
	"repeat":  "a repeat of an earlier finding",
	"cut":     "over the comment cap",
	"dropped": "dropped by validation",
}

// logBlockingNotPosted is logBlocking for marked findings that never reached
// the post: dropped by validation, repeats, cut by the comment cap (code,
// a key of notPostedWhy).
func (r *Reviewer) logBlockingNotPosted(ctx context.Context, d *store.Pipeline, findings []inference.ReviewFinding, code string) {
	for _, f := range findings {
		r.logClaim(ctx, d, f, "not posted ("+notPostedWhy[code]+")", code)
	}
}

// logClaim is one marked finding's line, after decideBlocking, and its
// claim on the run page's record.
func (r *Reviewer) logClaim(ctx context.Context, d *store.Pipeline, f inference.ReviewFinding, posted, code string) {
	if !f.Marked() {
		return
	}
	if d != nil && d.Blocking != nil {
		d.Blocking.Claims = append(d.Blocking.Claims, store.BlockingClaimFact{
			File: f.File, Line: f.Line, Rule: strings.TrimSpace(*f.BlockingRule), RuleText: f.BlockingText,
			Severity: f.Severity, Confidence: f.Confidence, Outcome: string(f.Blocking), Posted: code,
		})
	}
	outcome, rule := f.Blocking, f.BlockingText
	switch {
	case rule == "":
		rule = "unknown id " + strings.TrimSpace(*f.BlockingRule)
	case outcome == inference.BlockingUnknownRule:
		// A known rule refused as unknown: a nested file's rule that does
		// not cover this file (CheckBlocking).
		rule += " (its rules file does not cover " + f.File + ")"
	}
	conf := "none"
	if f.Confidence != nil {
		conf = fmt.Sprint(*f.Confidence)
	}
	r.log.InfoContext(ctx, "blocking claim", "file", f.File, "line", f.Line, "severity", f.Severity,
		"confidence", conf, "posted", posted, "outcome", string(outcome), "rule", rule)
}

// taskDone reports a task (a BLOCKER comment) someone resolved: settled,
// like a resolved thread.
func taskDone(c *bitbucket.Comment) bool {
	return c.Severity == "BLOCKER" && c.State == "RESOLVED"
}

// retireRemovedRules resolves the open tasks whose rule AGENTS.md no longer
// marks: the rule does not block anymore, so neither may its task. The
// finding is settled with it, as when a person resolves the task. Only
// when tasks are on and AGENTS.md was read for sure (known): a fetch that
// failed reads as no rules and would resolve every task. rootMarked holds
// the root's marked rule texts, those past the cap too: a rule pushed past
// it is still marked, and its task stays.
//
// A task's rule came from the root or from an AGENTS.md above its file;
// the row keeps the text only. So a text the root does not mark is looked
// for in the files above the task's file at the PR head (stillMarked:
// memoized probes, mostly no call), and only those: the same text in a
// sibling module's file does not cover it. Anything not known for sure
// (a failed read, a file over the byte cap, a cancelled run) keeps the
// task: missing information is no removal.
//
// name is the run's rules file name, the one the target was read under.
func (r *Reviewer) retireRemovedRules(ctx context.Context, key store.PRKey, commit, name string, existing []store.Finding,
	rootMarked map[string]bool, known bool) []store.Finding {
	if !r.tasksOn() || !known {
		return existing
	}
	out := slices.Clone(existing)
	now := time.Now()
	for i := range out {
		f := &out[i]
		if f.ClosedAt != nil || !f.IsTask() || f.BitbucketCommentID == nil || f.BlockingRule == nil ||
			rootMarked[inference.NormalizeRule(*f.BlockingRule)] {
			continue
		}
		if marked, why := r.stillMarked(ctx, key, commit, name, f.FilePath, inference.NormalizeRule(*f.BlockingRule)); marked || why != "" {
			if why != "" {
				r.log.InfoContext(ctx, "blocking task's rule kept", "task_id", *f.BitbucketCommentID,
					"file", f.FilePath, "line", f.LineNumber, "rule", *f.BlockingRule, "reason", why)
			}
			continue
		}
		err := r.bitbucket.ResolveTask(ctx, key.Project, key.Repo, key.PRID, *f.BitbucketCommentID)
		switch {
		case bitbucket.Status(err) == http.StatusNotFound:
			// Deleted: closed for this run, never stamped, as closeThreads does.
			f.ClosedAt = &now
			r.log.InfoContext(ctx, "blocking task's rule removed, the task is deleted already", "task_id", *f.BitbucketCommentID,
				"file", f.FilePath, "line", f.LineNumber, "rules_file", name)
		case err != nil:
			r.log.WarnContext(ctx, "blocking task's rule removed, resolve failed, tried again next run", "task_id", *f.BitbucketCommentID,
				"file", f.FilePath, "line", f.LineNumber, "rules_file", name, logging.Err(err))
		default:
			// Settled, and marked so the violation, if the model reports it
			// under the rule's new wording, is posted as a task again
			// rather than held back as a repeat (dedupe).
			safeDBErr(ctx, r.log, "MarkRuleRemoved", func() error { return r.store.MarkRuleRemoved(ctx, f.ID) })
			removed := string(inference.BlockingRuleRemoved)
			f.ClosedAt, f.BlockingOutcome = &now, &removed
			r.log.InfoContext(ctx, "blocking task resolved, its rule was removed", "task_id", *f.BitbucketCommentID,
				"file", f.FilePath, "line", f.LineNumber, "rules_file", name, "rule", *f.BlockingRule)
		}
	}
	return out
}

// stillMarked reports whether an AGENTS.md below the root that covers file
// marks text at commit. why is non-empty when that is not known for sure:
// then the task stays, whatever marked says. Rows written before paths were
// resolved keep the model's a/ or b/ prefix (inference.ShownPath), and a
// real top-level a/ or b/ directory keeps it too: both readings are
// probed, the rule kept if either marks it.
func (r *Reviewer) stillMarked(ctx context.Context, key store.PRKey, commit, name, file, text string) (marked bool, why string) {
	if commit == "" {
		return false, "no PR head to read its " + name + " files at"
	}
	files := []string{file}
	if s := inference.StripSidePrefix(file); s != file {
		files = append(files, s)
	}
	// Probed, never searched (nestedDirs): a search answer that missed a
	// file would resolve the task.
	nested, left, incomplete := r.lookupNested(ctx, key.Project, key.Repo, commit, "", name, files, true)
	switch {
	case ctx.Err() != nil:
		return false, "run cancelled"
	case incomplete != "":
		return false, name + " files above the file not all read (" + incomplete + ")"
	case len(left) > 0:
		return false, left[0].Path + " left out (" + left[0].Reason + ")"
	}
	sources := make([]inference.RuleSource, 0, len(nested))
	for _, n := range nested {
		sources = append(sources, inference.RuleSource{Dir: n.Dir, Text: n.Content})
	}
	rules, over := inference.ExtractBlockingRulesFrom(sources)
	for _, rule := range rules {
		if rule.Text == text {
			return true, ""
		}
	}
	return slices.Contains(over, text), ""
}

// targetAgentsMD is the target branch's AGENTS.md, where the blocking rules
// come from: a PR that deletes a marker must not unblock itself, and one
// that adds a rule gets it once merged. read is how it went, the run
// page's vocabulary: "ok", "missing" (a 404: no AGENTS.md there) or
// "unreadable" (any other failure, no branch included). Only "unreadable"
// is unknown: an unread file is no proof a rule left.
// Read on every review, tasks on or off: the rules also go to the prompt.
//
// name is the run's rules file name (the team's choice): renamed before the
// file is, a 404 here resolves the open blocking tasks as a deleted file
// would (user, 2026-11-23: documented, not prevented).
func (r *Reviewer) targetAgentsMD(ctx context.Context, project, repo, branch, name string) (body, read string) {
	if branch == "" {
		return "", rootUnreadable
	}
	body, err := r.bitbucket.FetchFileContent(ctx, project, repo, branch, name)
	switch {
	case bitbucket.Status(err) == http.StatusNotFound:
		return "", rootMissing
	case err != nil:
		if ctx.Err() == nil {
			r.log.WarnContext(ctx, "rules file of the target branch unreadable: no blocking rules this review, no task resolved for a removed one",
				"rules_file", name, "branch", branch, logging.Err(err))
		}
		return "", rootUnreadable
	}
	return body, rootOK
}

// How the target's rules file read (store.BlockingFacts.RootRead).
const (
	rootOK         = "ok"
	rootMissing    = "missing"
	rootUnreadable = "unreadable"
)

// blockingRules reads the review's rules off the target branch's root
// AGENTS.md and the nested ones the PR head carries (in path order), root
// first, and logs them: one line every review, none found included, so a
// rule that "does not block" shows whether it was read at all. A nested
// file's rules are read at the PR head, not
// the target: no Bitbucket call beyond the ones the prompt made, and a PR
// that deletes its own nested rule unblocks itself, accepted (user,
// 2026-11-22: "das ist jetzt wirklich nicht wichtig"). rootMarked is every
// rule text the root marks exactly as BlockingRule.Text holds it
// (normalized and capped, so the stored BlockingRule of a finding
// matches), past the cap too, for retireRemovedRules. facts is the run
// page's record of them, its claims still to come (logClaim).
func (r *Reviewer) blockingRules(ctx context.Context, name, branch, read, agentsMD string, nested []nestedAgentsMD) (rules []inference.BlockingRule, rootMarked map[string]bool, facts *store.BlockingFacts) {
	sources := []inference.RuleSource{{Text: agentsMD}}
	for _, n := range nested {
		sources = append(sources, inference.RuleSource{Dir: n.Dir, Text: n.Content})
	}
	rules, over := inference.ExtractBlockingRulesFrom(sources)
	// Claims stay nil (null) until the model answered (post): a run that
	// failed or timed out never says the model tied nothing to a rule.
	facts = &store.BlockingFacts{Branch: branch, RootRead: read, Rules: []store.BlockingRuleFact{}, Over: len(over)}
	root := 0
	for _, rule := range rules {
		fact := store.BlockingRuleFact{ID: rule.ID, Text: rule.Text, Dir: rule.Dir}
		if rule.Dir == "" {
			root++
		} else {
			fact.Path = rule.Dir + name
		}
		facts.Rules = append(facts.Rules, fact)
	}
	r.log.InfoContext(ctx, "blocking rules read", "count", len(rules), "root_count", root, "nested_count", len(rules)-root,
		"rules_file", name, "branch", branch, "root_read", read)
	for _, rule := range rules {
		if rule.Dir != "" {
			r.log.InfoContext(ctx, "nested blocking rule covers its directory only",
				"rule_id", rule.ID, "rules_file", rule.Dir+name, "dir", rule.Dir, "rule", rule.Text)
		}
	}
	if len(over) > 0 {
		r.log.InfoContext(ctx, "[blocking] rules past the cap left plain guidelines",
			"count", len(over), "limit", inference.MaxBlockingRules)
	}
	// The root's alone: a nested rule's task is judged by the files above
	// its own file (retireRemovedRules).
	rootRules, rootOver := inference.ExtractBlockingRules(agentsMD)
	rootMarked = make(map[string]bool, len(rootRules)+len(rootOver))
	for _, rule := range rootRules {
		rootMarked[rule.Text] = true
	}
	for _, text := range rootOver {
		rootMarked[text] = true
	}
	return rules, rootMarked, facts
}
