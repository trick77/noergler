package review

import (
	"context"
	"fmt"
	"net/http"
	"slices"
	"time"

	"github.com/trick77/noergler/internal/bitbucket"
	"github.com/trick77/noergler/internal/inference"
	"github.com/trick77/noergler/internal/render"
	"github.com/trick77/noergler/internal/store"
	"github.com/trick77/ship/kit/logging"
)

// asPosted is a stored finding as the prompt lists it. The one conversion:
// what the prompt showed and what a claim is checked against must not drift.
func asPosted(f store.Finding) inference.PostedFinding {
	line := f.LineNumber
	p := inference.PostedFinding{
		ID: f.ID, FilePath: f.FilePath, LineNumber: &line, Severity: f.Severity, CommentText: f.CommentText,
	}
	if f.DisputeText != nil {
		p.Dispute = *f.DisputeText
	}
	// Settled on the PR: shown so it is not raised again, with no id, so it
	// can never be claimed fixed. A legacy row with no thread is out of the
	// summary but keeps its id: nothing was resolved, and a fix retires it.
	if f.ClosedAt != nil && f.BitbucketCommentID != nil {
		p.ID, p.Closed = 0, true
	}
	return p
}

// asFindings are stored findings as the PR summary lists them and the
// verdict counts them: still open, so still part of the PR.
func asFindings(stored []store.Finding) []inference.ReviewFinding {
	out := make([]inference.ReviewFinding, 0, len(stored))
	for _, f := range stored {
		out = append(out, inference.ReviewFinding{
			File: f.FilePath, Line: f.LineNumber, Severity: f.Severity, Comment: f.CommentText,
			Confidence: f.Confidence, Headline: f.Headline, Suggestion: f.Suggestion,
			Blocking: blockingOf(f), BlockingText: deref(f.BlockingRule), Category: f.Category,
		})
	}
	return out
}

// blockingOf is a stored finding's blocking outcome, "" for none.
func blockingOf(f store.Finding) inference.BlockingOutcome {
	if f.BlockingOutcome == nil {
		return ""
	}
	return inference.BlockingOutcome(*f.BlockingOutcome)
}

// closeThreads returns findings, in their order, with ClosedAt set on each
// whose Bitbucket thread is resolved or deleted, or whose blocking task is
// resolved: settled (user, 2026-10-28),
// out of the PR summary and its verdict, never posted again. Open = ClosedAt
// nil. A thread that cannot be read stays open, failing toward showing it.
// A row with no comment id (legacy) has no thread on the PR, so nobody can
// resolve it: closed here, for this call, or it would hold the verdict for
// the PR's life. posted counts the findings with a thread.
//
// Only a resolved thread is stamped, so a review never reads it again (a
// reopen is not noticed, accepted). A 404 is closed for this call only: a
// stamp on one would turn a passing Bitbucket fault into a finding settled
// for good, and a deleted thread costs one cheap 404 per review.
//
// One GET per unsettled finding, on the worker. limit > 0 reads at most
// that many, issues first (user, 2026-10-28: every review pays this, on the
// shared worker); the rest stay open unread, 0 reads all. handoff (the rare
// draft-to-ready) reads stamped threads too, and a reopened one loses its
// stamp, so the banner and the next review agree. A cancelled ctx stops the
// reads. Each outcome is one log line.
//
// A comment whose suggestion the author applied in Bitbucket is fixed,
// whatever its thread or task says (applied wins over closed): it leaves
// out and comes back in applied, AppliedAt set, as a fixed claim leaves
// existing. Bitbucket decides, so on any review, full ones included. Not
// stamped here (prepare has no run id yet): retireFixed stamps it, the
// handoff never does. A review never reads a stamped-closed row, so a
// suggestion applied after its thread was resolved and stamped stays
// closed (accepted); the handoff, which reads them, unstamps such a row so
// the next review retires it as applied.
func (r *Reviewer) closeThreads(ctx context.Context, key store.PRKey, prTag string, findings []store.Finding, limit int, handoff bool) (out, applied []store.Finding, posted int) {
	out = slices.Clone(findings)
	now := time.Now()
	var toRead []int // indexes into out, issues first when capped
	threadless := 0
	for i, f := range out {
		switch {
		case f.BitbucketCommentID == nil:
			out[i].ClosedAt = &now
			threadless++
		case f.ClosedAt == nil || handoff:
			posted++
			toRead = append(toRead, i)
		default:
			posted++
		}
	}
	if limit > 0 {
		slices.SortStableFunc(toRead, func(a, b int) int {
			return inference.SeverityRank(out[a].Severity) - inference.SeverityRank(out[b].Severity)
		})
	}
	unread, unreadable, resolved, deleted, reopened, unstamped := 0, 0, 0, 0, 0, 0
	var lastErr error
	for n, i := range toRead {
		if (limit > 0 && n >= limit) || ctx.Err() != nil {
			unread++
			continue
		}
		f := &out[i]
		c, err := r.bitbucket.FetchPRComment(ctx, key.Project, key.Repo, key.PRID, *f.BitbucketCommentID)
		switch {
		case bitbucket.Status(err) == http.StatusNotFound:
			f.ClosedAt = &now
			deleted++
		case err == nil && c.SuggestionApplied():
			f.AppliedAt = &now
			if f.ClosedAt != nil {
				// Stamped closed (read by the handoff only): unstamped, so
				// the next review reads it and retires it as applied. Covers
				// a reopened thread too.
				safeDBErr(ctx, r.log, "MarkFindingOpen", func() error { return r.store.MarkFindingOpen(ctx, f.ID) })
				unstamped++
			}
			f.ClosedAt = nil
			if c.ThreadResolved || taskDone(c) {
				// In memory only, never stamped: its thread or task is
				// settled on the PR already, so retireFixed resolves no task.
				f.ClosedAt = &now
			}
		case err == nil && (c.ThreadResolved || taskDone(c)):
			// A blocking task someone resolved is settled like a resolved
			// thread: the author dealt with it on purpose.
			if f.ClosedAt == nil {
				safeDBErr(ctx, r.log, "MarkFindingClosed", func() error { return r.store.MarkFindingClosed(ctx, f.ID) })
			}
			f.ClosedAt = &now
			resolved++
		case err == nil:
			if f.ClosedAt != nil {
				// Stamped, then reopened: open again, for every later review too.
				safeDBErr(ctx, r.log, "MarkFindingOpen", func() error { return r.store.MarkFindingOpen(ctx, f.ID) })
				reopened++
			}
			f.ClosedAt = nil
		case ctx.Err() == nil:
			f.ClosedAt = nil // fail toward showing it
			unreadable++
			lastErr = err
		default:
			unread++
		}
	}
	if resolved+deleted > 0 {
		r.log.InfoContext(ctx, fmt.Sprintf("%s: finding threads closed on the PR: %d resolved (settled), %d deleted",
			prTag, resolved, deleted))
	}
	if threadless > 0 {
		r.log.InfoContext(ctx, fmt.Sprintf("%s: %d finding(s) with no thread on the PR (legacy rows), left out of the summary", prTag, threadless))
	}
	if reopened > 0 {
		r.log.InfoContext(ctx, fmt.Sprintf("%s: %d settled finding thread(s) reopened on the PR, open again", prTag, reopened))
	}
	if unreadable > 0 {
		r.log.WarnContext(ctx, fmt.Sprintf("%s: %d finding thread(s) unreadable, kept open", prTag, unreadable), logging.Err(lastErr))
	}
	if unread > 0 {
		why := "a cancelled review"
		if limit > 0 {
			why = fmt.Sprintf("the %d-read limit or a cancelled review", limit)
		}
		r.log.InfoContext(ctx, fmt.Sprintf("%s: %d finding thread(s) not read (%s), kept open", prTag, unread, why))
	}
	kept := out[:0]
	for _, f := range out {
		if f.AppliedAt != nil {
			applied = append(applied, f)
		} else {
			kept = append(kept, f)
		}
	}
	switch {
	case len(applied) > 0 && handoff:
		r.log.InfoContext(ctx, fmt.Sprintf("%s: %d finding suggestion(s) applied on the PR, left for the next review to retire (%d unstamped from closed)",
			prTag, len(applied), unstamped))
	case len(applied) > 0:
		r.log.InfoContext(ctx, fmt.Sprintf("%s: %d finding suggestion(s) applied on the PR, fixed", prTag, len(applied)))
	}
	return kept, applied, posted
}

// openOnly is the findings closeThreads left open.
func openOnly(findings []store.Finding) []store.Finding {
	out := make([]store.Finding, 0, len(findings))
	for _, f := range findings {
		if f.ClosedAt == nil {
			out = append(out, f)
		}
	}
	return out
}

// validateFixed checks the model's `fixed` claims against the findings the
// prompt listed by id and logs every refused one. A wrong "fixed" resolves
// the thread on a live bug, so a claim needs a changed line of the
// finding's own file (inference.ValidateFixed).
func (r *Reviewer) validateFixed(ctx context.Context, plan *reviewPlan, claims []inference.FixedClaim) []store.Finding {
	if len(claims) == 0 {
		return nil
	}
	var sent []inference.PostedFinding
	byID := map[int64]store.Finding{}
	for _, f := range plan.existing {
		if plan.listed[f.ID] {
			sent = append(sent, asPosted(f))
			byID[f.ID] = f
		}
	}
	v := inference.ValidateFixed(claims, sent, plan.anchors)
	for _, d := range v.Dropped {
		r.log.InfoContext(ctx, fmt.Sprintf("%s: fixed claim %s not accepted (%s)", plan.prTag, d.Claim.ID, d.Reason))
	}
	out := make([]store.Finding, 0, len(v.Kept))
	for _, k := range v.Kept {
		out = append(out, byID[k.Finding.ID])
	}
	return out
}

// splitApplied parts the plan's earlier findings into the ones whose
// suggestion closeThreads read applied and the rest.
func splitApplied(existing []store.Finding) (applied, rest []store.Finding) {
	for _, f := range existing {
		if f.AppliedAt != nil {
			applied = append(applied, f)
		} else {
			rest = append(rest, f)
		}
	}
	return applied, rest
}

// withoutFixed is existing less the findings this run retires.
func withoutFixed(existing, fixed []store.Finding) []store.Finding {
	if len(fixed) == 0 {
		return existing
	}
	gone := make(map[int64]bool, len(fixed))
	for _, f := range fixed {
		gone[f.ID] = true
	}
	out := make([]store.Finding, 0, len(existing))
	for _, f := range existing {
		if !gone[f.ID] {
			out = append(out, f)
		}
	}
	return out
}

// retireFixed closes the threads of the earlier findings validateFixed
// accepted: a reply, then the resolve, in that order, because Bitbucket
// takes no reply on a resolved thread, and the resolve only after the reply
// landed, so no thread is closed without saying why. Neither failing fails
// the run.
//
// The row is stamped whatever Bitbucket answered. Decided: no later run can
// retry, because the next push's diff no longer holds the fix, so an
// unstamped row would only dedup a real recurrence for the life of the PR.
// A failed reply leaves an open thread on fixed code, and the log says so.
//
// A finding noergler committed itself at the author's request is stamped
// only: its thread already says "Applied in", and it stays open so the
// author resolves it once they have looked at the change (user, 2026-11-13).
// Its blocking task is resolved all the same: the stamped row leaves every
// later review, so a task left open would hold the merge unseen, out of
// the summary and past a removed rule.
//
// A finding whose suggestion the author applied in Bitbucket (AppliedAt,
// closeThreads) is the same: stamped applied, no reply, thread left open,
// its task resolved.
func (r *Reviewer) retireFixed(ctx context.Context, plan *reviewPlan, fixed []store.Finding, runID int64) {
	for _, f := range fixed {
		replied, resolved := false, false
		if f.AppliedAt != nil {
			// ClosedAt: closeThreads read the task done already.
			if f.IsTask() && r.tasksOn() && f.BitbucketCommentID != nil && f.ClosedAt == nil {
				if err := r.bitbucket.ResolveTask(ctx, plan.project, plan.repo, plan.prID, *f.BitbucketCommentID); err != nil {
					r.log.WarnContext(ctx, fmt.Sprintf("%s: resolving the applied finding's task %d failed, it holds the merge until a person resolves it",
						plan.prTag, *f.BitbucketCommentID), logging.Err(err))
				} else {
					resolved = true
				}
			}
			safeDBErr(ctx, r.log, "MarkFindingApplied", func() error { return r.store.MarkFindingApplied(ctx, f.ID, runID) })
			r.log.InfoContext(ctx, fmt.Sprintf("%s: finding %d retired: suggestion applied (%s:%d, %s), thread left open, task resolved %s",
				plan.prTag, f.ID, f.FilePath, f.LineNumber, f.Severity, yesNo(resolved)))
			continue
		}
		if f.BotFixCommit != nil {
			if f.IsTask() && r.tasksOn() && f.BitbucketCommentID != nil {
				if err := r.bitbucket.ResolveTask(ctx, plan.project, plan.repo, plan.prID, *f.BitbucketCommentID); err != nil {
					r.log.WarnContext(ctx, fmt.Sprintf("%s: resolving the bot-fixed finding's task %d failed, it holds the merge until a person resolves it",
						plan.prTag, *f.BitbucketCommentID), logging.Err(err))
				} else {
					resolved = true
				}
			}
			safeDBErr(ctx, r.log, "MarkFindingFixed", func() error { return r.store.MarkFindingFixed(ctx, f.ID, runID) })
			r.log.InfoContext(ctx, fmt.Sprintf("%s: earlier finding on %s:%d (%s) fixed by noergler's commit %s: thread left open, task resolved %s",
				plan.prTag, f.FilePath, f.LineNumber, f.Severity, render.ShortSHA(*f.BotFixCommit, 8), yesNo(resolved)))
			continue
		}
		if cid := f.BitbucketCommentID; cid != nil {
			reply := plan.lang.Pick("Behoben in `", "Fixed in `") + render.ShortSHA(plan.sourceCommit, 8) + "`."
			if posted, err := r.bitbucket.ReplyToComment(ctx, plan.project, plan.repo, plan.prID, *cid, reply); err != nil {
				// Usually the author resolved the thread already: Bitbucket
				// takes no reply on a resolved one.
				if bitbucket.ThreadResolved(err) {
					r.log.InfoContext(ctx, plan.prTag+": reply on a fixed finding not posted: thread resolved already")
				} else {
					r.log.WarnContext(ctx, plan.prTag+": reply on a fixed finding failed", logging.Err(err))
				}
			} else {
				replied = true
				r.recordBotReply(ctx, plan.key, posted, store.BotReplyFixed)
			}
			// A blocking task is done, not a thread resolved: that is what
			// lifts the merge check, so it is resolved even when the reply
			// failed: the row is stamped below either way, and a task left
			// open would hold the merge with no review ever reading it
			// again. Tasks off, no task call: the thread is resolved and
			// the task stays for a person.
			task := f.IsTask() && r.tasksOn()
			switch {
			case task:
				if err := r.bitbucket.ResolveTask(ctx, plan.project, plan.repo, plan.prID, *cid); err != nil {
					r.log.WarnContext(ctx, fmt.Sprintf("%s: resolving the fixed finding's task %d failed, it holds the merge until a person resolves it",
						plan.prTag, *cid), logging.Err(err))
				} else {
					resolved = true
				}
			case replied:
				if err := r.bitbucket.ResolveCommentThread(ctx, plan.project, plan.repo, plan.prID, *cid); err != nil {
					r.log.WarnContext(ctx, plan.prTag+": resolving a fixed finding's thread failed", logging.Err(err))
				} else {
					resolved = true
				}
			}
		}
		safeDBErr(ctx, r.log, "MarkFindingFixed", func() error { return r.store.MarkFindingFixed(ctx, f.ID, runID) })
		r.log.InfoContext(ctx, fmt.Sprintf("%s: earlier finding on %s:%d (%s) fixed: reply posted %s, thread resolved %s",
			plan.prTag, f.FilePath, f.LineNumber, f.Severity, yesNo(replied), yesNo(resolved)))
	}
}

func yesNo(b bool) string {
	if b {
		return "yes"
	}
	return "no"
}
