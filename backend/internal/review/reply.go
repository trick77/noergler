package review

import (
	"context"
	"fmt"
	"net/http"
	"strings"

	"github.com/trick77/noergler/internal/bitbucket"
	"github.com/trick77/noergler/internal/httpstats"
	"github.com/trick77/noergler/internal/inference"
	"github.com/trick77/noergler/internal/lang"
	"github.com/trick77/noergler/internal/store"
	"github.com/trick77/noergler/internal/webhook"
	"github.com/trick77/ship/kit/logging"
)

// Caps on what a finding reply carries and posts. The excerpt is context for
// one finding, not a review.
const (
	replyExcerptLines = 40
	replyExcerptRunes = 20_000
	replyTextRunes    = 2_000
	replyPostRunes    = 1_500
	// disputeTextRunes is what the previously-posted block renders of it.
	disputeTextRunes = 300
)

// HandleFindingReply answers the PR author's reply on the thread of one of
// noergler's inline findings: one call, one reply, once per finding.
//
// Only the author's: the feature is the author's case for or against a
// finding, and a reviewer's reply used up the one answer before the author
// could make it. Anyone else's @mention goes to the Q&A.
//
// handled is false when the reply is not this handler's: the thread is no
// finding's, or an @mention is better
// answered by the mention path (a review keyword, another replier, a closed
// PR, a thread answered already). The route then hands an @mention to
// HandleMention. handedOff reports, like the staged review, that the gateway
// call went to the inference pool and the posting comes back to the worker,
// so the PR's queue hold must outlive this job.
//
// A dispute never resolves or withdraws the finding: the author resolves the
// thread. It is stored, and later prompts show it beside the finding so the
// issue is not raised again. The reply is author text: intent, never
// evidence, never a reason to drop a finding.
func (r *Reviewer) HandleFindingReply(ctx context.Context, payload *webhook.Payload, team string, sched Scheduler) (handled, handedOff bool) {
	comment := payload.Comment
	if comment == nil || payload.CommentParentID == 0 {
		return false, false
	}
	bot := r.bitbucket.BotUsername()
	// Our own replies ("Fixed in ...") come back as comment events too.
	if strings.EqualFold(comment.Author.Name, bot) {
		return true, false
	}
	text := strings.TrimSpace(comment.Text)
	mentioned := mentionsBot(text, bot)
	ctx, key, prTag, ok := prContext(ctx, payload)
	if !ok {
		r.log.ErrorContext(ctx, "Could not extract project/repo from webhook payload")
		return !mentioned, false
	}
	pr := payload.PullRequest
	author := pr.Author.User.Name
	// Nothing is answered on a closed PR: the free check, before any DB
	// read on the single worker. Excluded by design, not refused, so Debug.
	if pr.State != "" && pr.State != "OPEN" {
		r.log.DebugContext(ctx, fmt.Sprintf("%s: reply under comment %d not answered: PR is %s", prTag, payload.CommentParentID, pr.State))
		return !mentioned, false
	}
	// A reply on the summary, or directly under any reply the bot posted,
	// is addressed to the bot: answered like a mention, from anyone (user,
	// 2026-10-19 and 2026-10-22). A mention there is one already. Two DB
	// reads on the worker for every plain reply, accepted: replies are rare
	// next to reviews. Not on an ignored PR: a plain reply never brings a
	// PR back, only an @mention does (decided), so an unread state answers
	// nothing rather than let HandleMention reactivate.
	var st *store.SkipState
	// f is set here when the reply is the PR author's under noergler's own
	// answer on a finding's thread: "ok, fix it" lands there more often
	// than under the finding itself (user, 2026-11-13).
	var f *store.Finding
	underAnswer := false
	isAuthor := author != "" && strings.EqualFold(comment.Author.Name, author)
	if !mentioned {
		st = safeDB(ctx, r.log, "GetSkipState", func() (*store.SkipState, error) {
			return r.store.GetSkipState(ctx, key)
		})
		if st != nil && st.Summary != nil && st.Summary.ID == payload.CommentParentID {
			r.log.InfoContext(ctx, prTag+": reply on the summary, answered like a mention")
			return true, r.HandleMention(ctx, payload, team, sched)
		}
	}
	if b := safeDB(ctx, r.log, "BotReplyByComment", func() (*store.BotReply, error) {
		return r.store.BotReplyByComment(ctx, key, payload.CommentParentID)
	}); b != nil {
		// The author under noergler's answer on a finding's thread goes on
		// as a reply on that finding, mention or not, so a fix request
		// there is heard; anyone else, and a finding fixed or gone, is a
		// Q&A. Read for a mention too: before, a mention there never
		// reached this, the parent being no finding.
		if isAuthor && b.Kind == store.BotReplyReply && b.FindingID != 0 {
			f = safeDB(ctx, r.log, "FindingByID", func() (*store.Finding, error) {
				return r.store.FindingByID(ctx, key, b.FindingID)
			})
		}
		switch {
		case f != nil:
			underAnswer = true
			r.log.InfoContext(ctx, fmt.Sprintf("%s: author's reply on noergler's answer, answered as a reply on its finding", prTag))
		case mentioned:
			// A mention under any other bot reply is the mention path's.
			return false, false
		case st == nil || st.SummaryDeleted():
			// A stopped PR still answers questions; it stays stopped, since
			// only a review request resumes it.
			r.log.InfoContext(ctx, fmt.Sprintf("%s: reply on noergler's %s answer not answered: PR is ignored or its state unread", prTag, b.Kind))
			return true, false
		default:
			r.log.InfoContext(ctx, fmt.Sprintf("%s: reply on noergler's %s answer, answered like a mention", prTag, b.Kind))
			return true, r.HandleMention(withParentBotReply(ctx, payload.CommentParentID, b), payload, team, sched)
		}
		// A plain reply under noergler's answer on an ignored PR is not
		// answered either: a plain reply never brings a PR back.
		if !mentioned && (st == nil || st.SummaryDeleted()) {
			r.log.InfoContext(ctx, prTag+": reply on noergler's finding answer not answered: PR is ignored or its state unread")
			return true, false
		}
	}
	// A reviewer-to-reviewer exchange under a finding is no event. An order
	// to change the PR there, straight under noergler's finding, is
	// addressed to it: told kindly that only the author may (authoronly.go).
	// A mention goes on to the mention path, which tells the same.
	if !isAuthor {
		// Never on a PR left alone: a plain reply there is not answered.
		if !mentioned && st != nil && !st.SummaryDeleted() && changeRequest(text) && safeDB(ctx, r.log, "FindingByComment", func() (*store.Finding, error) {
			return r.store.FindingByComment(ctx, key, payload.CommentParentID)
		}) != nil {
			r.log.InfoContext(ctx, prTag+": change asked under a finding by someone other than the PR's author: told only the author may")
			r.reply(ctx, key.Project, key.Repo, pr.ID, comment.ID, authorOnlyReply(r.languageFor(ctx, comment.Author.Name)))
			r.recordEngagement(ctx, key, comment.ID, store.EngagementReply, store.EngagementAuthorOnly)
			return true, false
		}
		r.log.DebugContext(ctx, fmt.Sprintf("%s: reply under comment %d not answered: not the PR's author", prTag, payload.CommentParentID))
		return !mentioned, false
	}
	// Only a reply directly under a finding's comment, or under noergler's
	// answer there, is found: Bitbucket sends the immediate parent, and a
	// reply nested deeper names that reply. Known limit, accepted: walking
	// the thread for every reply costs a fetch per comment.
	if f == nil {
		f = safeDB(ctx, r.log, "FindingByComment", func() (*store.Finding, error) {
			return r.store.FindingByComment(ctx, key, payload.CommentParentID)
		})
	}
	if f == nil {
		r.log.DebugContext(ctx, fmt.Sprintf("%s: reply under comment %d is not on a finding thread", prTag, payload.CommentParentID))
		return false, false
	}
	where := fmt.Sprintf("%s:%d", f.FilePath, f.LineNumber)
	// Refused on a finding thread: without a mention the reply goes
	// unanswered and says why; a mention goes on to the Q&A.
	notAnswered := func(why string) (bool, bool) {
		if mentioned {
			return false, false
		}
		r.log.InfoContext(ctx, fmt.Sprintf("%s: reply on finding %s not answered: %s", prTag, where, why))
		return true, false
	}
	if mentioned {
		text = extractQuestion(text, bot)
	}
	trigger := engagementTrigger(comment.Text, bot)
	// "behebe den Merge-Konflikt" under a finding is the PR's conflict, not
	// this finding: the mention path's, before the model could read it as
	// a fix request. The author's plain reply too (only the author's
	// reaches here).
	if conflictRequest(text) {
		if mentioned {
			return false, false
		}
		return true, r.HandleMention(ctx, payload, team, sched)
	}
	// "english" under a finding sets the author's language, even on a
	// thread answered already: a command, not a reply, so it stamps nothing.
	// Without a mention it obeys what a plain reply obeys: the bot does not
	// post on a PR it was told to leave alone.
	if l, ok := languageKeyword(text); ok {
		if !mentioned {
			// Under noergler's own answer the reply is addressed to the bot,
			// as the Q&A took it before: no author-list gate there.
			if auto, _ := r.autoReviewDecision(author); !auto && !underAnswer {
				return notAnswered("language switch from an author not auto-reviewed")
			}
			if st.SummaryDeleted() {
				return notAnswered("language switch on an ignored PR")
			}
		}
		r.setLanguage(ctx, key.Project, key.Repo, pr.ID, comment.ID, prTag, comment.Author.Name, l)
		r.recordEngagement(ctx, key, comment.ID, trigger, store.EngagementAnswered)
		return true, false
	}
	// A PR ignored for good after its prompt hit the rate limit twice: a
	// mention goes on to the mention path, which answers it with the fixed
	// text, no model, nothing reactivated (user, 2026-11-30). A plain reply
	// is gated below, once the author lists and the second pass had their
	// say.
	if mentioned && r.skipState(ctx, key).RateLimitIgnored() {
		return false, false
	}
	// "@bot stop reviewing" under a finding is the stop, not a dispute of
	// it. Only with the mention: a plain reply there is the author's case.
	if mentioned && stopRequest(text) {
		r.handleStop(ctx, key, prTag, comment.ID, comment.Author.Name, author, pr.Title, pr.CreatedDate)
		r.recordEngagement(ctx, key, comment.ID, trigger, store.EngagementAnswered)
		return true, false
	}
	// A thread answered already takes one more call per plain reply, for a
	// fix request only (user, 2026-11-13): anything else stays unanswered,
	// as before. Under noergler's own answer, or with a mention, every reply
	// is answered, as the Q&A answered it before; none stamps the finding
	// again. A fix request on a finding noergler committed already is told
	// so, never dropped.
	secondPass := f.RepliedAt != nil || underAnswer || f.BotFixCommit != nil
	fixOnly := secondPass && !underAnswer && !mentioned
	if mentioned {
		// "@bot review" on a finding thread is still a review, and so is
		// a resume request on a stopped PR.
		if text == "" || reviewKeywords[strings.ToLower(text)] || (resumeRequest(text) && r.skipState(ctx, key).Stopped()) {
			return false, false
		}
	}
	if text == "" {
		return true, false
	}
	// The per-PR cap holds for every reply, mention or not. A mention over it
	// goes on to the Q&A, which refuses it with the banner, before anything
	// reactivates the PR; a plain reply passes its cheap checks first.
	atCap := fmt.Sprintf("PR cost at the $%.2f cap", r.cfg.MaxPRCostUSD)
	if mentioned {
		if _, _, over := r.overCap(ctx, key); over {
			return notAnswered(atCap)
		}
		// A mention, here as on the Q&A path: it reactivates an ignored PR
		// and is the explicit override of the author lists, not of the
		// cost cap.
		r.reactivateIfIgnored(ctx, key, prTag, false)
	} else if auto, ignored := r.autoReviewDecision(author); !auto && !underAnswer {
		// A plain reply is automatic: it obeys the author lists like an
		// auto-review does, from one snapshot. Under noergler's own answer
		// it is addressed to the bot, as the Q&A took it before: no gate.
		if ignored {
			return notAnswered("ignored author")
		}
		return notAnswered("not in auto-review authors")
	} else if st.SummaryDeleted() {
		// The author removed the summary: the bot leaves the PR alone until
		// a mention brings it back. st was read above, on this same path.
		// A stopped PR still answers: the stop is about reviews.
		return notAnswered("PR is ignored")
	} else if st.RateLimitIgnored() {
		// Only a reply the model would answer gets the fixed text: on a
		// thread answered already a plain reply is heard for a fix request
		// only, and everything else there stays unanswered by design.
		if fixOnly {
			return notAnswered("PR ignored after the rate limit on a large prompt, thread answered already")
		}
		r.log.InfoContext(ctx, fmt.Sprintf("%s: reply on finding %s not answered: PR ignored after the rate limit on a large prompt", prTag, where))
		r.reply(ctx, key.Project, key.Repo, pr.ID, comment.ID, rateLimitIgnoredReply(r.languageFor(ctx, comment.Author.Name)))
		r.recordEngagement(ctx, key, comment.ID, trigger, store.EngagementRefused)
		return true, false
	}
	// A plain reply at the cap: the banner, no answer. Fail open.
	if !mentioned {
		if rowID, cumulative, over := r.overCap(ctx, key); over {
			r.refuseOverCap(ctx, key, prTag, author, "reply on finding "+where, rowID, cumulative, false)
			r.recordEngagement(ctx, key, comment.ID, trigger, store.EngagementRefused)
			return notAnswered(atCap)
		}
	}

	ctx, counter := httpstats.WithScope(ctx)
	project, repo := key.Project, key.Repo

	// The file as the finding saw it: its line number belongs to the commit
	// it was posted at, and a later push moves the lines. A rebase can take
	// that commit away; the head is then the best there is, and says so.
	// Without any file the finding still stands on its own text: a failed
	// fetch narrows the context, it does not skip the answer.
	at, note := f.RunCommit, ""
	content, path, err := r.fetchFindingFile(ctx, project, repo, at, f.FilePath)
	if err != nil {
		at, note = pr.FromRef.LatestCommit, "_The reviewed commit is gone; this is the PR head, its lines may have moved._\n\n"
		content, path, err = r.fetchFindingFile(ctx, project, repo, at, f.FilePath)
	}
	excerpt := ""
	if err != nil {
		r.log.WarnContext(ctx, fmt.Sprintf("%s: file for the finding reply unavailable: %v", prTag, err))
	} else if n := len(fileLines(content)); f.LineNumber > n {
		excerpt = note + fmt.Sprintf("_Line %d is past the end of the file (%d lines)._", f.LineNumber, n)
	} else {
		excerpt = note + lang.TruncateRunes(excerptAround(content, f.LineNumber, replyExcerptLines), replyExcerptRunes)
	}
	// AGENTS.md from the same commit, so code and guidelines match;
	// unreadable, the answer goes on without it.
	root := r.fetchRepoInstructions(ctx, project, repo, at, pr.ToRef.Branch())
	rootMD := root.text
	// The nested ones above the finding's file, the whole chain, from the
	// same commit, for the prompts. A dispute bullet is checked against the root
	// alone: the signal is repo-wide, a nested rule covers one directory.
	nested, _, _ := r.fetchNestedAgentsMD(ctx, project, repo, at, prTag, root.name, []string{f.FilePath})
	agentsMD, _, left := withNested(rootMD, nested, r.cfg.AgentsMDMaxTokens, r.tokens.Count)
	if len(left) > 0 {
		r.log.WarnContext(ctx, fmt.Sprintf("%s: left out over the %s limit: %s", prTag, root.name, strings.Join(left, ", ")))
	}
	name := firstName(r.displayName, comment.Author.DisplayName)
	l := r.languageFor(ctx, author)
	// The repo's open dispute signals, read here and nowhere else: a reply
	// on a finding is the only place they are consulted. Intent is the same
	// call's verdict, so the list rides every finding reply; postFindingReply
	// acts on a match for a dispute only. A failed read lists none.
	var signalIDs []int64
	var signalRules []string
	for _, s := range safeDB(ctx, r.log, "OpenDisputeSignals", func() ([]store.DisputeSignal, error) {
		return r.store.OpenDisputeSignals(ctx, team, project, repo, r.cfg.DisputeSignalWindowDays, disputeSignalsListed)
	}) {
		signalIDs = append(signalIDs, s.ID)
		signalRules = append(signalRules, s.Rule)
	}
	prompt := inference.RenderFindingReplyPrompt(inference.FindingReplyPromptRequest{
		Language:         l,
		Template:         r.replyTmpl,
		RepoInstructions: agentsMD,
		Finding:          fmt.Sprintf("%s [%s]\n\n%s", where, f.Severity, f.CommentText),
		FileExcerpt:      excerpt,
		Reply:            lang.TruncateRunes(text, replyTextRunes),
		AuthorFirstName:  name,
		DisputeSignals:   signalRules,
	})
	req := inference.FindingReplyRequest{
		Prompt:       prompt,
		PromptTokens: r.tokens.Count(inference.MentionSystemMessage) + r.tokens.Count(prompt),
	}
	// What a fix needs is read here, on the worker, before the call: the
	// posting stage cannot stage a second one, so a fix request's change is
	// asked for on the same pool slot. Read for every reply the call may
	// turn out to be a fix request, accepted: author replies are rare.
	var fix *fixPlan
	if f.BotFixCommit == nil {
		fix = r.prepareFix(ctx, pr, project, repo, prTag, f, fetchedFile{at: at, path: path, content: content, ok: err == nil})
		if fix.unavailable == "" {
			fixPrompt := inference.RenderFindingFixPrompt(inference.FindingFixPromptRequest{
				Template:         r.fixTmpl,
				RepoInstructions: agentsMD,
				Finding:          fmt.Sprintf("%s [%s]\n\n%s", where, f.Severity, f.CommentText),
				FilePath:         fix.path,
				Code:             fix.code,
				StartLine:        fix.from,
				AnchorLine:       fix.anchor,
				Reply:            lang.TruncateRunes(text, replyTextRunes),
				Language:         l,
			})
			req.Fix = &inference.FindingFixRequest{
				Prompt:       fixPrompt,
				PromptTokens: r.tokens.Count(inference.FixSystemMessage) + r.tokens.Count(fixPrompt),
			}
			fix.code = "" // in the prompt now; the post needs the bytes only
		}
	}
	job := &replyJob{
		key: key, team: team, project: project, repo: repo, prID: pr.ID, prTag: prTag, where: where,
		author:    author,
		findingID: f.ID, replyTo: comment.ID, text: text,
		agentsMD: rootMD, mdName: root.name, signalIDs: signalIDs, signalRules: signalRules, counter: counter,
		name: name, namesOn: r.displayName != nil, lang: l,
		secondPass: secondPass, fixOnly: fixOnly, fix: fix,
		threadID: f.BitbucketCommentID, botFixCommit: f.BotFixCommit, trigger: trigger,
	}
	infer := func(inferCtx context.Context) { job.res = r.llm.FindingReply(inferCtx, req) }
	post := func(postCtx context.Context) { r.postFindingReply(postCtx, job) }
	sched.Stage(ctx, key, team, infer, post)
	return true, true
}

// replyJob is what the posting stage needs from the reply's prepare. The
// prompt does not cross: inference holds it.
type replyJob struct {
	key           store.PRKey
	team          string
	project, repo string
	prID          int
	prTag, where  string
	// author is the PR's author, the one whose reply this is.
	author    string
	findingID int64
	replyTo   int
	text      string
	// agentsMD is the root AGENTS.md alone, what a dispute bullet is
	// checked against; the prompts carry the nested one too.
	agentsMD string
	// mdName is the rules file's name the reply read (the team's choice),
	// for the proposal's heading.
	mdName string
	// signalIDs are the open dispute signals the prompt listed, in order:
	// matches_signal n is signalIDs[n-1], worded signalRules[n-1].
	signalIDs   []int64
	signalRules []string
	// name is the author's first name, "" when unknown; namesOn tells that
	// from names off, so a drifted directory format shows in the log.
	name    string
	namesOn bool
	lang    lang.Lang
	counter *httpstats.Counter
	res     inference.FindingReplyResult
	// secondPass is a reply on a thread answered already: it stamps
	// nothing and records no dispute. fixOnly posts for a fix request only.
	secondPass, fixOnly bool
	// fix is what a fix request needs, nil when the finding was committed
	// already; threadID is the finding's comment, for the commit's link.
	fix          *fixPlan
	threadID     *int
	botFixCommit *string
	// trigger is how the reply reached noergler, for its engagement.
	trigger string
}

// postFindingReply is the reply's posting stage, on the worker: the answer,
// then the stamp. Nothing posted, nothing stamped, so a later reply on the
// thread may try again.
func (r *Reviewer) postFindingReply(ctx context.Context, j *replyJob) {
	defer r.logHTTPTotals(ctx, j.prTag, j.counter)
	res := j.res
	// An answer, or a stream cut after its usage: either was billed.
	if res.Cost.Answered {
		r.logCost(ctx, j.prTag, res.Cost)
	}
	// Billed whether or not it is posted: the PR's cost counts it.
	r.recordCommentCall(ctx, j.key, store.CallReply, j.replyTo, res.Cost)
	r.recordFixCall(ctx, j.key, j.prTag, j.replyTo, res.Fix)
	engaged := func(outcome string) { r.recordEngagement(ctx, j.key, j.replyTo, j.trigger, outcome) }
	if res.Outcome != inference.OutcomeOK {
		r.log.WarnContext(ctx, fmt.Sprintf("%s: reply on finding %s not answered: %s %v", j.prTag, j.where, res.Outcome, res.Err))
		// A rate limit gets a short reply instead of silence, where an
		// answer was owed: never on a fix-only pass, which leaves anything
		// but a fix request unanswered by design. It never counts toward
		// ignoring the PR, that is a review's.
		if res.Outcome == inference.OutcomeRateLimited && !j.fixOnly {
			r.reply(ctx, j.project, j.repo, j.prID, j.replyTo, modelBusyReply(j.lang))
		}
		engaged(store.EngagementFailed)
		return
	}
	if res.Reply.Intent == inference.IntentRequestsFix {
		t := &fixTarget{key: j.key, team: j.team, project: j.project, repo: j.repo, prID: j.prID, prTag: j.prTag,
			where: "finding " + j.where, replyTo: j.replyTo, threadID: j.threadID, lang: j.lang,
			plan: j.fix, res: res.Fix, findingID: j.findingID, done: j.botFixCommit, trigger: j.trigger}
		// Nothing posted, nothing stamped: a later reply may try again.
		if r.postFix(ctx, t) && !j.secondPass {
			safeDBErr(ctx, r.log, "MarkFindingReplied", func() error { return r.store.MarkFindingReplied(ctx, j.findingID, nil) })
		}
		return
	}
	if j.fixOnly {
		r.log.InfoContext(ctx, fmt.Sprintf("%s: reply on finding %s not answered: the thread was answered already and the reply is no fix request (intent %s)",
			j.prTag, j.where, res.Reply.Intent))
		return
	}
	// A second pass answers but records nothing: the finding's one answer
	// and its dispute were the first reply's.
	dispute := res.Reply.Intent == "disputes" && !j.secondPass

	reply, nameState := guardName(res.Reply.Reply, j.name, res.Reply.Intent, j.namesOn)
	body := lang.TruncateRunes(sharpS(j.lang, reply), replyPostRunes)
	// A dispute with a project-wide reason is an occurrence of a dispute
	// signal. The AGENTS.md bullet is shown only once the signal reaches the
	// team's threshold of distinct PRs in its window (user, 2026-10-31); below
	// it the answer carries no bullet at all.
	agentsLine, signal := "none (second reply)", (*signalOccurrence)(nil)
	if !j.secondPass {
		agentsLine, signal = r.weighDispute(ctx, j, res.Reply)
	}
	if signal != nil && signal.prs >= r.cfg.DisputeSignalThreshold {
		body += r.disputeStatement(j, signal)
	}
	posted, err := r.bitbucket.ReplyToComment(ctx, j.project, j.repo, j.prID, j.replyTo, body)
	if err != nil {
		// The author resolved the thread between replying and our answer:
		// nothing is wrong, and nothing posted means nothing stamped.
		if bitbucket.ThreadResolved(err) {
			r.log.InfoContext(ctx, fmt.Sprintf("%s: reply on finding %s not posted: thread resolved meanwhile", j.prTag, j.where))
			return
		}
		r.log.ErrorContext(ctx, fmt.Sprintf("%s: reply on finding %s failed to post: %v", j.prTag, j.where, err))
		engaged(store.EngagementFailed)
		return
	}
	r.recordFindingBotReply(ctx, j.key, posted, j.findingID)
	engaged(store.EngagementAnswered)
	var stored *string
	if dispute {
		d := lang.TruncateRunes(j.text, disputeTextRunes)
		stored = &d
	}
	if !j.secondPass {
		safeDBErr(ctx, r.log, "MarkFindingReplied", func() error { return r.store.MarkFindingReplied(ctx, j.findingID, stored) })
	}
	// Posted, so recorded: nothing posted records no occurrence.
	if signal != nil {
		id, err := r.store.RecordDisputeOccurrence(ctx, j.team, j.key, signal.id, j.findingID, signal.rule)
		switch {
		case err != nil:
			r.log.WarnContext(ctx, "DB operation failed, using fallback: RecordDisputeOccurrence", logging.Err(err))
		case id == 0:
			// The signal left the team's repo between prepare and post (a
			// purge): the answer stands, the occurrence is not counted.
			r.log.WarnContext(ctx, fmt.Sprintf("%s: dispute on finding %s not recorded: signal %d is no longer this team's repo's", j.prTag, j.where, signal.id))
		}
	}
	r.log.InfoContext(ctx, fmt.Sprintf("%s: answered reply on finding %s: intent %s, AGENTS.md line %s, name %s",
		j.prTag, j.where, res.Reply.Intent, agentsLine, nameState))
}

// fetchFindingFile reads the finding's file at the PR head. A row stored
// before paths were resolved may carry the model's a/ or b/; a real a/ or
// b/ directory is tried as written first, and only a 404 falls back.
//
// The path returned is the one that answered: a fix commits to it.
func (r *Reviewer) fetchFindingFile(ctx context.Context, project, repo, commit, path string) (string, string, error) {
	content, err := r.bitbucket.FetchFileContent(ctx, project, repo, commit, path)
	if stripped := inference.StripSidePrefix(path); stripped != path && bitbucket.Status(err) == http.StatusNotFound {
		content, err = r.bitbucket.FetchFileContent(ctx, project, repo, commit, stripped)
		return content, stripped, err
	}
	return content, path, err
}

// codeFence is a backtick fence longer than any backtick run in s, so model
// text cannot close it early and post markdown as the bot's own.
func codeFence(s string) string { return lang.Fence(s) }

// fileLines splits a file into its lines; a final newline ends the last
// line, it does not start a phantom one.
func fileLines(content string) []string {
	return strings.Split(strings.TrimSuffix(content, "\n"), "\n")
}

// excerptAround is the file's lines within n of line, numbered like the
// review's diff, so the model reads the line it is asked about.
func excerptAround(content string, line, n int) string {
	lines := fileLines(content)
	from, to := max(1, line-n), min(len(lines), line+n)
	var b strings.Builder
	for i := from; i <= to; i++ {
		fmt.Fprintf(&b, "%5d  %s\n", i, lines[i-1])
	}
	return b.String()
}
