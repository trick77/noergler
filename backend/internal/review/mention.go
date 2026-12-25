package review

import (
	"context"
	"errors"
	"fmt"
	"strings"

	"github.com/trick77/noergler/internal/bitbucket"
	"github.com/trick77/noergler/internal/diff"
	"github.com/trick77/noergler/internal/httpstats"
	"github.com/trick77/noergler/internal/inference"
	"github.com/trick77/noergler/internal/lang"
	"github.com/trick77/noergler/internal/store"
	"github.com/trick77/noergler/internal/webhook"
)

// HandleMention answers an @mention, or re-runs the review when the comment
// asks for one.
//
// THE CALLER OWNS THE TRIGGER CHECK. This function does not verify that the
// comment actually mentions the bot: extractQuestion on an unrelated comment
// returns the text unchanged, which is neither empty nor a review keyword, so
// every comment on the PR would cost a Q&A round trip. The webhook route
// owns the gate: a case-insensitive substring match of the trigger against
// the raw comment text. Wiring this up without that gate turns every comment
// into an inference call.
//
// A mention never goes incremental: the event is pr:comment:added and the
// incremental guard only fires on pr:from_ref_updated.
func (r *Reviewer) HandleMention(ctx context.Context, payload *webhook.Payload, team string, sched Scheduler) (handedOff bool) {
	comment := payload.Comment
	if comment == nil {
		return false
	}
	// Self-loop prevention: our own comments are not mentions.
	if strings.EqualFold(comment.Author.Name, r.bitbucket.BotUsername()) {
		r.log.DebugContext(ctx, "Ignoring own comment (bot)")
		return false
	}
	pr := payload.PullRequest
	if pr.State != "" && pr.State != "OPEN" {
		r.log.InfoContext(ctx, "Ignoring mention on non-open PR (state="+pr.State+")")
		return false
	}

	ctx, key, prTag, ok := prContext(ctx, payload)
	if !ok {
		r.log.ErrorContext(ctx, "Could not extract project/repo from webhook payload")
		return false
	}
	project, repo := key.Project, key.Repo

	// The Q&A path fetches a diff and posts a reply of its own, so it gets the
	// same accounting as a review. A keyword mention stages a review, which
	// opens its own scope and logs its own totals when its posting finishes;
	// this one then reports only what the mention itself spent, which is
	// two units of work reported separately rather than merged.
	ctx, httpCounter := httpstats.WithScope(ctx)
	// A staged Q&A logs its totals when its posting finishes, like a review.
	staged := false
	defer func() {
		if !staged {
			r.logHTTPTotals(ctx, prTag, httpCounter)
		}
	}()

	question := extractQuestion(comment.Text, r.bitbucket.BotUsername())
	// How the comment reached noergler, for the engagement count: the paths
	// below that answer it record one, by outcome.
	trigger := engagementTrigger(comment.Text, r.bitbucket.BotUsername())
	engaged := func(outcome string) { r.engageOn(ctx, pr, key, comment.ID, trigger, outcome) }

	// "@bot english" sets the commenter's own language: a keyword, decided
	// by code, never by the model, and no inference call. A setting, not
	// engagement with the PR, so it does not reactivate an ignored one.
	if l, ok := languageKeyword(question); ok {
		r.setLanguage(ctx, project, repo, pr.ID, comment.ID, prTag, comment.Author.Name, l)
		engaged(store.EngagementAnswered)
		return false
	}

	// The PR's state, read once, here, for the rate-limit gate, the offer,
	// the cap and the reactivation below.
	state := r.skipState(ctx, key)

	// A PR ignored for good after its prompt hit the rate limit twice:
	// every mention gets the fixed text, no model, no review, never a
	// reactivation (user, 2026-11-30). An order to change it from anyone
	// but its author is still told that only the author may.
	if state.RateLimitIgnored() {
		asker := r.languageFor(ctx, comment.Author.Name)
		if pr.Author.User.Name != "" && !strings.EqualFold(comment.Author.Name, pr.Author.User.Name) &&
			(changeRequest(question) || conflictRequest(question)) {
			r.log.InfoContext(ctx, prTag+": change asked by someone other than the PR's author: told only the author may")
			r.reply(ctx, project, repo, pr.ID, comment.ID, authorOnlyReply(asker))
			engaged(store.EngagementAuthorOnly)
			return false
		}
		r.log.InfoContext(ctx, prTag+": mention not answered: PR ignored after the rate limit on a large prompt")
		r.reply(ctx, project, repo, pr.ID, comment.ID, rateLimitIgnoredReply(asker))
		engaged(store.EngagementRefused)
		return false
	}

	// "@bot stop monitoring" stops reviews on the PR: decided by code, no
	// model call, so before the cap (a stop costs nothing and must work
	// there too).
	if stopRequest(question) {
		r.handleStop(ctx, key, prTag, comment.ID, comment.Author.Name, pr.Author.User.Name, pr.Title, pr.CreatedDate)
		engaged(store.EngagementAnswered)
		return false
	}

	// "@bot behebe den Merge-Konflikt": decided by code, before the cap,
	// which it checks itself: a conflict code resolves costs nothing and
	// runs at the cap too; one the model must answer is refused there,
	// with an answer.
	if conflictRequest(question) {
		staged = r.handleConflict(ctx, payload, key, prTag, team, sched, httpCounter, nil)
		return staged
	}
	// Directly under the open offer or question: the table's code rows
	// (conflictreply.go), before the cap. Anyone's: handleConflict tells
	// others only the author may. What code leaves goes on to the Q&A with
	// the tool its parent allows.
	route := r.routeConflictReply(ctx, payload, key, prTag, team, sched, httpCounter, state, question, engaged)
	if route.done {
		staged = route.staged
		return staged
	}
	// An order to change the PR from anyone but its author: told kindly
	// that only the author may (authoronly.go), no model, before the cap.
	// Under noergler's Q&A answer the answer's fix flow tells it, kept as a
	// reply about that answer (postAnswerFix).
	if pr.Author.User.Name != "" && !strings.EqualFold(comment.Author.Name, pr.Author.User.Name) && changeRequest(question) &&
		!r.underQAAnswer(ctx, key, payload.CommentParentID) {
		r.log.InfoContext(ctx, prTag+": change asked by someone other than the PR's author: told only the author may")
		r.reply(ctx, project, repo, pr.ID, comment.ID, authorOnlyReply(r.languageFor(ctx, comment.Author.Name)))
		engaged(store.EngagementAuthorOnly)
		return false
	}

	// At the cap a mention stops like everything else, review or question:
	// the banner, no answer, and the PR stays as it was (an ignored one is
	// not reactivated for nothing). Under the cap, a Q&A on a PR with no row
	// writes one, so its calls are counted and capped from the first on.
	// A resume request on a stopped PR is a review: it brings the PR back.
	// Elsewhere "@bot continue" is a question.
	isReview := question == "" || reviewKeywords[strings.ToLower(question)] ||
		(state.Stopped() && resumeRequest(question))
	rowID, cumulative, over := r.overCap(ctx, key)
	if over {
		r.refuseOverCap(ctx, key, prTag, pr.Author.User.Name, "mention", rowID, cumulative, isReview)
		if isReview {
			// The dashboard shows a blocked mention review like a blocked
			// push: a skipped attempt with its reason. Not abort: the
			// deferred totals line above already logs this scope.
			r.recordAttempt(ctx, store.Attempt{Key: key, TeamSlug: r.TeamSlug, Kind: store.RunMention,
				Outcome: "skipped", Reason: string(SkipCostCap)})
		} else {
			engaged(store.EngagementRefused)
		}
		return false
	}
	if rowID == 0 && !isReview {
		// The review path writes its own row; a Q&A on a PR never reviewed
		// writes one here, once.
		r.ensurePRRow(ctx, key, pr.Author.User.Name, pr.Title, pr.CreatedDate)
	}

	// Any other mention reactivates a PR ignored after its summary was
	// removed. Clearing the state (and the stale summary id, which
	// Reactivate does) lets the next review post a fresh summary and stops
	// the review guard from re-ignoring the PR. A stopped PR comes back on a
	// review or resume request only: a question is answered, the PR stays
	// stopped.
	r.reactivate(ctx, key, prTag, isReview, state)

	// An empty question, or one of the review keywords, means "review this".
	// It is a review like any other, so it takes the staged path: the
	// gateway call goes to the inference pool instead of holding the worker,
	// and the PR's queue hold covers it, so it cannot run alongside a review
	// of the same PR already in flight.
	if isReview {
		r.log.InfoContext(ctx, fmt.Sprintf("Mention triggers full review (question=%q)", question))
		// The caller must keep the PR held: the staged posting is what
		// releases it, so a push or a merge for this PR cannot run
		// alongside the inference.
		return r.ReviewPullRequestStaged(ctx, payload, team, true, sched)
	}
	r.log.InfoContext(ctx, fmt.Sprintf("Handling mention Q&A on %s: %q", prTag, question))
	// The answer is the asker's, so it is in their language, not the
	// PR author's.
	l := r.languageFor(ctx, comment.Author.Name)

	// Q&A runs without the review's gates and without compression.
	// A PR with no diff to show is still answered: a question about
	// noergler needs none. The prompt says why the diff is missing, and the
	// fixed sentence that used to answer such a PR stands in for an answer
	// the model does not give.
	rawDiff, err := r.bitbucket.FetchPRDiff(ctx, project, repo, pr.ID, 0)
	var tooLarge *bitbucket.ContentTooLarge
	var files []diff.FileReviewData
	var diffNote, noDiffReply string
	switch {
	case errors.As(err, &tooLarge):
		mib := tooLarge.Limit / (1024 * 1024)
		r.log.InfoContext(ctx, fmt.Sprintf("%s: Q&A without a diff - %v", prTag, err))
		rawDiff = ""
		diffNote = fmt.Sprintf("The diff exceeds %d MiB and is not shown.", mib)
		noDiffReply = fmt.Sprintf(l.Pick(
			"Der Diff dieses PRs ist grösser als %d MiB, zu gross, um Fragen dazu zu beantworten.",
			"This PR's diff exceeds %d MiB, too large to answer questions about."), mib)
	case err != nil:
		r.log.ErrorContext(ctx, fmt.Sprintf("Mention Q&A on %s failed: %v", prTag, err))
		engaged(store.EngagementFailed)
		return false
	default:
		files = r.prepareFiles(ctx, project, repo, rawDiff, pr.FromRef.LatestCommit, prTag).files
		if len(files) == 0 {
			r.log.InfoContext(ctx, prTag+": Q&A without a diff - no reviewable files")
			diffNote = "This PR has no reviewable files."
			noDiffReply = l.Pick("Dieser PR enthält keine prüfbaren Dateien.", "No reviewable files in this PR.")
		}
	}

	// Unreadable: the answer goes on without it.
	md := r.fetchRepoInstructions(ctx, project, repo, pr.FromRef.LatestCommit, pr.ToRef.Branch())
	// The nested ones for the PR's paths, as a review reads them.
	nested, _, _ := r.fetchNestedAgentsMD(ctx, project, repo, pr.FromRef.LatestCommit, refID(pr.ToRef), prTag, md.name, prPaths(rawDiff))
	repoInstructions, _, left := withNested(md.text, nested, r.cfg.AgentsMDMaxTokens, r.tokens.Count)
	if len(left) > 0 {
		r.log.WarnContext(ctx, fmt.Sprintf("%s: left out over the %s limit: %s", prTag, md.name, strings.Join(left, ", ")))
	}
	ticket, parent, jiraDown := r.fetchTicket(ctx, pr.FromRef.Branch(), pr.Title, prTag)
	ticketContext := ticketContextFor(ticket, parent, jiraDown)
	name := firstName(r.displayName, comment.Author.DisplayName)
	replied, byOther, parentName, parentC := r.parentComment(ctx, key, prTag, payload.CommentParentID, state, comment.Author.Name)
	if byOther {
		// The answer is to someone else's comment: naming the asker would
		// address the wrong person, so it names no one (user, 2026-10-20).
		name = ""
	}
	// noergler's answer under its own earlier answer: that answer's row,
	// read once, for the code line and for a fix of its suggestion.
	// The finding-reply route read it already when it handed the reply here.
	parentBot, read := parentBotReplyFrom(ctx, payload.CommentParentID)
	if !read && parentC != nil && strings.EqualFold(parentC.Author.Name, r.bitbucket.BotUsername()) {
		parentBot = safeDB(ctx, r.log, "BotReplyByComment", func() (*store.BotReply, error) {
			return r.store.BotReplyByComment(ctx, key, payload.CommentParentID)
		})
	}
	anchor := r.questionAnchor(ctx, key, prTag, comment.ID, payload.CommentParentID, parentC, parentBot, pr.FromRef.LatestCommit)
	files, location := r.questionContext(ctx, prTag, rawDiff, files, anchor, pr.FromRef.LatestCommit)
	// An answer under a reply of the fix flow is about that reply's answer
	// too: "apply it" under it applies the answer, never this explanation.
	source := 0
	if parentBot != nil && parentBot.Kind == store.BotReplyAnswer {
		source = parentBot.Source
	}
	answerFix := r.prepareAnswerFix(ctx, pr, key, prTag, comment.Author.Name, payload.CommentParentID, parentC, parentBot,
		repoInstructions, question, l)

	// The read tools are useful without a diff too, so only the model and the
	// room decide.
	readTools := r.cfg.ContextTools && r.llm.Tools()
	readToolsOff := ""
	switch {
	case !r.cfg.ContextTools:
		readToolsOff = "disabled (context_tools)"
	case !readTools:
		readToolsOff = "the model's profile has no tool support"
	}
	promptReq := inference.MentionPromptRequest{
		Template:         r.mentionTmpl,
		Question:         question,
		Files:            files,
		RepoInstructions: repoInstructions,
		TicketContext:    ticketContext,
		PRDescription:    r.prDescription(ctx, prTag, pr),
		ParentComment:    replied,
		QuestionLocation: location,
		AskerFirstName:   name,
		// Under a reply of the fix flow "apply it" applies that reply's
		// source answer, never this one: no offer there either.
		Appliable:    anchor != nil && source == 0,
		Language:     l,
		DiffNote:     diffNote,
		ContextTools: readTools,
	}
	render := func() (string, int) {
		prompt := inference.RenderMentionPrompt(promptReq)
		return prompt, r.tokens.Count(inference.MentionQASystemMessage) + r.tokens.Count(prompt)
	}
	prompt, promptTokens := render()
	if readTools && r.llm.Ready() && promptTokens+inference.ContextToolHeadroomTokens > r.llm.FitCeiling() {
		readToolsOff = fmt.Sprintf("no room: %d+%d tokens exceed the fit ceiling of %d",
			promptTokens, inference.ContextToolHeadroomTokens, r.llm.FitCeiling())
		// The older tools need far less room: they stay, on their own
		// headroom.
		readTools, promptReq.ContextTools = false, false
		prompt, promptTokens = render()
	}
	if readToolsOff != "" {
		r.log.InfoContext(ctx, prTag+": Q&A read tools not offered: "+readToolsOff)
	}

	job := &mentionJob{
		project: project, repo: repo, prID: pr.ID, replyTo: comment.ID, lang: l, counter: httpCounter,
		name: name, namesOn: r.displayName != nil, nameWithheld: byOther, parentName: parentName,
		ask: &mentionAsk{key: key, prTag: prTag, user: comment.Author.Name, text: question, lang: l,
			from: pr.FromRef.Branch(), to: pr.ToRef.Branch(), prAuthor: pr.Author.User.Name, underOffer: route.underOffer, pickOpen: route.pickOpen, pickTool: route.pickTool},
		anchor: anchor, source: source, fix: answerFix, team: team, payload: payload, trigger: trigger,
		noDiffReply: noDiffReply,
	}
	req := inference.MentionRequest{
		Prompt:       prompt,
		PromptTokens: promptTokens,
		Tools:        r.mentionTools(job.ask),
	}
	if answerFix != nil {
		req.Fix = answerFix.req
	}
	post := func(postCtx context.Context, s Scheduler) bool { return r.postMention(postCtx, s, job) }
	// The gateway call, a tool loop of up to MaxToolRounds+1 calls, goes to
	// the inference pool instead of holding the Bitbucket worker. The tools
	// read the store only and run there with it, except the read tools: they
	// call Bitbucket, so a round that asks for one comes back to the worker.
	// The post may start a merge-conflict resolution the tool accepted,
	// staged in turn.
	staged = true
	if readTools {
		shown := map[string]bool{}
		for _, f := range files {
			if f.ContentFetched {
				shown[f.Path] = true
			}
		}
		job.readTools = r.newContextTools(prTag, project, repo, pr.FromRef.LatestCommit, shown)
		req.Tools = append(req.Tools, job.readTools.Tools()...)
		req.ToolHeadroom = inference.ContextToolHeadroomTokens
		if loop, _ := r.llm.StartMention(req); loop != nil {
			r.stageToolRounds(ctx, sched, r.mentionRounds(job, loop, req.Fix, post))
			return true
		}
	}
	infer := func(inferCtx context.Context) { job.res = r.llm.Mention(inferCtx, req) }
	sched.StageThen(ctx, key, team, infer, post)
	return true
}

// mentionRounds is a Q&A's tool loop for stageToolRounds: what Mention does
// in one go, with the read tools on the worker.
func (r *Reviewer) mentionRounds(j *mentionJob, loop inference.Loop, fix *inference.FindingFixRequest,
	post func(context.Context, Scheduler) bool) toolRounds {
	return toolRounds{
		key: j.ask.key, team: j.team, prTag: j.ask.prTag, loop: loop,
		finish: func(ctx context.Context) {
			j.res = loop.MentionResult()
			// The fix call follows on the same pool slot, as in Mention.
			if j.res.Outcome == inference.OutcomeOK && j.res.Apply && fix != nil {
				res := r.llm.FindingFix(ctx, *fix)
				j.res.Fix = &res
			}
		},
		post: post,
		abandoned: func(ctx context.Context, _ Scheduler) bool {
			r.recordQuestionRounds(ctx, j, loop.RoundCosts())
			r.logHTTPTotals(ctx, j.ask.prTag, j.counter)
			return false
		},
	}
}

// recordQuestionRounds logs and records each gateway call of a Q&A: one line
// and one row per call.
func (r *Reviewer) recordQuestionRounds(ctx context.Context, j *mentionJob, rounds []inference.CallCost) {
	for _, c := range rounds {
		r.logCost(ctx, j.ask.prTag, c)
		r.recordCommentCall(ctx, j.ask.key, store.CallQuestion, j.replyTo, c)
	}
}

// logReadTools says what a Q&A read of the repository, in one line; nothing
// when it read nothing. The targets are the model's text: one that looks
// like a secret is withheld.
func (r *Reviewer) logReadTools(ctx context.Context, j *mentionJob) {
	if j.readTools == nil {
		return
	}
	calls := j.readTools.Calls()
	if len(calls) == 0 {
		return
	}
	parts := make([]string, len(calls))
	for i, c := range calls {
		target := c.Target
		if inference.HasSecret(target) {
			target = "(withheld)"
		}
		parts[i] = c.Tool + " " + target + " " + c.Outcome
	}
	r.log.InfoContext(ctx, fmt.Sprintf("%s: Q&A read tools: %d calls (%s)", j.ask.prTag, len(calls), strings.Join(parts, "; ")))
}

// questionContext renders the code line the question sits on, "" for none,
// and, when that line is in a file the Q&A does not show (skipped as
// non-reviewable or oversized: a package.json, a lockfile), adds the hunk
// around it to files, bounded (diff.HunkExcerpt), never the whole file: the
// review's filter stays as it is. An anchor counted on another commit names
// its file only: its number may point at other code.
func (r *Reviewer) questionContext(ctx context.Context, prTag, rawDiff string, files []diff.FileReviewData,
	a *store.BotReplyAnchor, head string) ([]diff.FileReviewData, string) {
	if a == nil {
		return files, ""
	}
	if a.Commit != head {
		return files, "Location: " + a.Path
	}
	location := fmt.Sprintf("Location: %s:%d", a.Path, a.Line)
	for _, f := range files {
		if f.Path == a.Path {
			return files, location
		}
	}
	for _, fd := range diff.SplitByFile(rawDiff) {
		if diff.ExtractPath(fd) != a.Path {
			continue
		}
		excerpt := diff.HunkExcerpt(fd, a.Line, diff.ExcerptRadius, diff.ExcerptLineRunes)
		if excerpt == "" {
			break
		}
		r.log.InfoContext(ctx, fmt.Sprintf("%s: question sits in a file not reviewed, excerpt of %s around line %d added",
			prTag, a.Path, a.Line))
		return append(files, diff.FileReviewData{Path: a.Path, Diff: excerpt}), location
	}
	return files, location
}

// mentionJob is what a Q&A's posting stage needs from its prepare. The
// prompt does not cross: inference holds it.
type mentionJob struct {
	project, repo string
	prID, replyTo int
	// lang is the asker's at the start; a switch this turn overrides it.
	lang lang.Lang
	// name is the asker's first name, "" when unknown; namesOn as in
	// replyJob.
	name    string
	namesOn bool
	// nameWithheld: the mention replies to someone else's comment, so the
	// answer names no one; parentName is that comment's author's first name,
	// "" when unknown.
	nameWithheld bool
	parentName   string
	ask          *mentionAsk
	counter      *httpstats.Counter
	res          inference.MentionResult
	// readTools are the tools that read the repository, nil when they were
	// not offered.
	readTools *contextTools
	// anchor is the code line the question sat on, kept with the answer so
	// the author can have its suggestion applied; nil for none.
	anchor *store.BotReplyAnchor
	// source is the answer this one is about when it replies to a reply of
	// the fix flow, 0 when it stands on its own.
	source int
	// fix is the request to apply noergler's earlier answer, nil when the
	// mention replies to no Q&A answer of noergler's.
	fix  *answerFix
	team string
	// payload is the mention's: a resolution the tool accepted starts
	// from it, as a request does.
	payload *webhook.Payload
	// trigger is how the comment reached noergler, for its engagement.
	trigger string
	// noDiffReply is the fixed sentence for a PR with no diff to show (no
	// reviewable files, diff too large), posted in place of any failure
	// notice or silence when the model gives no answer; "" on a PR with a
	// diff.
	noDiffReply string
}

// postMention is the Q&A's posting stage, on the worker. handedOff when it
// started a merge-conflict resolution the tool accepted, staged in turn.
func (r *Reviewer) postMention(ctx context.Context, sched Scheduler, j *mentionJob) (handedOff bool) {
	prTag := j.ask.prTag
	// A staged resolution logs the scope's totals when its own post ends.
	defer func() {
		if !handedOff {
			r.logHTTPTotals(ctx, prTag, j.counter)
		}
	}()
	project, repo, prID, replyTo := j.project, j.repo, j.prID, j.replyTo
	result := j.res
	engaged := func(outcome string) { r.recordEngagement(ctx, j.ask.key, replyTo, j.trigger, outcome) }
	// The asker's language until a switch is stored, which happens only
	// with an answer to post: a failed loop leaves the language alone.
	l := j.lang
	// One line and one row per call, and only when one happened: the
	// too-large branch decides before any request, and a failed call is a
	// round only when its stream was billed. A tool loop logs its total too; the rows sum to
	// it, so the total itself is never stored.
	r.recordQuestionRounds(ctx, j, result.Rounds)
	r.recordFixCall(ctx, j.ask.key, prTag, replyTo, result.Fix)
	// Which way the tools went: without them a settings question is
	// answered with "cannot see", and prod once ran a model so unnoticed.
	switch {
	case result.ToolsOff != "":
		r.log.InfoContext(ctx, fmt.Sprintf("%s: Q&A tools withheld: %s", prTag, result.ToolsOff))
	case len(result.Rounds) > 1:
		r.log.InfoContext(ctx, fmt.Sprintf("%s: Q&A took %d calls, tools %v (%d refused over the cap), total %s",
			prTag, len(result.Rounds), result.ToolCalls, result.CappedCalls, costTotal(result.Cost)))
	case len(result.Rounds) == 1:
		r.log.InfoContext(ctx, prTag+": Q&A tools offered, none called")
	}
	r.logReadTools(ctx, j)
	// A tool loop can run for minutes: the team may have given the repo up
	// meanwhile, as in a review's post.
	if r.owns != nil && !r.owns(project, repo) {
		r.log.InfoContext(ctx, prTag+": repo no longer claimed by the team, Q&A not posted")
		return false
	}
	// No review_attempts row on THIS path, deliberately. A mention asking
	// for a review delegates to ReviewPullRequestStaged above and is
	// recorded there, as kind=mention; what reaches here is the Q&A, which
	// answers a question in a comment thread, advances no commit pointer,
	// posts no findings and has no run row to link. Recording both in one
	// feed would make "what was reviewed" unanswerable without a second
	// filter nobody asked for. The Q&A reports itself in the log, as before.
	// On a PR with no diff to show, the model giving no answer is answered
	// with the fixed sentence that says why, in place of the notice or the
	// silence below.
	noDiff := func() bool {
		if j.noDiffReply == "" {
			return false
		}
		r.log.InfoContext(ctx, prTag+": no answer from the model on a PR without a diff, fixed reply posted")
		r.replyNotice(ctx, j, j.noDiffReply)
		return true
	}
	switch result.Outcome {
	case inference.OutcomeTimedOut:
		timeout := r.llm.TimeoutOf(result.Err)
		r.log.ErrorContext(ctx, fmt.Sprintf("Mention Q&A on %s aborted - no response within %.0fs",
			prTag, timeout.Seconds()))
		if !noDiff() {
			r.replyNotice(ctx, j, fmt.Sprintf(l.Pick(
				"⚠️ Keine Antwort vom Modell innerhalb von %d Minuten. Bitte nochmals versuchen, oder die Frage "+
					"vereinfachen, falls sie viel Kontext braucht.",
				"⚠️ No response from the model within %d minutes. Please try again, or simplify the question "+
					"if it requires a lot of context."), timeoutMinutes(timeout)))
		}
		engaged(store.EngagementFailed)
	case inference.OutcomeRateLimited:
		// Never counted toward ignoring the PR: that is a review's.
		r.log.WarnContext(ctx, fmt.Sprintf("Mention Q&A on %s rate limited: %v", prTag, result.Err))
		if !noDiff() {
			r.replyNotice(ctx, j, modelBusyReply(l))
		}
		engaged(store.EngagementFailed)
	case inference.OutcomeTooLarge:
		r.log.WarnContext(ctx, prTag+": mention prompt too large for the model's context window")
		if !noDiff() {
			reply := inference.MentionTooLargeReply(l)
			if result.ToolOverflow {
				reply = inference.MentionToolOverflowReply(l)
			}
			r.replyNotice(ctx, j, reply)
		}
		engaged(store.EngagementFailed)
	case inference.OutcomeOK:
		// An empty answer still gets a reply: a mention is never left
		// silently unanswered.
		// The switch is stored here and confirmed by code, in the new
		// language, whatever the model wrote about it.
		prefix := ""
		if s := j.ask.switched; s != "" {
			if r.storeLanguage(ctx, prTag, j.ask.user, s) == nil {
				l, prefix = s, languageConfirmation(s)+"\n\n"
			} else {
				prefix = l.Pick("Die Sprache konnte gerade nicht gespeichert werden. Bitte später nochmals versuchen.",
					"The language could not be saved right now. Please try again later.") + "\n\n"
			}
		}
		// A stop the tool accepted, stored with an answer to post, like a
		// switch, and confirmed by code whatever the model wrote about it.
		if j.ask.stop {
			// The Q&A wrote the PR's row before its call.
			o := r.stopReviews(ctx, j.ask.key, prTag, j.ask.user, j.ask.prAuthor, nil)
			prefix += stopReply(l, o, r.bitbucket.BotUsername()) + "\n\n"
		}
		// The table's model rows (conflictreply.go): a yes or the sides
		// code let stand start the request or settle the merge, never with
		// the model's sentence. Only on a loop that ended well, as a switch
		// or a stop.
		if started, staged := r.postConflictTools(ctx, sched, j, prefix, &result, l); started {
			return staged
		}
		// "apply it": code answers, the model's sentence is never posted,
		// it may promise a change nobody makes. Under noergler's Q&A answer
		// it is the fix flow; anywhere else it is said why not.
		if result.Apply {
			if j.fix != nil {
				j.lang = l
				r.postAnswerFix(ctx, j, prefix)
				return
			}
			r.log.InfoContext(ctx, prTag+": apply asked where no Q&A answer of noergler's is replied to: not applied")
			r.reply(ctx, project, repo, prID, replyTo, prefix+l.Pick(
				"Das kann ich hier nicht umsetzen. Umsetzen lasse ich mich nur vom PR-Autor, unter einem Finding oder unter meiner Antwort auf eine Frage an einer Code-Zeile.", //nolint:misspell // German "Autor", not a typo of "Author"
				"I can't apply that here. Only the PR author can have me apply a change, under a finding or under my answer to a question on a line of code."))
			engaged(store.EngagementAnswered)
			return
		}
		answer := sharpS(l, result.Answer)
		if answer == "" {
			answer = inference.MentionEmptyReply(l)
			if j.noDiffReply != "" {
				r.log.InfoContext(ctx, prTag+": empty answer on a PR without a diff, fixed reply posted")
				answer = j.noDiffReply
			}
		}
		var nameState string
		if j.nameWithheld {
			// Nor the parent's author: a leading address to them is cut,
			// as on `other`.
			answer, nameState = guardName(answer, j.parentName, "other", j.namesOn)
			nameState = "withheld-" + nameState
		} else {
			_, nameState = guardName(answer, j.name, "question", j.namesOn)
		}
		answer = prefix + answer
		// Answered only once the answer is on the PR, as on a finding's
		// thread: a refused post is a failed engagement.
		if !r.replyAnswer(ctx, project, repo, prID, replyTo, answer, j.anchor, j.source) {
			engaged(store.EngagementFailed)
			return false
		}
		r.log.InfoContext(ctx, fmt.Sprintf("Posted Q&A reply on %s (name=%s)", prTag, nameState))
		engaged(store.EngagementAnswered)
	default:
		r.log.ErrorContext(ctx, fmt.Sprintf("Mention Q&A on %s failed: %v", prTag, result.Err))
		noDiff()
		engaged(store.EngagementFailed)
	}
	return false
}

// costTotal is a summed cost for the log: 3 decimals, or "unpriced".
func costTotal(c inference.CallCost) string {
	if c.NanoUSD == nil {
		return "unpriced"
	}
	return "$" + inference.FormatUSD3(*c.NanoUSD)
}

// rateLimitIgnoredReply is the fixed answer to every mention and finding
// reply on a PR ignored for good after the rate limit: no model call.
func rateLimitIgnoredReply(l lang.Lang) string {
	return l.Pick(
		"Dieser PR wird ignoriert: Er ist zu gross für das KI-Modell. noergler reviewt ihn nicht mehr und beantwortet hier keine Fragen mehr. Bitte den Change wenn möglich in kleinere PRs aufteilen, ein neuer PR wird wieder normal reviewt.",
		"This PR is ignored: it is too large for the AI model. noergler no longer reviews it and no longer answers questions here. If possible, split the change into smaller PRs; a new PR is reviewed as usual.")
}

// modelBusyReply answers a question or a finding reply whose call hit the
// rate limit, instead of silence.
func modelBusyReply(l lang.Lang) string {
	return l.Pick("Das KI-Modell ist gerade ausgelastet, bitte später nochmals fragen.",
		"The AI model is busy right now, please ask again later.")
}

// skipState is the PR's skip state, nil when unread, no row or no store.
func (r *Reviewer) skipState(ctx context.Context, key store.PRKey) *store.SkipState {
	if r.store == nil {
		return nil
	}
	return safeDB(ctx, r.log, "GetSkipState", func() (*store.SkipState, error) {
		return r.store.GetSkipState(ctx, key)
	})
}

// reactivateIfIgnored is reactivate on a state it reads itself.
func (r *Reviewer) reactivateIfIgnored(ctx context.Context, key store.PRKey, prTag string, resume bool) {
	r.reactivate(ctx, key, prTag, resume, r.skipState(ctx, key))
}

// reactivate clears the ignored state a removed summary left, so a mention
// brings the PR back. Shared by every path an @mention takes. A stopped PR
// comes back only when resume is set (a review or resume request); its
// summary loses the stopped banner. state is as read before, nil when
// unread.
func (r *Reviewer) reactivate(ctx context.Context, key store.PRKey, prTag string, resume bool, state *store.SkipState) {
	if state == nil || state.IgnoredAt == nil {
		return
	}
	// Ignored for good: nothing brings it back (the store refuses too).
	if state.RateLimitIgnored() {
		return
	}
	if state.Stopped() {
		if !resume {
			r.log.InfoContext(ctx, fmt.Sprintf("%s: PR stays stopped (by %s): the mention asks no review", prTag, state.StoppedBy))
			return
		}
		r.resume(ctx, key, prTag, state)
		return
	}
	safeDBErr(ctx, r.log, "Reactivate", func() error { return r.store.Reactivate(ctx, key) })
	r.log.InfoContext(ctx, prTag+": reactivating ignored PR via @mention")
}

// maxParentRunes caps the replied-to comment in the prompt: a question is
// short, and a pasted log should not crowd out the diff.
const maxParentRunes = 4096

// parentComment renders the comment a mention replies to, so "answer
// Peter's question" has the question. "" on a top-level mention, under the
// summary (the bot's own, long, and no question) or when the fetch fails:
// the Q&A then runs without it. Bitbucket sends the immediate parent only,
// and only a thread's root carries the file anchor, so a reply nested under
// a reply comes without a location (known limit, as for finding replies).
// byOther is a parent neither the bot nor the asker wrote, otherName its
// author's first name ("" when unknown). state is the PR's skip state as
// HandleMention read it, nil when unread. c is the comment as fetched, nil
// when there is none.
func (r *Reviewer) parentComment(ctx context.Context, key store.PRKey, prTag string, parentID int,
	state *store.SkipState, asker string) (text string, byOther bool, otherName string, c *bitbucket.Comment) {
	if parentID == 0 {
		return "", false, "", nil
	}
	if state != nil && state.Summary != nil && state.Summary.ID == parentID {
		return "", false, "", nil
	}
	c, err := r.bitbucket.FetchPRComment(ctx, key.Project, key.Repo, key.PRID, parentID)
	if err != nil {
		r.log.WarnContext(ctx, fmt.Sprintf("%s: replied-to comment %d not fetched, answered without it: %v", prTag, parentID, err))
		return "", false, "", nil
	}
	bot := strings.EqualFold(c.Author.Name, r.bitbucket.BotUsername())
	var b strings.Builder
	switch {
	case bot:
		b.WriteString("Author: noergler (this bot)\n")
	case c.Author.DisplayName != "":
		b.WriteString("Author: " + c.Author.DisplayName + "\n")
	case c.Author.Name != "":
		b.WriteString("Author: " + c.Author.Name + "\n")
	}
	if a := c.Anchor; a != nil && a.Path != "" {
		switch {
		case a.Orphaned:
			// The line it sat on is gone from the current diff: its number
			// would point at other code.
			b.WriteString("Location: " + a.Path + " (a line since changed, no longer in the diff)\n")
		case a.Line <= 0:
			b.WriteString("Location: " + a.Path + "\n")
		case a.FileType == "FROM":
			// The diff's gutter numbers the new file: an old-side line
			// number shown bare would point at other code.
			fmt.Fprintf(&b, "Location: %s, line %d of the old version (before this PR)\n", a.Path, a.Line)
		default:
			fmt.Fprintf(&b, "Location: %s:%d\n", a.Path, a.Line)
		}
	}
	full := strings.TrimSpace(c.Text)
	body := lang.TruncateRunes(full, maxParentRunes)
	cut := body != full
	// A code block left open, by the cut or by its author, would run over
	// the sections below, the question among them.
	if f := lang.OpenFence(body); f != "" {
		body += "\n" + f
	}
	if cut {
		body += "\n[... cut]"
	}
	b.WriteString("\n" + body)
	r.log.InfoContext(ctx, fmt.Sprintf("%s: mention replies to comment %d (bot=%t, anchored=%t)",
		prTag, parentID, bot, c.Anchor != nil && c.Anchor.Path != ""))
	if bot || strings.EqualFold(c.Author.Name, asker) {
		return b.String(), false, "", c
	}
	return b.String(), true, firstName(r.displayName, c.Author.DisplayName), c
}

// reply posts a threaded reply, logging a failure rather than propagating it:
// a mention that cannot be answered must not fail the webhook. What posted
// is recorded as the bot's, so a plain reply under it is answered.
func (r *Reviewer) reply(ctx context.Context, project, repo string, prID, parentID int, text string) {
	if id, ok := r.postReply(ctx, project, repo, prID, parentID, text); ok {
		r.recordBotReply(ctx, store.PRKey{Project: project, Repo: repo, PRID: prID}, id, store.BotReplyQuestion)
	}
}

// postReply is the one post behind reply and replyAnswer; the caller keeps
// the id the way its kind needs.
func (r *Reviewer) postReply(ctx context.Context, project, repo string, prID, parentID int, text string) (int, bool) {
	id, err := r.bitbucket.ReplyToComment(ctx, project, repo, prID, parentID, text)
	if err != nil {
		r.log.ErrorContext(ctx, fmt.Sprintf("Failed to post reply on %s/%s#%d: %v", project, repo, prID, err))
		return 0, false
	}
	return id, true
}

// replyNotice is reply for a Q&A notice (a timeout, too large): under a
// request to apply noergler's answer it is kept about that answer, so
// "apply it" under the notice is the retry it asks for.
func (r *Reviewer) replyNotice(ctx context.Context, j *mentionJob, text string) {
	if j.fix != nil {
		r.replyAnswer(ctx, j.project, j.repo, j.prID, j.replyTo, text, j.fix.anchor, j.fix.answerID)
		return
	}
	r.reply(ctx, j.project, j.repo, j.prID, j.replyTo, text)
}

// recordFixCall logs and records a fix call's cost, from a finding reply or
// a Q&A: one place bills it.
func (r *Reviewer) recordFixCall(ctx context.Context, key store.PRKey, prTag string, commentID int, fix *inference.FindingFixResult) {
	if fix == nil {
		return
	}
	if fix.Cost.Answered {
		r.logCost(ctx, prTag, fix.Cost)
	}
	r.recordCommentCall(ctx, key, store.CallFix, commentID, fix.Cost)
}

// recordEngagement counts the person's comment commentID as an engagement
// for the metrics (user, 2026-11-17), by what came of it. Fail open: a
// missed row costs a bar on the metrics page, never an answer. Never for a
// fix or merge-conflict request (a finding_fixes row) nor a review asked by
// mention (a run): each act counts under one kind.
// It reports a PR without a row, which counted nothing; false on a failed
// write, logged, so nobody writes a row for it.
func (r *Reviewer) recordEngagement(ctx context.Context, key store.PRKey, commentID int, trigger, outcome string) (noRow bool) {
	if r.store == nil {
		return false
	}
	return safeDB(ctx, r.log, "RecordEngagement", func() (bool, error) {
		return r.store.RecordEngagement(ctx, key, commentID, trigger, outcome)
	})
}

// mentionsBot tells a comment that tags noergler: the one test the routing
// (HandleFindingReply) and the engagement's trigger share, so the two never
// drift apart.
func mentionsBot(text, bot string) bool {
	return webhook.MentionsBot(text, bot)
}

// engagementTrigger is how a comment reached noergler: it tags noergler, or
// it replies to one of noergler's comments without the tag.
func engagementTrigger(text, bot string) string {
	if mentionsBot(text, bot) {
		return store.EngagementMention
	}
	return store.EngagementReply
}

// engageOn is recordEngagement for a comment on a PR that may have no row
// yet (a mention on a PR never reviewed): without one, the row is written,
// as the Q&A writes it, and the comment counted then. One write when the
// row exists, the common case.
func (r *Reviewer) engageOn(ctx context.Context, pr webhook.PullRequest, key store.PRKey, commentID int, trigger, outcome string) {
	if r.recordEngagement(ctx, key, commentID, trigger, outcome) {
		r.ensurePRRow(ctx, key, pr.Author.User.Name, pr.Title, pr.CreatedDate)
		r.recordEngagement(ctx, key, commentID, trigger, outcome)
	}
}

// recordBotReply keeps the id of a reply the bot posted. Fail open: a
// missed row only leaves a later reply under it unanswered.
func (r *Reviewer) recordBotReply(ctx context.Context, key store.PRKey, commentID int, kind string) {
	safeDBErr(ctx, r.log, "InsertBotReply", func() error { return r.store.InsertBotReply(ctx, key, commentID, kind) })
}

// recordFindingBotReply is recordBotReply for noergler's answer on a
// finding's thread, naming the finding: the author's reply under it is a
// reply on that finding again.
func (r *Reviewer) recordFindingBotReply(ctx context.Context, key store.PRKey, commentID int, findingID int64) {
	safeDBErr(ctx, r.log, "InsertFindingBotReply", func() error {
		return r.store.InsertFindingBotReply(ctx, key, commentID, store.BotReplyReply, findingID)
	})
}

// extractQuestion strips the mentions of bot from a comment and trims the
// rest. Exactly the mentions the routing gate counts (webhook.BotMentions):
// "@noergler-teamb" is someone else and stays, so does "@noerglerü"
// (TestExtractQuestionUnicodeBoundary).
func extractQuestion(text, bot string) string {
	var b strings.Builder
	last := 0
	for _, m := range webhook.BotMentions(text, bot) {
		b.WriteString(text[last:m[0]])
		last = m[1]
	}
	b.WriteString(text[last:])
	return strings.TrimSpace(b.String())
}
