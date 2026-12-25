package review

import (
	"context"
	"time"

	"github.com/trick77/noergler/internal/diff"
	"github.com/trick77/noergler/internal/httpstats"
	"github.com/trick77/noergler/internal/inference"
	"github.com/trick77/noergler/internal/jira"
	"github.com/trick77/noergler/internal/lang"
	"github.com/trick77/noergler/internal/queue"
	"github.com/trick77/noergler/internal/store"
	"github.com/trick77/noergler/internal/webhook"
)

// Scheduler stages a review's inference off the review worker.
//
// infer runs on the inference pool; post runs back on the single worker, so
// every Bitbucket call stays one at a time. Both are called with the ctx
// given to Stage, which carries pr_tag and the httpstats scope.
//
// An alias of the queue's own type, not a second declaration: Go unifies
// interfaces structurally when assigning a value but NOT when matching a
// func type, and this one travels through queue.JobFunc. Two identical
// declarations would not interchange there. queue imports nothing from
// here, so the direction is safe.
type Scheduler = queue.Scheduler

// reviewPlan is what the inference and posting stages need from prepare.
//
// It carries no file bodies, no raw diff and nothing but the one prompt
// string, with two exceptions, both part of the same conversation: when
// screenshots changed, their cropped images (at most MaxVisualImages pairs,
// downscaled), and with tools on, the tool history (the loop's messages and
// the lines read, bounded by inference.ContextToolHeadroomTokens). The
// summary needs only counts and names, so the heavy locals die with the
// prepare frame and a review waiting for a pool slot keeps roughly one
// prompt resident rather than a whole PR's content.
type reviewPlan struct {
	key          store.PRKey
	project      string
	repo         string
	prID         int
	prTag        string
	upsert       store.PRUpsert
	sourceCommit string
	// incrementalFrom is empty for a full review.
	incrementalFrom string
	// diffSHA is the full PR diff's fingerprint at sourceCommit, stored
	// with the pointer; nil when unknown (the head moved, the diff unread).
	diffSHA *string
	// rewriteFull: a push reviewed in full because it rewrote the PR's
	// history; pusher is who pushed (nil when the payload names nobody).
	rewriteFull bool
	pusher      *webhook.User
	// mention is the old skipAuthorCheck: this run answers a mention rather
	// than passing the author gate.
	mention bool
	// blockingRules are AGENTS.md's [blocking] rules, as the prompt listed
	// them (blocking.go).
	blockingRules []inference.BlockingRule
	// lang is the PR author's language, resolved once in prepare: every
	// text this run posts is in it.
	lang lang.Lang
	// offer is what the merge-conflict offer check needs of the PR.
	offer offerPR
	// started is when the review began, so the elapsed time the summary and
	// the run row report is the author's wall clock, pool wait included.
	started time.Time
	// counter spans all three stages: the totals line is logged once, at the
	// end of post, and must include the gateway call and the posting.
	counter *httpstats.Counter

	prompt       string
	promptTokens int
	// visual is the screenshots: the summary's lines and the images sent.
	visual visualPlan
	// tools are the repository reads offered to the model; nil without them,
	// and toolsOff then says why.
	tools    *contextTools
	toolsOff string
	// anchors is what the prompt's diffs showed, as line hashes, so post can
	// check each finding's evidence and line. Hashes, not text: the rule
	// above still holds.
	anchors diff.AnchorIndex
	// prAdded is every line the whole PR added, by file, on an incremental
	// review; nil on a full one. Hashes only.
	prAdded map[string]map[uint64]bool
	// history is the cumulative diff the prompt showed, by file, on an
	// incremental review; nil on a full one. Hashes only.
	history diff.AnchorIndex
	// preUnknown: an incremental review whose PR history could not be
	// read; no pre-existing claim stands, and the ticket check says it
	// could not look.
	preUnknown bool

	existing []store.Finding
	// existingUnknown: the earlier findings could not be read, so the PR
	// summary cannot list them and says so.
	existingUnknown bool
	// listed are the ids the prompt showed, trimmed by budget: the only
	// findings a `fixed` claim may name. Empty on a full review. Ids, not
	// the findings: existing already holds them.
	listed         map[int64]bool
	contentSkipped []string
	// oversized were kept out by the size gate; overBudget were left out of
	// the prompt by compression (named to the model only).
	oversized    []string
	overBudget   []string
	ticket       *jira.Ticket
	parentTicket *jira.Ticket
	// jiraDown: the PR names a ticket but Jira did not serve it (or its
	// parent), so the summary says the check was skipped or incomplete.
	jiraDown      bool
	agentsMDFound bool
	// agentsMDEmpty: the root file is blank, the review ran without project
	// rules; the footer says so on every review (user, 2026-11-23).
	agentsMDEmpty bool
	// agentsMDName is the rules file name the run read (the team's choice).
	agentsMDName string
	// totalFiles is every reviewable changed file, size-gated ones included:
	// the set diffAdded and diffRemoved count, and the run row stores. The
	// unreviewed ones (oversized, overBudget) are a subset of it.
	totalFiles  int
	diffAdded   int
	diffRemoved int
	// sentAdded and sentRemoved count only the files the prompt carries,
	// after the size gate and compression: what the metrics page calls
	// lines reviewed.
	sentAdded   int
	sentRemoved int

	// result is filled by the inference stage and read by the posting stage.
	// Only one goroutine touches it at a time: the pool goroutine writes it,
	// and the queue submits post only after that write has returned.
	result inference.ReviewResult
	// runID is the run row post wrote, 0 when none: what the Almanach note
	// that follows is filed under.
	runID int64
	// sw times the stages and detail collects the run page's record, from
	// prepare through post.
	sw     *stopwatch
	detail *store.Pipeline
}

// request is the review's gateway request, its tools on it when offered.
func (p *reviewPlan) request() inference.ReviewRequest {
	req := inference.ReviewRequest{
		Prompt:         p.prompt,
		PromptTokens:   p.promptTokens + p.visual.tokens,
		ResponseSchema: inference.ReviewResponseFormat(),
		Images:         p.visual.images,
		VisualKnown:    p.visual.known,
	}
	if p.tools != nil {
		req.Tools, req.ToolHeadroom = p.tools.Tools(), inference.ContextToolHeadroomTokens
	}
	return req
}

// abort logs a prepare exit's HTTP totals and reports "not ok", so each of
// prepare's early returns is one line.
//
// The totals used to be deferred in the entry function. With the inference
// call staged off the worker, that defer would fire before the gateway call
// and before posting, reporting inference=0 and none of the post stage's
// Bitbucket calls.
//
// why names the pre-flight exit. SkipNone means the exit was a hard failure
// rather than a decision (an unparseable payload, a diff that would not
// fetch), and writes no "skipped" row: the dashboard's skip breakdown counts
// choices the pipeline made, not faults it hit.
func (r *Reviewer) abort(ctx context.Context, key store.PRKey, kind store.RunKind, why SkipReason, prTag string, counter *httpstats.Counter) bool {
	r.logHTTPTotals(ctx, prTag, counter)
	if why != SkipNone {
		r.recordAttempt(ctx, store.Attempt{
			Key: key, TeamSlug: r.TeamSlug, Kind: kind,
			Outcome: "skipped", Reason: string(why),
		})
	}
	return false
}

// ReviewPullRequestStaged reviews a PR with the gateway call handed to sched
// instead of running inline, so the review worker is free during it.
//
// It reports whether it handed off. True means the PR's queue hold must
// outlive this call: the inference and the posting that follows are still
// outstanding, and a second run of the same PR would race on the
// prior-commit pointer, the summary and the inline comments. Every prepare
// exit returns false, having logged its own totals.
//
// skipAuthorCheck is true for a mention-triggered review: the person asking
// for it is the authorization, so the auto-review author list does not
// apply.
func (r *Reviewer) ReviewPullRequestStaged(ctx context.Context, payload *webhook.Payload, team string, skipAuthorCheck bool, sched Scheduler) bool {
	plan, ctx, ok := r.prepare(ctx, payload, skipAuthorCheck)
	if !ok {
		return false
	}

	if plan.tools != nil {
		loop, off := r.llm.StartReview(plan.request())
		if loop != nil {
			r.stageToolRounds(ctx, sched, toolRounds{
				key: plan.key, team: team, prTag: plan.prTag, loop: loop, lap: plan.sw.lap,
				finish: func(context.Context) { plan.result = loop.ReviewResult() },
				post: func(postCtx context.Context, sched Scheduler) bool {
					r.post(postCtx, plan)
					r.spawnAlmanachNote(postCtx, plan, team, sched)
					return false
				},
				abandoned: func(postCtx context.Context, _ Scheduler) bool {
					rounds := loop.RoundCosts()
					r.logRounds(postCtx, plan.prTag, rounds, inference.SumCosts(rounds))
					r.recordUnclaimed(postCtx, plan, rounds)
					r.logHTTPTotals(postCtx, plan.prTag, plan.counter)
					return false
				},
			})
			return true
		}
		// The client checks the room itself, and may have learned the window
		// since prepare did.
		plan.tools, plan.toolsOff = nil, off
		r.logToolsOff(ctx, plan.prTag, off)
	}

	sched.Stage(ctx, plan.key, team,
		func(inferCtx context.Context) { plan.result = r.infer(inferCtx, plan) },
		func(postCtx context.Context) {
			r.post(postCtx, plan)
			// After the review is on the PR, never before: the note is a
			// by-product and must not delay the comments.
			r.spawnAlmanachNote(postCtx, plan, team, sched)
		},
	)
	return true
}
