package review

import (
	"context"
	"testing"

	"github.com/trick77/noergler/internal/inference"
	"github.com/trick77/noergler/internal/store"
	"github.com/trick77/noergler/internal/webhook"
)

// inlineScheduler runs both stages immediately, so a staged review behaves
// exactly like a synchronous one. Every behavioural assertion below is then
// about the split itself, not about the pool.
type inlineScheduler struct{ staged int }

func (s *inlineScheduler) Stage(ctx context.Context, _ store.PRKey, _ string, infer, post func(context.Context)) {
	s.staged++
	infer(ctx)
	post(ctx)
}

func (s *inlineScheduler) StageThen(ctx context.Context, _ store.PRKey, _ string, infer func(context.Context),
	post func(context.Context, Scheduler) bool) {
	s.staged++
	infer(ctx)
	post(ctx, s)
}

func (s *inlineScheduler) Spawn(ctx context.Context, _ store.PRKey, _, _ string, fn func(context.Context)) {
	fn(ctx)
}

// reviewInline is the staged review with both stages run on the spot: what
// a test means by "review this PR" when the split itself is not its subject.
func (r *Reviewer) reviewInline(ctx context.Context, payload *webhook.Payload, skipAuthorCheck bool) {
	r.ReviewPullRequestStaged(ctx, payload, "test-team", skipAuthorCheck, &inlineScheduler{})
}

// deferredScheduler holds the two stages so a test can observe what the
// review has, and has not, done by the time it returns from the worker.
type deferredScheduler struct {
	infer, post func(context.Context)
	ctx         context.Context
	key         store.PRKey
	team        string
	// spawned holds what Spawn was handed, in order, unrun: a test decides
	// when a spawned call happens relative to the stages, and with which
	// ctx.
	spawned []spawnedCall
}

type spawnedCall struct {
	ctx  context.Context
	name string
	fn   func(context.Context)
}

func (s *deferredScheduler) Stage(ctx context.Context, key store.PRKey, team string, infer, post func(context.Context)) {
	s.ctx, s.key, s.team, s.infer, s.post = ctx, key, team, infer, post
}

func (s *deferredScheduler) StageThen(ctx context.Context, key store.PRKey, team string, infer func(context.Context),
	post func(context.Context, Scheduler) bool) {
	s.Stage(ctx, key, team, infer, func(ctx context.Context) { post(ctx, &inlineScheduler{}) })
}

func (s *deferredScheduler) Spawn(ctx context.Context, _ store.PRKey, _, name string, fn func(context.Context)) {
	s.spawned = append(s.spawned, spawnedCall{ctx: ctx, name: name, fn: fn})
}

func (s *deferredScheduler) finish() {
	s.infer(s.ctx)
	s.post(s.ctx)
}

// The staged entry must not have called the gateway, posted anything or
// written a row by the time it returns. That is the whole point: the worker
// is free while the inference runs.
func TestStagedReturnsBeforeInference(t *testing.T) {
	h := newHarness(t, nil)
	h.llm.review = inference.ReviewResult{
		Outcome: inference.OutcomeOK,
		Review:  inference.ParsedReview{Summary: inference.NewReviewSummary()},
	}

	sched := &deferredScheduler{}
	handedOff := h.r.ReviewPullRequestStaged(context.Background(),
		prPayload(webhook.EventOpened), "platform", false, sched)

	if !handedOff {
		t.Fatal("a staged review must report the handoff, or the queue drops its hold")
	}
	if len(h.llm.Reviews) != 0 {
		t.Errorf("the gateway was called on the worker: %d calls", len(h.llm.Reviews))
	}
	if len(h.bb.Inline) != 0 || len(h.bb.Posted) != 0 {
		t.Errorf("posted before the inference: %d inline, %d summary", len(h.bb.Inline), len(h.bb.Posted))
	}
	if len(h.st.Runs) != 0 {
		t.Errorf("wrote a run row before the inference: %d", len(h.st.Runs))
	}

	// Finishing the stages produces the complete review.
	sched.finish()
	if len(h.llm.Reviews) != 1 {
		t.Errorf("gateway calls after finishing = %d, want 1", len(h.llm.Reviews))
	}
	if len(h.st.Runs) != 1 {
		t.Errorf("run rows after finishing = %d, want 1", len(h.st.Runs))
	}
	if len(h.bb.Posted) == 0 {
		t.Error("no summary posted after finishing")
	}
}

// A guard that stops the review before the gateway must not hand off: the
// queue would keep the PR held forever waiting for work nobody scheduled.
func TestStagedSkipDoesNotHandOff(t *testing.T) {
	h := newHarness(t, nil)
	// An author outside the auto-review list stops prepare at the gate.
	h.r.SetAuthorLists([]string{"someone-else"}, nil)

	sched := &deferredScheduler{}
	if h.r.ReviewPullRequestStaged(context.Background(),
		prPayload(webhook.EventOpened), "platform", false, sched) {
		t.Fatal("a skipped review must not report a handoff")
	}
	if sched.infer != nil {
		t.Error("a skipped review must not stage anything")
	}
}

// A keyword mention is a review, so it takes the staged path: its gateway
// call belongs on the inference pool like any other, and the PR's queue hold
// then covers it, so it cannot run alongside a review of the same PR already
// in flight.
func TestKeywordMentionIsStaged(t *testing.T) {
	h := newHarness(t, nil)
	h.llm.review = inference.ReviewResult{
		Outcome: inference.OutcomeOK,
		Review:  inference.ParsedReview{Summary: inference.NewReviewSummary()},
	}

	sched := &deferredScheduler{}
	h.r.HandleMention(context.Background(),
		mentionPayload("@noergler review", "alice"), "platform", sched)

	if sched.infer == nil {
		t.Fatal("a keyword mention must stage its review, not run it on the worker")
	}
	if len(h.llm.Reviews) != 0 {
		t.Errorf("the gateway was called on the worker: %d calls", len(h.llm.Reviews))
	}
	if sched.team != "platform" {
		t.Errorf("team = %q, want platform", sched.team)
	}

	sched.finish()
	if len(h.llm.Reviews) != 1 {
		t.Errorf("gateway calls after finishing = %d, want 1", len(h.llm.Reviews))
	}
	if len(h.bb.Posted) == 0 {
		t.Error("no summary posted after finishing")
	}
}

// A mention-triggered review skips the author gate: the person asking for it
// is the authorization, so an author outside the auto-review list still gets
// their review.
func TestKeywordMentionSkipsTheAuthorGate(t *testing.T) {
	h := newHarness(t, nil)
	h.llm.review = inference.ReviewResult{
		Outcome: inference.OutcomeOK,
		Review:  inference.ParsedReview{Summary: inference.NewReviewSummary()},
	}
	h.r.SetAuthorLists([]string{"nobody-matching"}, nil)

	sched := &deferredScheduler{}
	h.r.HandleMention(context.Background(),
		mentionPayload("@noergler review", "alice"), "platform", sched)

	if sched.infer == nil {
		t.Fatal("the author gate blocked a mention-triggered review")
	}
	sched.finish()
	if len(h.llm.Reviews) != 1 {
		t.Errorf("gateway calls = %d, want 1", len(h.llm.Reviews))
	}
}

// A Q&A mention stages its gateway call, a tool loop of several calls, so it
// does not hold the Bitbucket worker; the reply is posted back on it. It is
// still no review: no run, no attempt.
func TestQuestionMentionStagesItsCall(t *testing.T) {
	h := newHarness(t, nil)
	h.llm.mention = inference.MentionResult{Outcome: inference.OutcomeOK, Answer: "It parses."}

	sched := &deferredScheduler{}
	handedOff := h.r.HandleMention(context.Background(),
		mentionPayload("@noergler what does this do?", "alice"), "platform", sched)

	if !handedOff || sched.infer == nil {
		t.Fatal("a Q&A mention must stage its gateway call and report handedOff")
	}
	if len(h.llm.Mentions) != 0 || len(h.bb.Replies) != 0 {
		t.Error("the call and the reply must wait for the staged stages")
	}
	sched.finish()
	if len(h.llm.Mentions) != 1 || len(h.bb.Replies) != 1 || h.bb.Replies[0].Text != "It parses." {
		t.Errorf("mention calls = %d, replies = %+v", len(h.llm.Mentions), h.bb.Replies)
	}
	if len(h.llm.Reviews) != 0 || len(h.st.Runs) != 0 || len(h.st.Attempts) != 0 {
		t.Error("a Q&A must not review or record an attempt")
	}
	if len(h.llm.Mentions[0].Tools) != 5 {
		t.Errorf("tools offered = %d, want 5", len(h.llm.Mentions[0].Tools))
	}
}
