package review

import (
	"bytes"
	"context"
	"errors"
	"log/slog"
	"slices"
	"strings"
	"testing"

	"github.com/trick77/noergler/internal/bitbucket"
	"github.com/trick77/noergler/internal/inference"
	"github.com/trick77/noergler/internal/store"
	"github.com/trick77/noergler/internal/webhook"
)

// fixedHarness is an incremental review of sampleDiff with one earlier
// finding (row 11, comment 501) on a.go, and a model claiming it fixed with
// the given evidence.
func fixedHarness(t *testing.T, evidence ...string) *harness {
	t.Helper()
	h := newHarness(t, nil)
	h.st.lastCommit, h.st.hasLast = "older", true
	h.bb.commitDiff = sampleDiff
	cid := 501
	h.bb.comments[cid] = &bitbucket.Comment{ID: cid} // its thread, open on the PR
	h.st.existing = []store.Finding{{
		ID: 11, FilePath: "a.go", LineNumber: 2, Severity: "issue",
		CommentText: "old() leaks", BitbucketCommentID: &cid,
	}}
	res := okResultWith()
	res.Review.Fixed = []inference.FixedClaim{{ID: "F11", Evidence: evidence}}
	h.llm.review = res
	return h
}

func TestFixedFindingIsRepliedToThenResolved(t *testing.T) {
	h := fixedHarness(t, "func new() {}")

	h.r.reviewInline(context.Background(), prPayload(webhook.EventFromRefUpdated), false)

	if !strings.Contains(h.llm.Reviews[0].Prompt, "[F11] a.go:2 [issue]") {
		t.Errorf("the prompt must list the finding by its id:\n%s", h.llm.Reviews[0].Prompt)
	}
	// Bitbucket takes no reply on a resolved thread: the order is the point.
	if want := []string{"reply:501", "resolve:501"}; !slices.Equal(h.bb.Calls, want) {
		t.Errorf("calls = %v, want %v", h.bb.Calls, want)
	}
	if len(h.bb.Replies) != 1 || h.bb.Replies[0].Text != "Fixed in `src1`." {
		t.Errorf("replies = %+v", h.bb.Replies)
	}
	if len(h.st.Fixed) != 1 || h.st.Fixed[0] != [2]int64{11, 1} {
		t.Errorf("fixed = %v, want row 11 stamped by run 1", h.st.Fixed)
	}
}

// A finding noergler committed itself is stamped fixed, but its thread is
// left alone: it said "Applied in" already, and the author resolves it
// after looking at the change (user, 2026-11-13).
func TestFindingFixedByNoerglerIsStampedOnly(t *testing.T) {
	h := fixedHarness(t, "func new() {}")
	h.st.existing[0].BotFixCommit = ptrs("c0ffee1234567890")

	h.r.reviewInline(context.Background(), prPayload(webhook.EventFromRefUpdated), false)

	if len(h.bb.Calls) != 0 || len(h.bb.Replies) != 0 {
		t.Errorf("calls = %v, replies = %+v: want no reply and no resolve", h.bb.Calls, h.bb.Replies)
	}
	if len(h.st.Fixed) != 1 || h.st.Fixed[0] != [2]int64{11, 1} {
		t.Errorf("fixed = %v, want row 11 stamped by run 1", h.st.Fixed)
	}
}

// A full review's diff is the whole PR, every line of it added, the buggy one
// too: no id is listed, and a claim retires nothing.
func TestFullReviewRetiresNothing(t *testing.T) {
	h := fixedHarness(t, "func new() {}")
	h.st.lastCommit, h.st.hasLast = "", false

	h.r.reviewInline(context.Background(), prPayload(webhook.EventFromRefUpdated), false)

	if p := h.llm.Reviews[0].Prompt; strings.Contains(p, "[F11]") || !strings.Contains(p, "a.go:2 [issue]") {
		t.Errorf("a full review lists the finding without its id:\n%s", p)
	}
	if len(h.bb.Calls) != 0 || len(h.st.Fixed) != 0 {
		t.Errorf("calls = %v, fixed = %v", h.bb.Calls, h.st.Fixed)
	}
}

// Context only: the diff did not change what the claim quotes. Nothing
// reaches Bitbucket and the row stays open.
func TestUnprovenFixedClaimTouchesNothing(t *testing.T) {
	h := fixedHarness(t, "package a")

	h.r.reviewInline(context.Background(), prPayload(webhook.EventFromRefUpdated), false)

	if len(h.bb.Calls) != 0 || len(h.st.Fixed) != 0 {
		t.Errorf("calls = %v, fixed = %v: an unproven claim must change nothing", h.bb.Calls, h.st.Fixed)
	}
}

// A push that half-fixes a finding: the model retires it and reports what is
// left on the same line. The new finding is not a repeat of the one retired.
func TestRetiredFindingDoesNotDedupANewOne(t *testing.T) {
	h := fixedHarness(t, "func new() {}")
	h.llm.review.Review.Findings = []inference.ReviewFinding{finding("a.go", 2, "issue", "still leaks on error")}

	h.r.reviewInline(context.Background(), prPayload(webhook.EventFromRefUpdated), false)

	if len(h.bb.Inline) != 1 {
		t.Errorf("inline = %+v, want the new finding posted", h.bb.Inline)
	}
	if len(h.st.Fixed) != 1 {
		t.Errorf("fixed = %v, want the old one retired", h.st.Fixed)
	}
}

// A failed reply leaves the thread open, never closed without saying why.
// The row is stamped all the same: no later diff holds the fix to retry on.
func TestFailedReplyLeavesTheThreadOpen(t *testing.T) {
	h := fixedHarness(t, "func new() {}")
	h.bb.replyErr = errors.New("boom")

	h.r.reviewInline(context.Background(), prPayload(webhook.EventFromRefUpdated), false)

	if want := []string{"reply:501"}; !slices.Equal(h.bb.Calls, want) {
		t.Errorf("calls = %v, want %v", h.bb.Calls, want)
	}
	if len(h.st.Fixed) != 1 {
		t.Errorf("fixed = %v, want the row stamped", h.st.Fixed)
	}
	if len(h.bb.Posted) != 1 {
		t.Errorf("summary posts = %d, want the run to finish", len(h.bb.Posted))
	}
}

// A reply Bitbucket refuses because the author resolved the thread first is
// not a failure: no resolve call, the row stamped, INFO not WARN.
func TestReplyOnResolvedThreadStampsQuietly(t *testing.T) {
	h := fixedHarness(t, "func new() {}")
	h.bb.replyErr = &bitbucket.StatusError{Status: 400,
		Body: `{"errors":[{"message":"Reply cannot be made to resolved thread."}]}`}
	var buf bytes.Buffer
	h.r.log = slog.New(slog.NewTextHandler(&buf, nil))

	h.r.reviewInline(context.Background(), prPayload(webhook.EventFromRefUpdated), false)

	if want := []string{"reply:501"}; !slices.Equal(h.bb.Calls, want) {
		t.Errorf("calls = %v, want %v", h.bb.Calls, want)
	}
	if len(h.st.Fixed) != 1 {
		t.Errorf("fixed = %v, want the row stamped", h.st.Fixed)
	}
	logs := buf.String()
	wantLogged(t, logs, "thread resolved already", "reply posted no, thread resolved no")
	if strings.Contains(logs, "level=WARN") {
		t.Errorf("logged as a warning:\n%s", logs)
	}
}

func TestFailedResolveDoesNotFailTheRun(t *testing.T) {
	h := fixedHarness(t, "func new() {}")
	h.bb.resolveErr = errors.New("boom")

	h.r.reviewInline(context.Background(), prPayload(webhook.EventFromRefUpdated), false)

	if len(h.st.Fixed) != 1 || len(h.bb.Posted) != 1 {
		t.Errorf("fixed = %v, summary posts = %d", h.st.Fixed, len(h.bb.Posted))
	}
}

// No run row: the thread is resolved, so the row is stamped with no run
// rather than left to be claimed again.
func TestFixedIsStampedWithoutARunRow(t *testing.T) {
	h := fixedHarness(t, "func new() {}")
	h.st.runErr = errors.New("db down")

	h.r.reviewInline(context.Background(), prPayload(webhook.EventFromRefUpdated), false)

	if len(h.st.Fixed) != 1 || h.st.Fixed[0] != [2]int64{11, 0} {
		t.Errorf("fixed = %v, want row 11 stamped with run 0", h.st.Fixed)
	}
}

// A run that did not succeed posts nothing, and retires nothing.
func TestFixedClaimOnAFailedRunIsIgnored(t *testing.T) {
	h := fixedHarness(t, "func new() {}")
	h.llm.review.Outcome = inference.OutcomeUnparseable

	h.r.reviewInline(context.Background(), prPayload(webhook.EventFromRefUpdated), false)

	if len(h.bb.Calls) != 0 || len(h.st.Fixed) != 0 {
		t.Errorf("calls = %v, fixed = %v", h.bb.Calls, h.st.Fixed)
	}
}

// appliedHarness is fixedHarness with the finding's suggestion applied in
// Bitbucket: comment 501 reads suggestionState APPLIED.
func appliedHarness(t *testing.T, evidence ...string) *harness {
	t.Helper()
	h := fixedHarness(t, evidence...)
	h.bb.comments[501].Properties.SuggestionState = "APPLIED"
	return h
}

// An applied suggestion retires the finding with no model involved:
// stamped applied with the run id, no reply, thread left open.
func TestAppliedSuggestionIsStampedOnly(t *testing.T) {
	h := appliedHarness(t)
	h.llm.review.Review.Fixed = nil

	h.r.reviewInline(context.Background(), prPayload(webhook.EventFromRefUpdated), false)

	if len(h.st.Applied) != 1 || h.st.Applied[0] != [2]int64{11, 1} {
		t.Errorf("applied = %v, want row 11 stamped by run 1", h.st.Applied)
	}
	if len(h.bb.Calls) != 0 || len(h.bb.Replies) != 0 || len(h.st.Fixed) != 0 || len(h.st.Closed) != 0 {
		t.Errorf("calls = %v, replies = %+v, fixed = %v, closed = %v: want the applied stamp only",
			h.bb.Calls, h.bb.Replies, h.st.Fixed, h.st.Closed)
	}
	if p := h.llm.Reviews[0].Prompt; strings.Contains(p, "a.go:2 [issue]") {
		t.Errorf("an applied finding must leave the previously-posted block:\n%s", p)
	}
	inSummary := func(h *harness) bool {
		for _, c := range append(h.bb.Posted, h.bb.Updates...) {
			if strings.Contains(c.Text, "old() leaks") {
				return true
			}
		}
		return false
	}
	if inSummary(h) {
		t.Errorf("an applied finding must leave the PR summary: %+v", h.bb.Posted)
	}
	open := fixedHarness(t)
	open.llm.review.Review.Fixed = nil
	open.r.reviewInline(context.Background(), prPayload(webhook.EventFromRefUpdated), false)
	if !inSummary(open) {
		t.Errorf("control: an open finding must be in the PR summary: %+v", open.bb.Posted)
	}
	if n := slices.Index(h.bb.FetchedC, 501); n < 0 || slices.Index(h.bb.FetchedC[n+1:], 501) >= 0 {
		t.Errorf("fetched = %v, want comment 501 read once", h.bb.FetchedC)
	}
}

// Applied wins over a resolved thread: fixed, never stamped closed.
func TestAppliedSuggestionOnAResolvedThreadIsApplied(t *testing.T) {
	h := appliedHarness(t)
	h.bb.comments[501].ThreadResolved = true

	h.r.reviewInline(context.Background(), prPayload(webhook.EventFromRefUpdated), false)

	if len(h.st.Applied) != 1 || len(h.st.Closed) != 0 {
		t.Errorf("applied = %v, closed = %v: want applied, not closed", h.st.Applied, h.st.Closed)
	}
}

// A model claim on an applied finding changes nothing: one applied stamp,
// no reply, no resolve.
func TestAppliedSuggestionWinsOverAFixedClaim(t *testing.T) {
	h := appliedHarness(t, "func new() {}")

	h.r.reviewInline(context.Background(), prPayload(webhook.EventFromRefUpdated), false)

	if len(h.st.Applied) != 1 || len(h.st.Fixed) != 0 || len(h.bb.Calls) != 0 || len(h.bb.Replies) != 0 {
		t.Errorf("applied = %v, fixed = %v, calls = %v, replies = %+v: want one applied stamp only",
			h.st.Applied, h.st.Fixed, h.bb.Calls, h.bb.Replies)
	}
}

// Bitbucket decides, not a diff: a full review retires it too.
func TestAppliedSuggestionRetiresOnAFullReview(t *testing.T) {
	h := appliedHarness(t)
	h.st.lastCommit, h.st.hasLast = "", false

	h.r.reviewInline(context.Background(), prPayload(webhook.EventFromRefUpdated), false)

	if len(h.st.Applied) != 1 || h.st.Applied[0] != [2]int64{11, 1} || len(h.bb.Calls) != 0 {
		t.Errorf("applied = %v, calls = %v: want row 11 stamped, no reply or resolve", h.st.Applied, h.bb.Calls)
	}
}

// The summary's "fixed since the previous review" line counts applied
// ones, on a full review too.
func TestAppliedSuggestionCountsAsFixedInTheSummary(t *testing.T) {
	h := appliedHarness(t)
	h.st.lastCommit, h.st.hasLast = "", false

	h.r.reviewInline(context.Background(), prPayload(webhook.EventFromRefUpdated), false)

	found := false
	for _, c := range append(h.bb.Posted, h.bb.Updates...) {
		found = found || strings.Contains(c.Text, "1 earlier finding fixed since the previous review.")
	}
	if !found {
		t.Errorf("summary lacks the fixed-earlier line: %+v", h.bb.Posted)
	}
}

// The author took noergler's own fix: the same finding right after is a
// repeat, held back, as for a closed one.
func TestAppliedSuggestionHoldsBackARepeat(t *testing.T) {
	h := appliedHarness(t)
	h.llm.review.Review.Fixed = nil
	h.llm.review.Review.Findings = []inference.ReviewFinding{finding("a.go", 2, "issue", "old() leaks again")}

	h.r.reviewInline(context.Background(), prPayload(webhook.EventFromRefUpdated), false)

	if len(h.bb.Inline) != 0 || len(h.bb.InlineTasks) != 0 {
		t.Errorf("inline = %+v: a repeat of an applied finding must be held back", h.bb.Inline)
	}
	if len(h.st.Applied) != 1 {
		t.Errorf("applied = %v, want row 11 stamped", h.st.Applied)
	}
}

// A run that did not succeed stamps nothing: the next review reads it again.
func TestAppliedSuggestionOnAFailedRunIsNotStamped(t *testing.T) {
	h := appliedHarness(t)
	h.llm.review.Outcome = inference.OutcomeUnparseable

	h.r.reviewInline(context.Background(), prPayload(webhook.EventFromRefUpdated), false)

	if len(h.st.Applied) != 0 || len(h.bb.Calls) != 0 {
		t.Errorf("applied = %v, calls = %v", h.st.Applied, h.bb.Calls)
	}
}

// An applied task is resolved as a task, as a bot-fixed one is: the
// stamped row leaves every later review. No reply.
func TestAppliedSuggestionResolvesItsTask(t *testing.T) {
	h := blockingHarness(t)
	earlierTask(h, "No SQL in controllers.")
	h.bb.comments[501].Properties.SuggestionState = "APPLIED"

	h.r.reviewInline(context.Background(), prPayload(webhook.EventOpened), false)

	if !slices.Equal(h.bb.ResolvedTasks, []int{501}) || len(h.st.Applied) != 1 || len(h.bb.Replies) != 0 ||
		slices.Contains(h.bb.Calls, "resolve:501") {
		t.Errorf("resolved tasks = %v, applied = %v, replies = %v, calls = %v: want stamped, task resolved, no reply",
			h.bb.ResolvedTasks, h.st.Applied, h.bb.Replies, h.bb.Calls)
	}
}

// A task done already is not resolved again: stamped applied, never
// stamped closed, no task call.
func TestAppliedSuggestionOnADoneTaskResolvesNothing(t *testing.T) {
	h := blockingHarness(t)
	earlierTask(h, "No SQL in controllers.")
	h.bb.comments[501].Properties.SuggestionState = "APPLIED"
	h.bb.comments[501].State = "RESOLVED"

	h.r.reviewInline(context.Background(), prPayload(webhook.EventOpened), false)

	if len(h.bb.ResolvedTasks) != 0 || len(h.st.Applied) != 1 || len(h.st.Closed) != 0 || len(h.bb.Calls) != 0 {
		t.Errorf("resolved tasks = %v, applied = %v, closed = %v, calls = %v: want the applied stamp only",
			h.bb.ResolvedTasks, h.st.Applied, h.st.Closed, h.bb.Calls)
	}
}
