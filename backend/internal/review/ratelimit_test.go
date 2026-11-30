package review

import (
	"context"
	"errors"
	"strings"
	"testing"
	"time"

	"github.com/trick77/noergler/internal/inference"
	"github.com/trick77/noergler/internal/lang"
	"github.com/trick77/noergler/internal/render"
	"github.com/trick77/noergler/internal/store"
	"github.com/trick77/noergler/internal/webhook"
)

const ignoredText = "This PR is ignored: it is too large for the AI model."

func rateLimited(h *harness) {
	h.llm.review = inference.ReviewResult{
		Outcome: inference.OutcomeRateLimited,
		Review:  inference.ParsedReview{Summary: inference.NewReviewSummary()},
	}
}

// rateLimitIgnoredHarness is a PR ignored for good, its summary 55 kept.
func rateLimitIgnoredHarness(t *testing.T) *harness {
	t.Helper()
	h := newHarness(t, nil)
	now := time.Now()
	h.st.summary = &store.SummaryComment{ID: 55, Version: 1}
	h.st.skipState = &store.SkipState{ID: 1, IgnoredAt: &now, IgnoreReason: store.IgnoreRateLimited, Summary: h.st.summary}
	h.bb.setComment(55, "## PR review summary\n\nOverview.", 1)
	return h
}

// A prompt at or below the trust threshold never counts: load from other
// teams must never ignore a normal PR. As OutcomeError: nothing posted, no
// upsert, the attempt recorded as rate_limited.
func TestRateLimitBelowTheThresholdCountsNothing(t *testing.T) {
	h := newHarness(t, nil)
	rateLimited(h)

	for range 3 {
		h.r.reviewInline(context.Background(), prPayload(webhook.EventOpened), false)
	}

	if h.st.RateLimitFailures != 0 || h.st.RateLimited != 0 {
		t.Errorf("counter %d, marked %d: a small prompt must not count", h.st.RateLimitFailures, h.st.RateLimited)
	}
	if len(h.bb.Posted)+len(h.bb.Updates) != 0 || len(h.st.Upserts) != 0 {
		t.Errorf("posted %d, updated %d, upserted %d: want nothing", len(h.bb.Posted), len(h.bb.Updates), len(h.st.Upserts))
	}
	if len(h.st.Attempts) != 3 || h.st.Attempts[0].Outcome != "rate_limited" {
		t.Errorf("attempts = %+v", h.st.Attempts)
	}
}

// Above the threshold the first rate limit posts nothing; the second
// ignores the PR for good and puts the banner on top of the live summary.
func TestRateLimitAboveTheThresholdIgnoresOnTheSecond(t *testing.T) {
	h := newHarness(t, nil)
	h.llm.threshold = 1
	rateLimited(h)
	h.st.summary = &store.SummaryComment{ID: 55, Version: 1}
	h.bb.setComment(55, "## PR review summary\n\nOverview.", 1)

	h.r.reviewInline(context.Background(), prPayload(webhook.EventOpened), false)
	if h.st.RateLimitFailures != 1 || h.st.RateLimited != 0 {
		t.Fatalf("first: counter %d, marked %d", h.st.RateLimitFailures, h.st.RateLimited)
	}
	if len(h.bb.Posted)+len(h.bb.Updates) != 0 {
		t.Fatalf("first: posted %d, updated %d, want nothing", len(h.bb.Posted), len(h.bb.Updates))
	}

	h.r.reviewInline(context.Background(), prPayload(webhook.EventOpened), false)
	if h.st.RateLimitFailures != 2 || h.st.RateLimited != 1 || !h.st.skipState.RateLimitIgnored() {
		t.Fatalf("second: counter %d, marked %d, state %+v", h.st.RateLimitFailures, h.st.RateLimited, h.st.skipState)
	}
	if len(h.bb.Posted) != 0 {
		t.Errorf("posted %d fresh comments: the banner goes on the summary", len(h.bb.Posted))
	}
	body := h.bb.comments[55].Text
	if !strings.HasPrefix(body, render.RateLimitIgnoreBannerSentinel) || !strings.Contains(body, "`src1`") ||
		!strings.HasSuffix(body, "## PR review summary\n\nOverview.") {
		t.Errorf("summary =\n%s", body)
	}
	for _, a := range h.st.Attempts {
		if a.Outcome != "rate_limited" {
			t.Errorf("attempt outcome = %q, want rate_limited", a.Outcome)
		}
	}

	// From now on every push is skipped, no model call.
	reviews := len(h.llm.Reviews)
	h.r.reviewInline(context.Background(), prPayload(webhook.EventFromRefUpdated), false)
	if len(h.llm.Reviews) != reviews {
		t.Error("an ignored PR was reviewed again")
	}
	last := h.st.Attempts[len(h.st.Attempts)-1]
	if last.Outcome != "skipped" || last.Reason != string(SkipRateLimitIgnored) {
		t.Errorf("last attempt = %+v, want skipped %s", last, SkipRateLimitIgnored)
	}
}

// With no summary yet the banner becomes the summary.
func TestRateLimitBannerIsTheSummaryWhenThereIsNone(t *testing.T) {
	h := newHarness(t, nil)
	h.llm.threshold = 1
	rateLimited(h)

	h.r.reviewInline(context.Background(), prPayload(webhook.EventOpened), false)
	h.r.reviewInline(context.Background(), prPayload(webhook.EventOpened), false)

	if len(h.bb.Posted) != 1 || !strings.HasPrefix(h.bb.Posted[0].Text, render.RateLimitIgnoreBannerSentinel) {
		t.Fatalf("posted = %+v, want the banner as the summary", h.bb.Posted)
	}
	if h.st.summary == nil {
		t.Error("the banner is not tracked as the summary")
	}
}

func TestCheckSkipStateRateLimitIgnored(t *testing.T) {
	h := rateLimitIgnoredHarness(t)
	if got := h.r.checkSkipState(context.Background(), store.PRKey{Project: "PROJ", Repo: "my-repo", PRID: 42}, "PROJ/my-repo#42"); got != SkipRateLimitIgnored {
		t.Errorf("checkSkipState = %q, want %q", got, SkipRateLimitIgnored)
	}
}

// Every mention on an ignored PR gets the fixed text: no model call, no
// review, nothing reactivated or resumed.
func TestMentionOnARateLimitIgnoredPR(t *testing.T) {
	for _, text := range []string{"@noergler", "@noergler review", "@noergler weiter beobachten", "@noergler what does this do?", "@noergler stop"} {
		t.Run(text, func(t *testing.T) {
			h := rateLimitIgnoredHarness(t)

			h.r.HandleMention(context.Background(), mentionPayload(text, "alice"), "platform", &inlineScheduler{})

			if n := len(h.llm.Reviews) + len(h.llm.Mentions) + len(h.llm.Replies); n != 0 {
				t.Errorf("%d model calls, want none", n)
			}
			if h.st.Reactived != 0 || len(h.st.Stops) != 0 || !h.st.skipState.RateLimitIgnored() {
				t.Errorf("reactivated %d, stops %v, state %+v", h.st.Reactived, h.st.Stops, h.st.skipState)
			}
			if len(h.bb.Replies) != 1 || !strings.HasPrefix(h.bb.Replies[0].Text, ignoredText) {
				t.Errorf("replies = %+v", h.bb.Replies)
			}
		})
	}
}

// Someone other than the author asking for a change is still told only the
// author may.
func TestMentionOnARateLimitIgnoredPRKeepsTheAuthorOnlyRule(t *testing.T) {
	h := rateLimitIgnoredHarness(t)

	h.r.HandleMention(context.Background(), mentionPayload("@noergler please fix the merge conflict", "bob"), "platform", &inlineScheduler{})

	if len(h.bb.Replies) != 1 || strings.Contains(h.bb.Replies[0].Text, ignoredText) {
		t.Errorf("replies = %+v, want the author-only answer", h.bb.Replies)
	}
	if n := len(h.llm.Mentions) + len(h.llm.Conflicts); n != 0 {
		t.Errorf("%d model calls, want none", n)
	}
}

// The author's reply on a finding gets the fixed text; with a mention it is
// the mention path's, which answers the same.
func TestFindingReplyOnARateLimitIgnoredPR(t *testing.T) {
	h, p := replyHarness(t)
	now := time.Now()
	h.st.skipState = &store.SkipState{ID: 1, IgnoredAt: &now, IgnoreReason: store.IgnoreRateLimited}

	handled, handedOff := h.r.HandleFindingReply(context.Background(), p, "payments", &inlineScheduler{})
	if !handled || handedOff {
		t.Errorf("plain: handled %v, handed off %v", handled, handedOff)
	}
	if len(h.llm.Replies) != 0 || len(h.bb.Replies) != 1 || !strings.HasPrefix(h.bb.Replies[0].Text, ignoredText) {
		t.Errorf("model calls %d, replies %+v", len(h.llm.Replies), h.bb.Replies)
	}

	p.Comment.Text = "@noergler review"
	if handled, _ := h.r.HandleFindingReply(context.Background(), p, "payments", &inlineScheduler{}); handled {
		t.Error("mention: handled here, want the mention path")
	}
	if len(h.llm.Replies)+len(h.llm.Reviews) != 0 || h.st.Reactived != 0 {
		t.Errorf("mention: %d calls, reactivated %d", len(h.llm.Replies)+len(h.llm.Reviews), h.st.Reactived)
	}
}

// A Q&A or a finding reply that hits the rate limit gets a short reply,
// on any PR, and never counts toward ignoring it.
func TestQuestionAndReplyRateLimitedSayBusy(t *testing.T) {
	h := newHarness(t, nil)
	h.llm.threshold = 1
	h.llm.mention = inference.MentionResult{Outcome: inference.OutcomeRateLimited}
	h.r.HandleMention(context.Background(), mentionPayload("@noergler what does this do?", "alice"), "platform", &inlineScheduler{})
	if len(h.bb.Replies) != 1 || h.bb.Replies[0].Text != "The AI model is busy right now, please ask again later." {
		t.Errorf("Q&A replies = %+v", h.bb.Replies)
	}
	if h.st.RateLimitFailures != 0 || h.st.RateLimited != 0 {
		t.Errorf("Q&A counted: %d, marked %d", h.st.RateLimitFailures, h.st.RateLimited)
	}

	h, p := replyHarness(t)
	h.llm.threshold = 1
	h.llm.reply = inference.FindingReplyResult{Outcome: inference.OutcomeRateLimited}
	h.r.HandleFindingReply(context.Background(), p, "payments", &inlineScheduler{})
	if len(h.bb.Replies) != 1 || h.bb.Replies[0].Text != "The AI model is busy right now, please ask again later." {
		t.Errorf("finding replies = %+v", h.bb.Replies)
	}
	if h.st.RateLimitFailures != 0 || len(h.st.Replied) != 0 {
		t.Errorf("reply counted %d, stamped %v", h.st.RateLimitFailures, h.st.Replied)
	}
}

func TestRateLimitTextsSayNothingTheyMustNot(t *testing.T) {
	for _, s := range []string{rateLimitIgnoredReply(lang.DE), rateLimitIgnoredReply(lang.EN),
		modelBusyReply(lang.DE), modelBusyReply(lang.EN)} {
		for _, banned := range []string{"Gateway", "Azure", "Rate-Limit", "rate limit", "gesperrt", "blocked", "ß"} {
			if strings.Contains(s, banned) {
				t.Errorf("%q says %q", s, banned)
			}
		}
	}
}

// A review that gets through resets the counter: only consecutive
// large-prompt failures count toward the ignore.
func TestSuccessfulReviewResetsTheRateLimitCounter(t *testing.T) {
	h := newHarness(t, nil)
	h.llm.threshold = 1
	rateLimited(h)
	h.r.reviewInline(context.Background(), prPayload(webhook.EventOpened), false)
	if h.st.RateLimitFailures != 1 {
		t.Fatalf("counter = %d, want 1", h.st.RateLimitFailures)
	}

	h.llm.review = inference.ReviewResult{Outcome: inference.OutcomeOK, Review: inference.ParsedReview{Summary: inference.NewReviewSummary()}}
	h.r.reviewInline(context.Background(), prPayload(webhook.EventOpened), false)
	if h.st.RateLimitFailures != 0 || h.st.RateLimitResets != 1 {
		t.Fatalf("after a success: counter %d, resets %d", h.st.RateLimitFailures, h.st.RateLimitResets)
	}

	rateLimited(h)
	h.r.reviewInline(context.Background(), prPayload(webhook.EventOpened), false)
	if h.st.RateLimitFailures != 1 || h.st.RateLimited != 0 {
		t.Errorf("a failure after a success: counter %d, marked %d, want 1 and not ignored", h.st.RateLimitFailures, h.st.RateLimited)
	}
}

// The store first: a failed mark posts nothing, no banner for an ignore
// the store never recorded.
func TestFailedRateLimitMarkPostsNothing(t *testing.T) {
	h := newHarness(t, nil)
	h.llm.threshold = 1
	rateLimited(h)
	h.st.markRateLimitedErr = errors.New("db down")
	h.st.summary = &store.SummaryComment{ID: 55, Version: 1}
	h.bb.setComment(55, "## PR review summary\n\nOverview.", 1)

	h.r.reviewInline(context.Background(), prPayload(webhook.EventOpened), false)
	h.r.reviewInline(context.Background(), prPayload(webhook.EventOpened), false)

	if len(h.bb.Posted)+len(h.bb.Updates) != 0 {
		t.Errorf("posted %d, updated %d, want nothing", len(h.bb.Posted), len(h.bb.Updates))
	}
	if h.st.skipState.RateLimitIgnored() {
		t.Error("ignored although the mark failed")
	}
}

// A banner a Bitbucket blip lost is put back by the next push, once; one
// that is there is left alone.
func TestRateLimitBannerSelfHeals(t *testing.T) {
	h := rateLimitIgnoredHarness(t)

	h.r.reviewInline(context.Background(), prPayload(webhook.EventFromRefUpdated), false)
	if len(h.bb.Updates) != 1 || len(h.bb.Posted) != 0 {
		t.Fatalf("updated %d, posted %d, want the banner placed once", len(h.bb.Updates), len(h.bb.Posted))
	}
	body := h.bb.comments[55].Text
	if !strings.HasPrefix(body, render.RateLimitIgnoreBannerSentinel) || !strings.HasSuffix(body, "Overview.") {
		t.Errorf("summary =\n%s", body)
	}

	h.r.reviewInline(context.Background(), prPayload(webhook.EventFromRefUpdated), false)
	if len(h.bb.Updates) != 1 || len(h.bb.Posted) != 0 || len(h.llm.Reviews) != 0 {
		t.Errorf("second push: updated %d, posted %d, reviews %d, want no edit", len(h.bb.Updates), len(h.bb.Posted), len(h.llm.Reviews))
	}
}

// An ignored PR without any summary gets the banner as its summary.
func TestRateLimitBannerSelfHealsWithoutASummary(t *testing.T) {
	h := newHarness(t, nil)
	now := time.Now()
	h.st.skipState = &store.SkipState{ID: 1, IgnoredAt: &now, IgnoreReason: store.IgnoreRateLimited}

	h.r.reviewInline(context.Background(), prPayload(webhook.EventFromRefUpdated), false)

	if len(h.bb.Posted) != 1 || !strings.HasPrefix(h.bb.Posted[0].Text, render.RateLimitIgnoreBannerSentinel) {
		t.Errorf("posted = %+v, want the banner as the summary", h.bb.Posted)
	}
}

// The fixed text answers only a plain reply that would reach the model.
func TestPlainReplyOnARateLimitIgnoredPROnlyWhereAnswerOwed(t *testing.T) {
	ignore := func(h *harness) {
		now := time.Now()
		h.st.skipState = &store.SkipState{ID: 1, IgnoredAt: &now, IgnoreReason: store.IgnoreRateLimited}
	}

	t.Run("author not opted in", func(t *testing.T) {
		h, p := replyHarness(t)
		ignore(h)
		h.r.SetAuthorLists([]string{"bob"}, nil)
		h.r.HandleFindingReply(context.Background(), p, "payments", &inlineScheduler{})
		if len(h.bb.Replies) != 0 || len(h.llm.Replies) != 0 {
			t.Errorf("replies %+v, calls %d, want nothing", h.bb.Replies, len(h.llm.Replies))
		}
	})
	t.Run("thread answered already", func(t *testing.T) {
		h, p := replyHarness(t)
		ignore(h)
		at := time.Now()
		h.st.byComment[501].RepliedAt = &at
		p.Comment.Text = "thanks"
		h.r.HandleFindingReply(context.Background(), p, "payments", &inlineScheduler{})
		if len(h.bb.Replies) != 0 || len(h.llm.Replies) != 0 {
			t.Errorf("replies %+v, calls %d, want nothing", h.bb.Replies, len(h.llm.Replies))
		}
	})
	t.Run("answer owed", func(t *testing.T) {
		h, p := replyHarness(t)
		ignore(h)
		h.r.HandleFindingReply(context.Background(), p, "payments", &inlineScheduler{})
		if len(h.llm.Replies) != 0 || len(h.bb.Replies) != 1 || !strings.HasPrefix(h.bb.Replies[0].Text, ignoredText) {
			t.Errorf("calls %d, replies %+v", len(h.llm.Replies), h.bb.Replies)
		}
	})
}

// A fix-only pass that hits the rate limit stays silent: anything but a
// fix request goes unanswered there by design.
func TestFixOnlyReplyRateLimitedStaysSilent(t *testing.T) {
	h, p := replyHarness(t)
	at := time.Now()
	h.st.byComment[501].RepliedAt = &at
	h.llm.reply = inference.FindingReplyResult{Outcome: inference.OutcomeRateLimited}

	h.r.HandleFindingReply(context.Background(), p, "payments", &inlineScheduler{})

	if len(h.llm.Replies) != 1 {
		t.Fatalf("calls = %d, want the fix-only call", len(h.llm.Replies))
	}
	if len(h.bb.Replies) != 0 {
		t.Errorf("replies = %+v, want none", h.bb.Replies)
	}
}
