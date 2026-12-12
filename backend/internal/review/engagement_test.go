package review

import (
	"context"
	"testing"

	"github.com/trick77/noergler/internal/inference"
	"github.com/trick77/noergler/internal/store"
)

// Every comment that tags noergler or replies to one of its comments counts
// once as an engagement, by what came of it (user, 2026-11-17); a fix
// request counts as a fix and a review asked by mention as a run, never
// also as an engagement.
func TestEngagementIsCountedOnceByOutcome(t *testing.T) {
	mention := func(t *testing.T, res inference.MentionResult, text string) *harness {
		h := newHarness(t, nil)
		h.llm.mention = res
		h.r.HandleMention(context.Background(), mentionPayload(text, "alice"), "platform", &inlineScheduler{})
		return h
	}
	for name, c := range map[string]struct {
		run  func(t *testing.T) *harness
		want []engagement
	}{
		"Q&A answered": {func(t *testing.T) *harness {
			return mention(t, inference.MentionResult{Outcome: inference.OutcomeOK, Answer: "It locks."}, "@noergler why?")
		}, []engagement{{77, store.EngagementMention, store.EngagementAnswered}}},
		"Q&A failed": {func(t *testing.T) *harness {
			return mention(t, inference.MentionResult{Outcome: inference.OutcomeError}, "@noergler why?")
		}, []engagement{{77, store.EngagementMention, store.EngagementFailed}}},
		"Q&A timed out": {func(t *testing.T) *harness {
			return mention(t, inference.MentionResult{Outcome: inference.OutcomeTimedOut}, "@noergler why?")
		}, []engagement{{77, store.EngagementMention, store.EngagementFailed}}},
		"review by mention is a run": {func(t *testing.T) *harness {
			h := newHarness(t, nil)
			h.llm.review = okResultWith()
			h.r.HandleMention(context.Background(), mentionPayload("@noergler review", "alice"), "platform", &inlineScheduler{})
			return h
		}, nil},
		"finding reply answered": {func(t *testing.T) *harness {
			h, p := replyHarness(t)
			h.r.HandleFindingReply(context.Background(), p, "payments", &inlineScheduler{})
			return h
		}, []engagement{{900, store.EngagementReply, store.EngagementAnswered}}},
		"order by another under a finding": {func(t *testing.T) *harness {
			h, p := replyHarness(t)
			h.st.skipState = &store.SkipState{ID: 1}
			p.Comment.Author.Name, p.Comment.Text = "bob", "fix it"
			h.r.HandleFindingReply(context.Background(), p, "payments", &inlineScheduler{})
			return h
		}, []engagement{{900, store.EngagementReply, store.EngagementAuthorOnly}}},
		"fix request is a fix": {func(t *testing.T) *harness {
			h, p := fixHarness(t)
			h.r.HandleFindingReply(context.Background(), p, "payments", &inlineScheduler{})
			if len(h.st.Fixes) != 1 {
				t.Errorf("fixes = %+v, want the request counted as a fix", h.st.Fixes)
			}
			return h
		}, nil},
	} {
		t.Run(name, func(t *testing.T) {
			h := c.run(t)
			if len(h.st.Engagements) != len(c.want) {
				t.Fatalf("engagements = %+v, want %+v", h.st.Engagements, c.want)
			}
			for i, e := range c.want {
				if h.st.Engagements[i] != e {
					t.Errorf("engagement %d = %+v, want %+v", i, h.st.Engagements[i], e)
				}
			}
		})
	}
}

// A mention on a PR with no row yet still counts: the row is written, as
// the Q&A writes it, then the comment counted; one row, one upsert.
func TestEngagementOnAPRWithoutARowWritesTheRow(t *testing.T) {
	h := newHarness(t, nil)
	h.st.noPRRow = true

	h.r.HandleMention(context.Background(), mentionPayload("@noergler english", "alice"), "platform", &inlineScheduler{})

	if len(h.st.Upserts) != 1 || len(h.st.Engagements) != 1 ||
		h.st.Engagements[0] != (engagement{77, store.EngagementMention, store.EngagementAnswered}) {
		t.Errorf("upserts = %d, engagements = %+v", len(h.st.Upserts), h.st.Engagements)
	}
}
