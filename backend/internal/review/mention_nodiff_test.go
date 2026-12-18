package review

import (
	"context"
	"errors"
	"strings"
	"testing"

	"github.com/trick77/noergler/internal/inference"
	"github.com/trick77/noergler/internal/store"
)

// noDiffCase is a PR with no diff to show: the note the prompt carries and
// the fixed sentence that stands in for a missing answer.
type noDiffCase struct {
	name  string
	setup func(h *harness)
	note  string
	reply func(h *harness) string
}

func noDiffCases() []noDiffCase {
	return []noDiffCase{
		{
			name:  "no reviewable files",
			setup: func(h *harness) { h.bb.prDiff = addedFileDiff("go.sum", "example.com/mod v1.0.0 h1:hash") },
			note:  "This PR has no reviewable files.",
			reply: func(h *harness) string {
				return h.r.languageFor(context.Background(), "alice").Pick("Dieser PR enthält keine prüfbaren Dateien.",
					"No reviewable files in this PR.")
			},
		},
		{
			name:  "diff too large",
			setup: func(h *harness) { h.bb.prDiff, h.bb.prDiffErr = "", errDiffTooLarge },
			note:  "The diff exceeds 10 MiB and is not shown.",
			reply: func(h *harness) string {
				return h.r.languageFor(context.Background(), "alice").Pick(
					"Der Diff dieses PRs ist grösser als 10 MiB, zu gross, um Fragen dazu zu beantworten.",
					"This PR's diff exceeds 10 MiB, too large to answer questions about.")
			},
		},
	}
}

// A question on a PR with no diff to show goes to the model, tools and
// all, with the reason in the diff section: a question about noergler
// needs no diff.
func TestMentionWithoutDiffIsAnswered(t *testing.T) {
	for _, c := range noDiffCases() {
		t.Run(c.name, func(t *testing.T) {
			h := newHarness(t, nil)
			c.setup(h)
			h.llm.onMention = func(context.Context, []string, func(name, args string) string) string {
				return "A blocking rule is a line marked [blocking]."
			}

			h.r.HandleMention(context.Background(), mentionPayload("@noergler how do I define a blocking rule?", "alice"),
				"payments", &inlineScheduler{})

			if len(h.llm.Mentions) != 1 {
				t.Fatalf("model calls = %d, want 1", len(h.llm.Mentions))
			}
			req := h.llm.Mentions[0]
			if !strings.Contains(req.Prompt, c.note) {
				t.Errorf("prompt lacks the note %q", c.note)
			}
			if len(req.Tools) == 0 {
				t.Error("no tools offered on a PR without a diff")
			}
			if len(h.bb.Replies) != 1 || !strings.Contains(h.bb.Replies[0].Text, "A blocking rule is a line marked") {
				t.Fatalf("replies = %+v, want the model's answer", h.bb.Replies)
			}
			if strings.Contains(h.bb.Replies[0].Text, c.reply(h)) {
				t.Errorf("the fixed sentence was posted with an answer: %q", h.bb.Replies[0].Text)
			}
		})
	}
}

// The model giving no answer on such a PR posts the fixed sentence with
// the reason, once, in place of the usual notice: a failed call, a timeout,
// a rate limit, an empty answer.
func TestMentionWithoutDiffFallsBackToTheFixedReply(t *testing.T) {
	results := []struct {
		name    string
		result  inference.MentionResult
		outcome string
	}{
		{"gateway error", inference.MentionResult{Outcome: inference.OutcomeError, Err: errors.New("gateway down")},
			store.EngagementFailed},
		{"timeout", inference.MentionResult{Outcome: inference.OutcomeTimedOut, Err: errors.New("stream idle")},
			store.EngagementFailed},
		{"rate limited", inference.MentionResult{Outcome: inference.OutcomeRateLimited, Err: errors.New("429")},
			store.EngagementFailed},
		// The envelope parser trims: a blank answer arrives empty.
		{"empty answer", inference.MentionResult{Outcome: inference.OutcomeOK, Answer: ""},
			store.EngagementAnswered},
	}
	for _, c := range noDiffCases() {
		for _, res := range results {
			t.Run(c.name+"/"+res.name, func(t *testing.T) {
				h := newHarness(t, nil)
				c.setup(h)
				h.llm.mention = res.result

				h.r.HandleMention(context.Background(), mentionPayload("@noergler how do I define a blocking rule?", "alice"),
					"payments", &inlineScheduler{})

				if len(h.llm.Mentions) != 1 {
					t.Fatalf("model calls = %d, want 1", len(h.llm.Mentions))
				}
				if len(h.bb.Replies) != 1 || h.bb.Replies[0].Text != c.reply(h) {
					t.Fatalf("replies = %+v, want the fixed sentence %q only", h.bb.Replies, c.reply(h))
				}
				if len(h.st.Engagements) != 1 || h.st.Engagements[0].Outcome != res.outcome {
					t.Errorf("engagements = %+v, want one %v", h.st.Engagements, res.outcome)
				}
			})
		}
	}
}

// A failed diff fetch other than too large is no PR without a diff: no
// call, no reply, as before.
func TestMentionDiffFetchErrorIsNotAnswered(t *testing.T) {
	h := newHarness(t, nil)
	h.bb.prDiffErr = errors.New("bitbucket down")

	h.r.HandleMention(context.Background(), mentionPayload("@noergler how do I define a blocking rule?", "alice"),
		"payments", &inlineScheduler{})

	if len(h.llm.Mentions) != 0 || len(h.bb.Replies) != 0 {
		t.Errorf("model calls = %d, replies = %+v, want none", len(h.llm.Mentions), h.bb.Replies)
	}
}
