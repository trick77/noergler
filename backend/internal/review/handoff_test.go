package review

import (
	"bytes"
	"errors"
	"log/slog"
	"strings"
	"testing"
	"time"

	"github.com/trick77/noergler/internal/bitbucket"
	"github.com/trick77/noergler/internal/lang"
	"github.com/trick77/noergler/internal/render"
	"github.com/trick77/noergler/internal/store"
	"github.com/trick77/noergler/internal/webhook"
)

const handoffSummaryID = 900

// handoffHarness is a reviewed PR whose summary is comment 900 and whose
// findings sit on the given comment ids, every thread open.
func handoffHarness(t *testing.T, commentIDs ...int) *harness {
	t.Helper()
	h := newHarness(t, nil)
	h.st.skipState = &store.SkipState{ID: 7, Summary: &store.SummaryComment{ID: handoffSummaryID, Version: 3}}
	h.bb.comments[handoffSummaryID] = &bitbucket.Comment{ID: handoffSummaryID, Version: 3, Text: "## Summary\n\nbody"}
	for i, id := range commentIDs {
		cid := id
		h.st.existing = append(h.st.existing, store.Finding{
			ID: int64(i + 1), FilePath: "src/a.go", LineNumber: 10 + i, BitbucketCommentID: &cid,
		})
		h.bb.comments[id] = &bitbucket.Comment{ID: id, Text: "**Issue:** x"}
	}
	return h
}

func readyPayload() *webhook.Payload {
	p := prPayload(webhook.EventModified)
	was := true
	p.PreviousDraft = &was
	return p
}

func summaryText(h *harness) string { return h.bb.comments[handoffSummaryID].Text }

func TestReadyForReviewListsOpenThreadsOnTheSummary(t *testing.T) {
	h := handoffHarness(t, 501, 502, 503)
	h.bb.comments[502].ThreadResolved = true // resolved by a human

	h.r.HandleReadyForReview(t.Context(), readyPayload())

	got := summaryText(h)
	if !strings.HasPrefix(got, render.HandoffBannerSentinel+"\n🔎 **Ready for review** - 2 noergler threads still open: ") {
		t.Fatalf("summary does not open with the handoff banner:\n%s", got)
	}
	for _, want := range []string{
		"[`src/a.go:10`](https://bb.test/projects/PROJ/repos/my-repo/pull-requests/42/overview?commentId=501)",
		"[`src/a.go:12`](https://bb.test/projects/PROJ/repos/my-repo/pull-requests/42/overview?commentId=503)",
		"## Summary\n\nbody",
	} {
		if !strings.Contains(got, want) {
			t.Errorf("summary lacks %q:\n%s", want, got)
		}
	}
	if strings.Contains(got, "commentId=502") {
		t.Errorf("a resolved thread is listed:\n%s", got)
	}
	if v := h.bb.UpdateVersions; len(v) != 1 || v[0] != 3 {
		t.Errorf("update versions = %v, want the live 3", v)
	}
	if len(h.st.Summaries) != 1 || h.st.Summaries[0].ID != handoffSummaryID {
		t.Errorf("summary version not stored: %+v", h.st.Summaries)
	}
	if len(h.llm.Mentions) != 0 || len(h.llm.Reviews) != 0 || len(h.st.Runs) != 0 {
		t.Error("the handoff must not call the model or write a run")
	}
}

func TestReadyForReviewWritesNothingWhenEveryThreadIsClosed(t *testing.T) {
	h := handoffHarness(t, 501, 502)
	var logs bytes.Buffer
	h.r.log = slog.New(slog.NewTextHandler(&logs, nil))
	h.bb.comments[501].ThreadResolved = true
	delete(h.bb.comments, 502) // deleted thread: closed

	h.r.HandleReadyForReview(t.Context(), readyPayload())

	if len(h.bb.Updates) != 0 {
		t.Errorf("updated the summary with nothing open: %+v", h.bb.Updates)
	}
	if !strings.Contains(logs.String(), `msg="draft -> ready, noergler threads counted" open_count=0 posted_count=2`) {
		t.Errorf("missing the decision log line:\n%s", logs.String())
	}
}

// ready -> draft -> ready with the threads closed in between: the old banner
// goes, the rest of the summary stays.
func TestReadyForReviewRemovesAnEarlierBannerOnceAllIsClosed(t *testing.T) {
	h := handoffHarness(t, 501)
	h.bb.comments[501].ThreadResolved = true
	old := render.HandoffBanner(lang.EN, []render.HandoffThread{{File: "src/a.go", Line: 10, URL: "u"}})
	h.bb.comments[handoffSummaryID].Text = old + "\n\n## Summary\n\nbody"

	h.r.HandleReadyForReview(t.Context(), readyPayload())

	if got := summaryText(h); got != "## Summary\n\nbody" {
		t.Errorf("summary = %q, want the banner gone and the body kept", got)
	}
}

func TestReadyForReviewCountsAnUnreadableThreadAsOpen(t *testing.T) {
	h := handoffHarness(t, 501)
	h.bb.fetchErr = map[int]error{501: &bitbucket.StatusError{Method: "GET", Path: "/comments", Status: 500}}

	h.r.HandleReadyForReview(t.Context(), readyPayload())

	if !strings.Contains(summaryText(h), "1 noergler thread still open") {
		t.Errorf("an unreadable thread must count as open:\n%s", summaryText(h))
	}
}

// A thread a review stamped closed and someone reopened is open again: the
// handoff reads stamped threads too, names it and unstamps it.
func TestReadyForReviewSeesAReopenedThread(t *testing.T) {
	h := handoffHarness(t, 501)
	at := time.Now()
	h.st.existing[0].ClosedAt = &at

	h.r.HandleReadyForReview(t.Context(), readyPayload())

	if !strings.Contains(summaryText(h), render.HandoffBannerSentinel) {
		t.Errorf("a reopened thread must be in the banner:\n%s", summaryText(h))
	}
	if len(h.st.Reopened) != 1 || h.st.Reopened[0] != 1 {
		t.Errorf("reopened = %v, want the stamp cleared so the next review agrees", h.st.Reopened)
	}
}

// Applied after its thread was resolved and stamped: reviews never read it
// again, so the handoff unstamps it for the next review to retire.
func TestReadyForReviewUnstampsAClosedAppliedSuggestion(t *testing.T) {
	h := handoffHarness(t, 501, 502)
	stamped := time.Now().Add(-time.Hour)
	h.st.existing[1].ClosedAt = &stamped
	h.bb.comments[502].ThreadResolved = true
	h.bb.comments[502].Properties.SuggestionState = "APPLIED"

	h.r.HandleReadyForReview(t.Context(), readyPayload())

	if len(h.st.Reopened) != 1 || h.st.Reopened[0] != 2 {
		t.Errorf("reopened = %v, want row 2 unstamped", h.st.Reopened)
	}
	if got := summaryText(h); strings.Contains(got, "commentId=502") {
		t.Errorf("an applied thread is listed:\n%s", got)
	}
}

// A DB fault is not "no findings": the banner from an earlier switch stays.
func TestReadyForReviewLeavesTheSummaryWhenFindingsAreUnreadable(t *testing.T) {
	h := handoffHarness(t, 501)
	h.st.existingErr = errors.New("pool exhausted")

	h.r.HandleReadyForReview(t.Context(), readyPayload())

	if len(h.bb.Updates) != 0 {
		t.Errorf("rewrote the summary on a DB fault: %+v", h.bb.Updates)
	}
}

func TestReadyForReviewLeavesAlonePRsWithNothingToAnnotate(t *testing.T) {
	cases := map[string]func(h *harness, p *webhook.Payload){
		"merged": func(_ *harness, p *webhook.Payload) { p.PullRequest.State = "MERGED" },
		"ignored": func(h *harness, _ *webhook.Payload) {
			at := time.Now()
			h.st.skipState.IgnoredAt = &at
		},
	}
	for name, tweak := range cases {
		t.Run(name, func(t *testing.T) {
			h := handoffHarness(t, 501)
			p := readyPayload()
			tweak(h, p)
			h.r.HandleReadyForReview(t.Context(), p)
			if len(h.bb.Updates) != 0 || len(h.bb.Posted) != 0 {
				t.Errorf("wrote on a PR with nothing to annotate: updates %+v posted %+v", h.bb.Updates, h.bb.Posted)
			}
		})
	}
}
