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

// After a bot switch the summary is the other account's: the banner edit is
// refused (403), so the bannered summary goes up fresh and is tracked.
func TestReadyForReviewRepostsAnotherAccountsSummary(t *testing.T) {
	h := handoffHarness(t, 501)
	h.bb.updateErr = &bitbucket.StatusError{Status: 403}

	h.r.HandleReadyForReview(t.Context(), readyPayload())

	if len(h.bb.Posted) != 1 || !strings.Contains(h.bb.Posted[0].Text, "## Summary\n\nbody") ||
		!strings.Contains(h.bb.Posted[0].Text, render.HandoffBannerSentinel) {
		t.Fatalf("posted = %+v, want the bannered summary", h.bb.Posted)
	}
	if len(h.st.Summaries) != 1 || h.st.Summaries[0].ID == handoffSummaryID {
		t.Errorf("the fresh comment is not tracked: %+v", h.st.Summaries)
	}
}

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

// An applied suggestion is fixed: not open in the banner, and not stamped
// by the handoff (the next review retires it with its run id).
func TestReadyForReviewLeavesAnAppliedSuggestionOut(t *testing.T) {
	h := handoffHarness(t, 501, 502)
	var logs bytes.Buffer
	h.r.log = slog.New(slog.NewTextHandler(&logs, nil))
	h.bb.comments[502].Properties.SuggestionState = "APPLIED"

	h.r.HandleReadyForReview(t.Context(), readyPayload())

	got := summaryText(h)
	if !strings.Contains(got, "commentId=501") || strings.Contains(got, "commentId=502") {
		t.Errorf("want 501 open and the applied 502 left out:\n%s", got)
	}
	if len(h.st.Applied) != 0 || len(h.st.Fixed) != 0 || len(h.st.Closed) != 0 || len(h.st.Reopened) != 0 {
		t.Errorf("applied = %v, fixed = %v, closed = %v, reopened = %v: the handoff stamps nothing",
			h.st.Applied, h.st.Fixed, h.st.Closed, h.st.Reopened)
	}
	// The applied thread is out of the count, not an open one less.
	if !strings.Contains(logs.String(), "draft -> ready, 1 of 1 noergler threads open") ||
		!strings.Contains(logs.String(), "left for the next review to retire") {
		t.Errorf("log lines:\n%s", logs.String())
	}
}

// Applied after its thread was resolved and stamped: reviews never read
// it again, so the handoff unstamps it for the next review to retire. A
// reopened and applied thread is unstamped once.
func TestReadyForReviewUnstampsAClosedAppliedSuggestion(t *testing.T) {
	h := handoffHarness(t, 501, 502, 503)
	stamped := time.Now().Add(-time.Hour)
	h.st.existing[1].ClosedAt = &stamped // 502: resolved, still
	h.st.existing[2].ClosedAt = &stamped // 503: reopened
	h.bb.comments[502].ThreadResolved = true
	h.bb.comments[502].Properties.SuggestionState = "APPLIED"
	h.bb.comments[503].Properties.SuggestionState = "APPLIED"

	h.r.HandleReadyForReview(t.Context(), readyPayload())

	if len(h.st.Reopened) != 2 || h.st.Reopened[0] != 2 || h.st.Reopened[1] != 3 {
		t.Errorf("reopened = %v, want rows 2 and 3 unstamped once each", h.st.Reopened)
	}
	if got := summaryText(h); strings.Contains(got, "commentId=502") || strings.Contains(got, "commentId=503") {
		t.Errorf("an applied thread is listed:\n%s", got)
	}
	if len(h.st.Applied) != 0 || len(h.st.Closed) != 0 {
		t.Errorf("applied = %v, closed = %v: the handoff stamps nothing", h.st.Applied, h.st.Closed)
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
	if !strings.Contains(logs.String(), "draft -> ready, 0 of 2 noergler threads open") {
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

// A DB fault is not "no findings": the banner from an earlier switch stays,
// and no thread is read.
func TestReadyForReviewLeavesTheSummaryWhenFindingsAreUnreadable(t *testing.T) {
	h := handoffHarness(t, 501)
	old := render.HandoffBanner(lang.EN, []render.HandoffThread{{File: "src/a.go", Line: 10, URL: "u"}})
	h.bb.comments[handoffSummaryID].Text = old + "\n\n## Summary\n\nbody"
	h.st.existingErr = errors.New("pool exhausted")

	h.r.HandleReadyForReview(t.Context(), readyPayload())

	if len(h.bb.Updates) != 0 {
		t.Errorf("rewrote the summary on a DB fault: %+v", h.bb.Updates)
	}
	for _, id := range h.bb.FetchedC {
		if id == 501 {
			t.Error("read a thread although the findings were unreadable")
		}
	}
}

// The summary is read first: gone, no thread is fetched for nothing.
func TestReadyForReviewReadsNoThreadWhenTheSummaryIsGone(t *testing.T) {
	h := handoffHarness(t, 501, 502)
	delete(h.bb.comments, handoffSummaryID)

	h.r.HandleReadyForReview(t.Context(), readyPayload())

	if len(h.bb.FetchedC) != 1 || h.bb.FetchedC[0] != handoffSummaryID {
		t.Errorf("fetched %v, want only the summary", h.bb.FetchedC)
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

func TestReadyForReviewSpeaksTheAuthorsLanguage(t *testing.T) {
	h := handoffHarness(t, 501)
	h.st.languages = map[string]lang.Lang{"alice": lang.DE}

	h.r.HandleReadyForReview(t.Context(), readyPayload())

	if !strings.Contains(summaryText(h), "🔎 **Bereit für Reviewer** - noch 1 offener noergler-Thread: ") {
		t.Errorf("not in the author's German:\n%s", summaryText(h))
	}
}

func TestReadyForReviewLeavesAlonePRsWithNothingToAnnotate(t *testing.T) {
	cases := map[string]func(h *harness, p *webhook.Payload){
		"merged":     func(_ *harness, p *webhook.Payload) { p.PullRequest.State = "MERGED" },
		"never seen": func(h *harness, _ *webhook.Payload) { h.st.skipState = nil },
		"no summary": func(h *harness, _ *webhook.Payload) { h.st.skipState.Summary = nil },
		"ignored": func(h *harness, _ *webhook.Payload) {
			at := time.Now()
			h.st.skipState.IgnoredAt = &at
		},
		"store broken": func(h *harness, _ *webhook.Payload) { h.st.skipStateErr = errors.New("db down") },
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

// A cost banner on top stays on top: its stripper only looks there.
func TestReadyForReviewPutsTheBannerBelowACostBanner(t *testing.T) {
	h := handoffHarness(t, 501)
	cost := render.CostLimitBanner(lang.EN, 6, 5, false)
	h.bb.comments[handoffSummaryID].Text = cost + "\n\n## Summary\n\nbody"

	h.r.HandleReadyForReview(t.Context(), readyPayload())

	got := summaryText(h)
	// As posted: the comment goes out without em dashes.
	if !strings.HasPrefix(got, render.NoEmDash(cost)+"\n\n"+render.HandoffBannerSentinel) {
		t.Errorf("want cost banner, then handoff banner:\n%s", got)
	}
	if render.StripCostBanner(got) == got {
		t.Error("the cost banner is no longer strippable")
	}
}

// A thread a review stamped closed and someone reopened is open again: the
// rare handoff reads stamped threads too, so the banner names it.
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
