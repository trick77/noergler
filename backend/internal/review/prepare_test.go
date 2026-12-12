package review

import (
	"context"
	"errors"
	"strings"
	"testing"

	"github.com/trick77/noergler/internal/bitbucket"
	"github.com/trick77/noergler/internal/diff"
	"github.com/trick77/noergler/internal/webhook"
)

// The scope count ran on every review but nothing ever read its output, so
// the header and non-reviewable rules were executed and never checked.

// The counts reach the reader rather than being computed and discarded: the
// run row carries them on every review.
func TestDiffLineCountsReachTheRunRow(t *testing.T) {
	h := newHarness(t, nil)

	h.r.reviewInline(context.Background(), prPayload(webhook.EventOpened), false)

	if len(h.st.Runs) != 1 {
		t.Fatalf("expected one run row, got %d", len(h.st.Runs))
	}
	if got := h.st.Runs[0].LinesAdded; got != 1 {
		t.Errorf("run LinesAdded = %d, want 1", got)
	}
	if got := h.st.Runs[0].LinesRemoved; got != 1 {
		t.Errorf("run LinesRemoved = %d, want 1", got)
	}
}

// Lines reviewed are what the prompt carried: a size-gated file is in the
// PR's +/- but the model never saw it, so the run's reviewed lines leave it
// out.
func TestReviewedLinesLeaveOutWhatThePromptDidNotCarry(t *testing.T) {
	big := "diff --git a/messages.properties b/messages.properties\n--- a/messages.properties\n+++ b/messages.properties\n@@ -0,0 +1,51 @@\n" +
		strings.Repeat("+key=value\n", 51)
	h := newHarness(t, nil)
	h.bb.prDiff = sampleDiff + big

	h.r.reviewInline(context.Background(), prPayload(webhook.EventOpened), false)

	if len(h.st.Runs) != 1 {
		t.Fatalf("expected one run row, got %d", len(h.st.Runs))
	}
	run := h.st.Runs[0]
	if run.LinesAdded != 52 || run.LinesRemoved != 1 {
		t.Errorf("run lines = +%d/-%d, want +52/-1 (the oversized file is still changed)", run.LinesAdded, run.LinesRemoved)
	}
	if run.ReviewedAdded != 1 || run.ReviewedRemoved != 1 {
		t.Errorf("reviewed lines = +%d/-%d, want +1/-1 (sampleDiff only)", run.ReviewedAdded, run.ReviewedRemoved)
	}
}

// The count reads the diffs as sent: a deletion-only hunk compression
// dropped from a kept file is not reviewed, and a path in two chunks (a
// type change) counts each chunk once.
func TestSentLinesCountTheDiffsAsSent(t *testing.T) {
	const twoHunks = "diff --git a/a.go b/a.go\n--- a/a.go\n+++ b/a.go\n" +
		"@@ -1,3 +1,1 @@\n-x\n-y\n-z\n" +
		"@@ -10,1 +8,2 @@\n ctx\n+new\n"
	cleaned := diff.RemoveDeletionOnlyHunks(twoHunks)
	chunk := "diff --git a/b.go b/b.go\n--- a/b.go\n+++ b/b.go\n@@ -1 +1 @@\n-old\n+new\n"
	added, removed := sentLines([]diff.FileReviewData{
		{Path: "a.go", Diff: cleaned},
		{Path: "b.go", Diff: chunk},
		{Path: "b.go", Diff: strings.Replace(chunk, "+new", "+new\n+more", 1)},
	})
	if added != 4 || removed != 2 {
		t.Errorf("sentLines = +%d/-%d, want +4/-2", added, removed)
	}
}

// prepareFiles draws a distinction the reader can see: a body dropped because
// it was too large or too long is reported as skipped, a body that failed to
// fetch for any other reason is not. Neither branch had a test.

// oversizeHarness drops a.go's body for the given reason and runs one review.
func contentHarness(t *testing.T, tweak func(*harness)) *harness {
	t.Helper()
	h := newHarness(t, tweak)
	h.r.reviewInline(context.Background(), prPayload(webhook.EventOpened), false)
	return h
}

func TestPerFileContentTooLargeIsSkippedAndReported(t *testing.T) {
	h := contentHarness(t, func(h *harness) {
		h.bb.fileErr["src1:a.go"] = &bitbucket.ContentTooLarge{Limit: 1024}
	})

	if len(h.llm.Reviews) != 1 {
		t.Fatalf("review should proceed from the diff alone, got %d LLM calls", len(h.llm.Reviews))
	}
	if len(h.bb.Posted) != 1 {
		t.Fatalf("expected one summary, got %d", len(h.bb.Posted))
	}
	if !strings.Contains(h.bb.Posted[0].Text, "a.go") {
		t.Errorf("summary should name the file whose content was skipped, got:\n%s", h.bb.Posted[0].Text)
	}
	if strings.Contains(h.llm.Reviews[0].Prompt, "package a\nfunc new() {}") {
		t.Error("prompt carries the full body of an oversized file")
	}
}

// A generic fetch failure reviews from the diff alone and is deliberately NOT
// reported as skipped content: that line means "too large", not "unavailable".
func TestGenericFetchFailureIsNotReportedAsSkipped(t *testing.T) {
	h := contentHarness(t, func(h *harness) {
		h.bb.fileErr["src1:a.go"] = errors.New("bitbucket is sulking")
	})

	if len(h.llm.Reviews) != 1 {
		t.Fatalf("review should proceed from the diff alone, got %d LLM calls", len(h.llm.Reviews))
	}
	if strings.Contains(h.llm.Reviews[0].Prompt, "package a\nfunc new() {}") {
		t.Error("prompt carries a body that failed to fetch")
	}
	if len(h.bb.Posted) != 1 {
		t.Fatalf("expected one summary, got %d", len(h.bb.Posted))
	}
	if strings.Contains(h.bb.Posted[0].Text, "Reviewed without full file context") {
		t.Errorf("a failed fetch must not be reported as skipped content, got:\n%s", h.bb.Posted[0].Text)
	}
}
