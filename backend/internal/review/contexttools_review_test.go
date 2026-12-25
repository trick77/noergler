package review

import (
	"bytes"
	"context"
	"log/slog"
	"slices"
	"strings"
	"testing"

	"github.com/trick77/noergler/internal/bitbucket"
	"github.com/trick77/noergler/internal/inference"
	"github.com/trick77/noergler/internal/store"
	"github.com/trick77/noergler/internal/webhook"
)

// toolsBlock heads what the prompt says about the tools.
const toolsBlock = "## Reading more code"

const notOffered = "context tools not offered: "

// toolReview is a harness whose reviews offer the tools; the model asks for
// rounds, then gives the canned review. b.go is an unchanged file at the
// PR's head.
func toolReview(t *testing.T, rounds ...[]fakeToolCall) (*harness, *bytes.Buffer) {
	t.Helper()
	h := newHarness(t, nil)
	h.r.cfg.ContextTools = true
	h.r.template += " {context_tools}"
	h.llm.tools = true
	h.llm.toolRounds = append([][]fakeToolCall{}, rounds...)
	h.bb.files["src1:b.go"] = "package a\n\nfunc helper() error { return nil }\n"
	logs := &bytes.Buffer{}
	h.r.log = slog.New(slog.NewTextHandler(logs, nil))
	return h, logs
}

func readCall(path string) []fakeToolCall {
	return []fakeToolCall{{Name: readFileTool, Args: `{"path":"` + path + `"}`}}
}

func stageNames(d store.Pipeline) []string {
	var out []string
	for _, s := range d.Stages {
		out = append(out, s.Name)
	}
	return out
}

func reviewOpened(h *harness) {
	h.r.reviewInline(context.Background(), prPayload(webhook.EventOpened), false)
}

// A line read_file returned proves a finding on a changed line.
func TestReviewFindingMayQuoteAFileTheModelRead(t *testing.T) {
	h, _ := toolReview(t, readCall("b.go"))
	f := finding("a.go", 2, "issue", "helper never fails")
	f.Evidence = append(f.Evidence, "func helper() error { return nil }")
	// The file the model read is no place to post on.
	unchanged := finding("b.go", 3, "issue", "on the unchanged file")
	unchanged.Evidence = []string{"func helper() error { return nil }"}
	h.llm.review = okResultWith(f, unchanged)

	reviewOpened(h)

	if len(h.bb.Inline) != 1 || h.bb.Inline[0].File != "a.go" || h.bb.Inline[0].Line != 2 {
		t.Fatalf("posted %+v, want the finding on a.go:2 alone", h.bb.Inline)
	}
	if got := h.llm.ToolResults; len(got) != 1 || !strings.Contains(got[0], "func helper()") {
		t.Errorf("tool results = %q", got)
	}
	d := decodeDetail(t, h)
	if len(d.Decisions) != 1 || d.Decisions[0].Reason != string(inference.DropUnknownFile) {
		t.Errorf("decisions = %+v, want the one on b.go dropped as unknown_file", d.Decisions)
	}
	if !strings.Contains(h.llm.Reviews[0].Prompt, toolsBlock) {
		t.Error("the prompt does not say how to use the tools")
	}
	if h.llm.Reviews[0].ToolHeadroom != inference.ContextToolHeadroomTokens {
		t.Errorf("headroom = %d", h.llm.Reviews[0].ToolHeadroom)
	}
}

// A search hit is the default branch's line: never evidence.
func TestReviewFindingMayNotQuoteASearchHit(t *testing.T) {
	h, _ := toolReview(t, []fakeToolCall{{Name: searchCodeTool, Args: `{"query":"helper"}`}})
	h.bb.searchHits = []bitbucket.CodeHit{{Project: "PROJ", Repo: "my-repo", File: "b.go",
		Lines: []bitbucket.CodeLine{{Line: 3, Text: "func helper() error { return nil }"}}}}
	f := finding("a.go", 2, "issue", "helper never fails")
	f.Evidence = append(f.Evidence, "func helper() error { return nil }")
	h.llm.review = okResultWith(f)

	reviewOpened(h)

	if len(h.llm.ToolResults) != 1 || !strings.Contains(h.llm.ToolResults[0], "func helper()") {
		t.Fatalf("the model never saw the hit: %q", h.llm.ToolResults)
	}
	if len(h.bb.Inline) != 0 {
		t.Errorf("posted %+v", h.bb.Inline)
	}
	d := decodeDetail(t, h)
	if len(d.Decisions) != 1 || d.Decisions[0].Reason != string(inference.DropEvidenceNotFound) {
		t.Errorf("decisions = %+v, want evidence_not_found", d.Decisions)
	}
}

// Every round is a call row, the run costs their sum, and the run page gets
// the calls and a lap per round.
func TestReviewRecordsItsToolRounds(t *testing.T) {
	h, logs := toolReview(t, readCall("b.go"),
		[]fakeToolCall{{Name: readFileTool, Args: `{"path":"a.go"}`}, {Name: readFileTool, Args: `{"path":"password=hunter2x"}`}})
	h.llm.roundCost = inference.CallCost{NanoUSD: ptri(100_000_000), PromptTokens: 1000, CompletionTokens: 10}
	h.llm.review = okResultWith()
	h.llm.review.ToolCalls = []string{readFileTool, readFileTool, readFileTool}

	reviewOpened(h)

	if len(h.st.Runs) != 1 || h.st.Runs[0].CostNanoUSD == nil || *h.st.Runs[0].CostNanoUSD != 300_000_000 ||
		h.st.Runs[0].PromptTokens != 3000 {
		t.Fatalf("runs = %+v, want one costing the three rounds", h.st.Runs)
	}
	if len(h.st.Attempts) != 1 || len(h.st.Attempts[0].Calls) != 3 {
		t.Fatalf("attempts = %+v, want one with three calls", h.st.Attempts)
	}
	d := decodeDetail(t, h)
	if len(d.ToolCalls) != 3 {
		t.Fatalf("tool calls = %+v", d.ToolCalls)
	}
	if c := d.ToolCalls[0]; c.Tool != readFileTool || c.Target != "b.go" || c.Outcome != toolOK || c.Tokens == 0 {
		t.Errorf("first call = %+v", c)
	}
	// In full in the prompt already.
	if c := d.ToolCalls[1]; c.Target != "a.go" || c.Outcome != toolShown {
		t.Errorf("second call = %+v", c)
	}
	if c := d.ToolCalls[2]; c.Target != "(withheld)" || c.Outcome != toolNotFound {
		t.Errorf("third call = %+v", c)
	}
	if d.ToolsOff != "" {
		t.Errorf("tools off = %q on a review that had them", d.ToolsOff)
	}
	want := []string{stageDiff, stageFiles, stageContext, stagePrompt,
		stageQueued, stageGateway, stageTools, stageQueued, stageGateway, stageTools, stageQueued, stageGateway,
		stageToPost, stageValidate, stageComments, stageRecordSum}
	if got := stageNames(d); !slices.Equal(got, want) {
		t.Errorf("stages = %v\nwant     %v", got, want)
	}
	for _, line := range []string{
		"review took 3 calls, total $0.300",
		"review tools: 3 rounds, calls read_file, read_file, read_file, 0 capped",
	} {
		if !strings.Contains(logs.String(), line) {
			t.Errorf("log lacks %q:\n%s", line, logs)
		}
	}
	if strings.Contains(logs.String(), notOffered) {
		t.Errorf("logged as not offered:\n%s", logs)
	}
}

func TestStageSplitCountsToolsAsWork(t *testing.T) {
	work, wait, gateway := StageSplit([]store.StageTime{{Name: stageQueued, MS: 1}, {Name: stageGateway, MS: 10},
		{Name: stageTools, MS: 100}, {Name: stageQueued, MS: 2}, {Name: stageGateway, MS: 20}})
	if work != 100 || wait != 3 || gateway != 30 {
		t.Errorf("work, wait, gateway = %d, %d, %d", work, wait, gateway)
	}
}

// Without the tools a review is the single call it was, and one line says why.
func TestReviewWithoutToolsIsOneCall(t *testing.T) {
	cases := []struct {
		name, reason string
		tweak        func(*harness)
	}{
		{"config", "disabled (context_tools)", func(h *harness) { h.r.cfg.ContextTools = false }},
		{"profile", "the model's profile has no tool support", func(h *harness) { h.llm.tools = false }},
		{"no room", "no room for the tool history (", func(h *harness) {
			h.llm.window = inference.OutputTokenReserve + inference.ContextToolHeadroomTokens + 10
		}},
		{"refused by the client", "no room: says the client", func(h *harness) {
			h.llm.toolRounds, h.llm.toolsOff = nil, "no room: says the client"
		}},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			h, logs := toolReview(t, readCall("b.go"))
			h.llm.review = okResultWith(finding("a.go", 2, "issue", "bad"))
			c.tweak(h)

			reviewOpened(h)

			if len(h.llm.Reviews) != 1 || h.llm.Steps != 0 {
				t.Fatalf("%d requests, %d loop steps, want one plain call", len(h.llm.Reviews), h.llm.Steps)
			}
			req := h.llm.Reviews[0]
			if len(req.Tools) != 0 || req.ToolHeadroom != 0 {
				t.Errorf("the request carries %d tools, headroom %d", len(req.Tools), req.ToolHeadroom)
			}
			// The client's own refusal comes after the prompt was built.
			if h.llm.toolsOff == "" && strings.Contains(req.Prompt, toolsBlock) {
				t.Error("the prompt speaks of tools the request does not have")
			}
			if n := strings.Count(logs.String(), notOffered); n != 1 || !strings.Contains(logs.String(), notOffered+c.reason) {
				t.Errorf("%d lines, want one with %q:\n%s", n, c.reason, logs)
			}
			d := decodeDetail(t, h)
			if !strings.HasPrefix(d.ToolsOff, c.reason) || d.ToolCalls != nil {
				t.Errorf("detail: off %q, calls %+v", d.ToolsOff, d.ToolCalls)
			}
			if len(h.bb.Inline) != 1 || len(h.st.Runs) != 1 {
				t.Errorf("%d comments, %d runs", len(h.bb.Inline), len(h.st.Runs))
			}
		})
	}
}

// The PR fitted, the reads on top did not: an error, never "PR too large".
func TestReviewToolOverflowIsAnError(t *testing.T) {
	h, logs := toolReview(t, readCall("b.go"))
	h.llm.roundCost = inference.CallCost{NanoUSD: ptri(100_000_000)}
	h.llm.review = inference.ReviewResult{Outcome: inference.OutcomeTooLarge, ToolOverflow: true,
		Review: inference.ParsedReview{Summary: inference.NewReviewSummary()}}

	reviewOpened(h)

	if len(h.bb.Posted) != 0 || len(h.bb.Inline) != 0 || len(h.st.Runs) != 0 {
		t.Errorf("posted %+v, inline %+v, runs %+v, want none", h.bb.Posted, h.bb.Inline, h.st.Runs)
	}
	if len(h.st.Attempts) != 1 {
		t.Fatalf("attempts = %+v", h.st.Attempts)
	}
	a := h.st.Attempts[0]
	if a.Outcome != inference.OutcomeError.String() || a.CostNanoUSD == nil || *a.CostNanoUSD != 200_000_000 || len(a.Calls) != 2 {
		t.Errorf("attempt = %+v, want an error with both rounds' cost", a)
	}
	if !strings.Contains(logs.String(), "the tool history overflowed") {
		t.Errorf("no overflow line:\n%s", logs)
	}
	if d := decodeDetail(t, h); len(d.ToolCalls) != 1 {
		t.Errorf("tool calls = %+v, want the one made", d.ToolCalls)
	}
}

// The team gives the repo up during the first round: no read, no post, and
// what was paid stands on the attempt.
func TestReviewAbandonedBetweenRounds(t *testing.T) {
	h, logs := toolReview(t, readCall("b.go"))
	h.llm.roundCost = inference.CallCost{NanoUSD: ptri(100_000_000)}
	h.r.owns = func(string, string) bool { return h.llm.Steps == 0 }

	reviewOpened(h)

	if h.llm.Steps != 1 || len(h.llm.ToolResults) != 0 {
		t.Errorf("%d steps, tool results %v, want the loop to end after the first round", h.llm.Steps, h.llm.ToolResults)
	}
	if len(h.bb.Posted) != 0 || len(h.bb.Inline) != 0 || len(h.st.Runs) != 0 || len(h.st.Upserts) != 0 {
		t.Errorf("posted %+v, runs %+v, upserts %+v, want none", h.bb.Posted, h.st.Runs, h.st.Upserts)
	}
	if len(h.st.Attempts) != 1 {
		t.Fatalf("attempts = %+v", h.st.Attempts)
	}
	a := h.st.Attempts[0]
	if a.Outcome != "skipped" || a.Reason != string(SkipRepoNotClaimed) || a.CostNanoUSD == nil ||
		*a.CostNanoUSD != 100_000_000 || len(a.Calls) != 1 {
		t.Errorf("attempt = %+v, want a skip with the paid round", a)
	}
	if !strings.Contains(logs.String(), "repo no longer claimed") {
		t.Errorf("no line in the log:\n%s", logs)
	}
}

// A bug in a file the model read is kept for the run page, on the line it
// was read at; one in a changed file the prompt did not show is not, since
// nothing says which of its lines the PR added.
func TestReviewPreExistingInAFileTheModelRead(t *testing.T) {
	h, _ := toolReview(t, append(readCall("b.go"), readCall("gen.json")...))
	h.bb.files["src1:gen.json"] = "[1]\n"
	h.bb.prDiff += "diff --git a/gen.json b/gen.json\nnew file mode 100644\n--- /dev/null\n+++ b/gen.json\n@@ -0,0 +1,1 @@\n+[1]\n"
	h.llm.review = okResultWith()
	h.llm.review.Review.PreExisting = []inference.PreExistingBug{
		{File: "b.go", Line: 40, Headline: "h", Explanation: "e", Evidence: []string{"func helper() error { return nil }"}},
		{File: "gen.json", Line: 1, Headline: "h", Explanation: "e", Evidence: []string{"[1]"}},
	}

	reviewOpened(h)

	d := decodeDetail(t, h)
	if i := slices.IndexFunc(d.Files, func(f store.FileSent) bool { return f.Path == "gen.json" }); i < 0 || d.Files[i].Sent != "not_reviewable" {
		t.Fatalf("files = %+v, want gen.json left out", d.Files)
	}
	if len(h.llm.ToolResults) != 2 || !strings.Contains(h.llm.ToolResults[1], "[1]") {
		t.Fatalf("tool results = %q, want gen.json read", h.llm.ToolResults)
	}
	if len(d.PreExisting) != 1 || d.PreExisting[0].File != "b.go" || d.PreExisting[0].Line != 3 {
		t.Errorf("pre-existing = %+v, want b.go's alone, on line 3", d.PreExisting)
	}
	if len(h.bb.Inline) != 0 {
		t.Errorf("posted %+v", h.bb.Inline)
	}
}
