package review

import (
	"bytes"
	"context"
	"log/slog"
	"slices"
	"strings"
	"testing"

	"github.com/trick77/noergler/internal/httpstats"
	"github.com/trick77/noergler/internal/inference"
	"github.com/trick77/noergler/internal/prompts"
	"github.com/trick77/noergler/internal/store"
	"github.com/trick77/ship/kit/logging"
)

const (
	readMoreHeading = "## Reading more code"
	helperPath      = "lib/helper.go"
)

// readToolsOn gives a harness the read tools, the real mention template and
// a file the PR does not change; the returned buffer is its log.
func readToolsOn(h *harness, rounds ...[]fakeToolCall) *bytes.Buffer {
	logs := &bytes.Buffer{}
	h.r.log = slog.New(slog.NewTextHandler(logs, nil))
	h.r.cfg.ContextTools = true
	h.r.mentionTmpl = prompts.Mention
	h.bb.files["src1:"+helperPath] = "package lib\nfunc Helper() int { return 7 }\n"
	h.llm.tools = true
	h.llm.toolRounds = rounds
	h.llm.mention = inference.MentionResult{Outcome: inference.OutcomeOK, Answer: "Helper returns 7."}
	return logs
}

// askStaged runs one question of alice's on a scheduler that keeps pool and
// worker apart, to the end of its last stage.
func askStaged(t *testing.T, h *harness) *queueScheduler {
	t.Helper()
	sched := &queueScheduler{}
	if !h.r.HandleMention(context.Background(), mentionPayload("@noergler what does Helper return?", "alice"), "platform", sched) {
		t.Fatal("a staged Q&A must report the handoff")
	}
	sched.drain()
	return sched
}

func toolNames(req inference.MentionRequest) []string {
	names := make([]string, len(req.Tools))
	for i, tool := range req.Tools {
		names[i] = tool.Name
	}
	return names
}

func helperReads(h *harness) int {
	n := 0
	for _, read := range h.bb.FileReads {
		if read == "src1:"+helperPath {
			n++
		}
	}
	return n
}

// A question about code outside the diff is answered from the file at the
// PR's head, read on the worker, every round billed as a question call.
func TestMentionReadsAFileOutsideTheDiff(t *testing.T) {
	h := newHarness(t, nil)
	logs := readToolsOn(h, []fakeToolCall{{Name: readFileTool, Args: `{"path":"lib/helper.go"}`}})
	h.llm.roundCost = inference.CallCost{NanoUSD: ptri(2_000_000)}

	sched := askStaged(t, h)

	if len(h.llm.ToolResults) != 1 || !strings.Contains(h.llm.ToolResults[0], "2\tfunc Helper() int { return 7 }") {
		t.Fatalf("tool results = %q, want the file's lines", h.llm.ToolResults)
	}
	if want := []bool{true, false}; !slices.Equal(sched.handedOff, want) {
		t.Errorf("handed off = %v, want %v", sched.handedOff, want)
	}
	if len(h.bb.Replies) != 1 || h.bb.Replies[0].Text != "Helper returns 7." {
		t.Errorf("replies = %+v", h.bb.Replies)
	}
	if len(h.st.CommentCalls) != 2 {
		t.Fatalf("comment calls = %+v, want one per round", h.st.CommentCalls)
	}
	for _, c := range h.st.CommentCalls {
		if c.Kind != store.CallQuestion || c.CommentID != 77 {
			t.Errorf("call = %+v, want a question under comment 77", c)
		}
	}
	req := h.llm.Mentions[0]
	if !strings.Contains(req.Prompt, readMoreHeading) || req.ToolHeadroom != inference.ContextToolHeadroomTokens {
		t.Errorf("headroom = %d, prompt:\n%s", req.ToolHeadroom, req.Prompt)
	}
	if names := toolNames(req); !slices.Contains(names, "team_config") || !slices.Contains(names, listDirTool) ||
		!slices.Contains(names, searchCodeTool) {
		t.Errorf("tools = %v, want the read tools beside the others", names)
	}
	if want := "Q&A read tools: 1 calls (read_file lib/helper.go ok)"; strings.Count(logs.String(), want) != 1 {
		t.Errorf("want one %q in the log:\n%s", want, logs)
	}
}

// A file the prompt shows whole is not read again.
func TestMentionDoesNotReadAShownFile(t *testing.T) {
	h := newHarness(t, nil)
	readToolsOn(h, []fakeToolCall{{Name: readFileTool, Args: `{"path":"a.go"}`}})
	askStaged(t, h)
	if len(h.llm.ToolResults) != 1 || !strings.Contains(h.llm.ToolResults[0], "shown in full") {
		t.Errorf("tool results = %q", h.llm.ToolResults)
	}
}

// The read tools help without a diff too.
func TestMentionReadToolsWithoutADiff(t *testing.T) {
	for _, c := range noDiffCases() {
		t.Run(c.name, func(t *testing.T) {
			h := newHarness(t, nil)
			c.setup(h)
			readToolsOn(h, []fakeToolCall{{Name: readFileTool, Args: `{"path":"lib/helper.go"}`}})
			askStaged(t, h)
			if helperReads(h) != 1 || len(h.bb.Replies) != 1 || h.bb.Replies[0].Text != "Helper returns 7." {
				t.Errorf("reads = %v, replies = %+v", h.bb.FileReads, h.bb.Replies)
			}
		})
	}
}

// A round that asks for store tools only never comes back to the worker and
// reads nothing from Bitbucket the same question without a tool would not.
func TestMentionStoreToolStaysOnThePool(t *testing.T) {
	plain := newHarness(t, nil)
	readToolsOn(plain)
	plain.llm.toolRounds = [][]fakeToolCall{} // a loop that answers at once
	askStaged(t, plain)

	h := newHarness(t, nil)
	logs := readToolsOn(h, []fakeToolCall{{Name: "team_config", Args: "{}"}})
	sched := askStaged(t, h)

	if len(h.llm.ToolResults) != 1 || !strings.Contains(h.llm.ToolResults[0], `"context_tools":true`) {
		t.Errorf("tool results = %q", h.llm.ToolResults)
	}
	if want := []bool{false}; !slices.Equal(sched.handedOff, want) {
		t.Errorf("handed off = %v, want one stage", sched.handedOff)
	}
	if len(h.bb.FileReads) != len(plain.bb.FileReads) || len(h.bb.DirReads) != 0 || len(h.bb.Searches) != 0 {
		t.Errorf("file reads = %v, without a tool %v", h.bb.FileReads, plain.bb.FileReads)
	}
	if len(h.bb.Replies) != 1 || len(h.st.CommentCalls) != 2 {
		t.Errorf("replies = %+v, calls = %+v", h.bb.Replies, h.st.CommentCalls)
	}
	if strings.Contains(logs.String(), "Q&A read tools:") {
		t.Errorf("no read tool ran:\n%s", logs)
	}
}

func TestMentionWithoutReadTools(t *testing.T) {
	cases := []struct {
		name  string
		setup func(h *harness)
		log   string // the reason
	}{
		{"switch off", func(h *harness) { h.r.cfg.ContextTools = false }, "disabled (context_tools)"},
		{"no tool support", func(h *harness) { h.llm.tools = false }, "the model's profile has no tool support"},
		{"no room", func(h *harness) {
			h.llm.window = inference.OutputTokenReserve + inference.ContextToolHeadroomTokens
		}, "no room: "},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			h := newHarness(t, nil)
			// A scripted loop: only Mention is asked, or it would play.
			logs := readToolsOn(h, []fakeToolCall{{Name: readFileTool, Args: `{"path":"lib/helper.go"}`}})
			c.setup(h)

			askStaged(t, h)

			if h.llm.Steps != 0 || len(h.llm.Mentions) != 1 {
				t.Fatalf("steps = %d, mentions = %d: want one plain Mention", h.llm.Steps, len(h.llm.Mentions))
			}
			req := h.llm.Mentions[0]
			if names := toolNames(req); slices.Contains(names, readFileTool) || !slices.Contains(names, "team_config") {
				t.Errorf("tools = %v, want the older ones only", names)
			}
			if strings.Contains(req.Prompt, readMoreHeading) || req.ToolHeadroom != 0 {
				t.Errorf("headroom = %d, prompt:\n%s", req.ToolHeadroom, req.Prompt)
			}
			if want := h.tok.Count(inference.MentionQASystemMessage) + h.tok.Count(req.Prompt); req.PromptTokens != want {
				t.Errorf("prompt tokens = %d, want %d, those of the prompt sent", req.PromptTokens, want)
			}
			if len(h.bb.Replies) != 1 {
				t.Errorf("replies = %+v", h.bb.Replies)
			}
			n := strings.Count(logs.String(), "Q&A read tools not offered: "+c.log)
			if n != 1 {
				t.Errorf("%d reason lines, want 1:\n%s", n, logs)
			}
		})
	}
}

// The switch-off line carries the team the queue bound to the context.
func TestMentionReadToolsOffLineNamesTheTeam(t *testing.T) {
	h := newHarness(t, nil)
	var logs bytes.Buffer
	before := slog.Default()
	t.Cleanup(func() { slog.SetDefault(before) })
	log, err := logging.Setup(logging.Options{Level: "info", Format: logging.Text, Writer: &logs})
	if err != nil {
		t.Fatal(err)
	}
	h.r.log = log
	h.r.cfg.ContextTools = false

	sched := &queueScheduler{}
	h.r.HandleMention(logging.With(context.Background(), "team", "platform"),
		mentionPayload("@noergler what does Helper return?", "alice"), "platform", sched)
	sched.drain()

	lines := []string{}
	for line := range strings.Lines(logs.String()) {
		if strings.Contains(line, "Q&A read tools not offered: disabled (context_tools)") {
			lines = append(lines, line)
		}
	}
	if len(lines) != 1 || !strings.Contains(lines[0], "team=platform") {
		t.Errorf("lines = %q, want one with team=platform", lines)
	}
}

// The search limit holds over the whole mention, not per round.
func TestMentionThirdSearchRefused(t *testing.T) {
	h := newHarness(t, nil)
	readToolsOn(h,
		[]fakeToolCall{{Name: searchCodeTool, Args: `{"query":"Helper"}`}},
		[]fakeToolCall{{Name: searchCodeTool, Args: `{"query":"helper"}`}},
		[]fakeToolCall{{Name: searchCodeTool, Args: `{"query":"lib"}`}})
	askStaged(t, h)
	if len(h.bb.Searches) != 2 {
		t.Errorf("searches = %v, want 2", h.bb.Searches)
	}
	if n := len(h.llm.ToolResults); n != 3 || !strings.Contains(h.llm.ToolResults[2], "limit of 2 searches") {
		t.Errorf("tool results = %q", h.llm.ToolResults)
	}
	if len(h.bb.Replies) != 1 {
		t.Errorf("replies = %+v", h.bb.Replies)
	}
}

// The PR reaches its cap with the first round: the read it asked for is
// refused, the scripted second one never asked, the answer still posted.
func TestMentionStopsReadingAtTheCostCap(t *testing.T) {
	h := newHarness(t, nil)
	round := []fakeToolCall{{Name: readFileTool, Args: `{"path":"lib/helper.go"}`}}
	readToolsOn(h, round, round)
	h.st.prCost = ptri(4_500_000_000)
	h.llm.roundCost = inference.CallCost{NanoUSD: ptri(600_000_000)}

	askStaged(t, h)

	if !slices.Equal(h.llm.Refusals, []string{capRefusal}) || helperReads(h) != 0 {
		t.Errorf("refusals = %v, reads = %v", h.llm.Refusals, h.bb.FileReads)
	}
	if len(h.st.CommentCalls) != 2 {
		t.Errorf("calls = %d, want the round and the final one", len(h.st.CommentCalls))
	}
	if len(h.bb.Replies) != 1 || h.bb.Replies[0].Text != "Helper returns 7." {
		t.Errorf("replies = %+v", h.bb.Replies)
	}
}

// The same at a round that calls only a store tool, which never leaves the
// pool: refused, the second scripted round never asked, one final call.
func TestMentionStopsStoreToolsAtTheCostCap(t *testing.T) {
	h := newHarness(t, nil)
	round := []fakeToolCall{{Name: "pr_status", Args: "{}"}}
	logs := readToolsOn(h, round, round)
	h.st.prCost = ptri(4_500_000_000)
	h.llm.roundCost = inference.CallCost{NanoUSD: ptri(600_000_000)}

	sched := askStaged(t, h)

	if !slices.Equal(h.llm.Refusals, []string{capRefusal}) || len(h.llm.ToolResults) != 0 {
		t.Errorf("refusals = %v, tool results = %q, want the call refused", h.llm.Refusals, h.llm.ToolResults)
	}
	if h.llm.Steps != 2 || len(h.st.CommentCalls) != 2 {
		t.Errorf("gateway calls = %d, recorded = %d, want the round and the final one", h.llm.Steps, len(h.st.CommentCalls))
	}
	if want := []bool{false}; !slices.Equal(sched.handedOff, want) {
		t.Errorf("handed off = %v, want one stage", sched.handedOff)
	}
	if len(h.bb.Replies) != 1 || h.bb.Replies[0].Text != "Helper returns 7." {
		t.Errorf("replies = %+v", h.bb.Replies)
	}
	if n := strings.Count(logs.String(), "cost cap reached, no further tool round"); n != 1 {
		t.Errorf("%d cap lines, want 1:\n%s", n, logs)
	}
}

// Given up during a round that calls only a store tool: no further round is
// paid for, the paid one is recorded, nothing is posted.
func TestMentionAbandonedAfterAStoreToolRound(t *testing.T) {
	h := newHarness(t, nil)
	readToolsOn(h, []fakeToolCall{{Name: "pr_status", Args: "{}"}})
	h.r.owns = func(string, string) bool { return h.llm.Steps == 0 }

	sched := askStaged(t, h)

	if h.llm.Steps != 1 || len(h.llm.ToolResults) != 0 || len(h.st.CommentCalls) != 1 || len(h.bb.Replies) != 0 {
		t.Errorf("gateway calls = %d, tool results = %q, recorded = %d, replies = %+v",
			h.llm.Steps, h.llm.ToolResults, len(h.st.CommentCalls), h.bb.Replies)
	}
	if want := []bool{false}; !slices.Equal(sched.handedOff, want) {
		t.Errorf("handed off = %v, want %v", sched.handedOff, want)
	}
}

// "Apply it" after a stepped loop makes the fix call and commits, as after
// Mention.
func TestMentionAppliesAfterReading(t *testing.T) {
	h, p := answerHarness(t)
	h.r.cfg.ContextTools = true
	h.llm.tools = true
	h.llm.toolRounds = [][]fakeToolCall{{{Name: listDirTool, Args: `{"path":""}`}}}
	sched := &queueScheduler{}

	h.r.HandleMention(context.Background(), p, "platform", sched)
	sched.drain()

	if h.llm.Steps != 2 || len(h.bb.DirReads) != 1 {
		t.Errorf("steps = %d, dir reads = %v", h.llm.Steps, h.bb.DirReads)
	}
	if len(h.bb.Edits) != 1 || h.bb.Edits[0].Content != "package a\nfunc new() { validate() }\n" {
		t.Fatalf("edits = %+v", h.bb.Edits)
	}
	if len(h.bb.Replies) != 1 || !strings.Contains(h.bb.Replies[0].Text, "Applied in") {
		t.Errorf("replies = %+v", h.bb.Replies)
	}
	kinds := []string{}
	for _, c := range h.st.CommentCalls {
		kinds = append(kinds, c.Kind)
	}
	if want := []string{store.CallQuestion, store.CallQuestion, store.CallFix}; !slices.Equal(kinds, want) {
		t.Errorf("recorded calls = %v, want %v", kinds, want)
	}
}

// countedScheduler counts one Bitbucket request in the mention's scope when
// it stages: the fakes send none, and an empty scope logs no totals.
type countedScheduler struct{ *queueScheduler }

func (s countedScheduler) StageThen(ctx context.Context, key store.PRKey, team string, infer func(context.Context),
	post func(context.Context, Scheduler) bool) {
	httpstats.FromContext(ctx).Record("bitbucket", "GET")
	s.queueScheduler.StageThen(ctx, key, team, infer, post)
}

// The team gives the repo up between two rounds: the paid round is recorded,
// nothing is read or posted.
func TestMentionAbandonedBetweenRounds(t *testing.T) {
	h := newHarness(t, nil)
	logs := readToolsOn(h, []fakeToolCall{{Name: readFileTool, Args: `{"path":"lib/helper.go"}`}})
	h.r.owns = func(string, string) bool { return false }

	sched := &queueScheduler{}
	h.r.HandleMention(context.Background(), mentionPayload("@noergler what does Helper return?", "alice"), "platform",
		countedScheduler{sched})
	sched.drain()

	if len(h.st.CommentCalls) != 1 || h.st.CommentCalls[0].Kind != store.CallQuestion {
		t.Errorf("calls = %+v, want the paid round", h.st.CommentCalls)
	}
	if helperReads(h) != 0 || len(h.bb.Replies) != 0 {
		t.Errorf("reads = %v, replies = %+v", h.bb.FileReads, h.bb.Replies)
	}
	if want := []bool{false}; !slices.Equal(sched.handedOff, want) {
		t.Errorf("handed off = %v, want %v", sched.handedOff, want)
	}
	if n := strings.Count(logs.String(), "Review HTTP totals - bitbucket=1 "); n != 1 {
		t.Errorf("%d HTTP totals lines, want 1:\n%s", n, logs)
	}
}

// The targets are the model's text: a secret in one stays out of the
// mention's line.
func TestMentionReadToolsLogWithholdsSecrets(t *testing.T) {
	h, ct, logs := contextHarness(t)
	secret := "password=Xk29fLq8Zr41mNv7Tb63"
	if !inference.HasSecret(secret) {
		t.Fatal("not a secret to the rule: the test proves nothing")
	}
	callContext(t, ct, searchCodeTool, map[string]any{"query": secret})
	callContext(t, ct, searchCodeTool, map[string]any{"query": "Helper"})
	logs.Reset()

	h.r.logReadTools(context.Background(), &mentionJob{ask: &mentionAsk{prTag: "PROJ/my-repo#42"}, readTools: ct})

	if want := "Q&A read tools: 2 calls (search_code (withheld) ok; search_code Helper ok)"; !strings.Contains(logs.String(), want) {
		t.Errorf("want %q in the log:\n%s", want, logs)
	}
}
