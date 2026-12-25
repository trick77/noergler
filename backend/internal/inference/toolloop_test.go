package inference

import (
	"bytes"
	"context"
	"encoding/json"
	"log/slog"
	"slices"
	"strings"
	"testing"

	"github.com/trick77/toolkit/llmwire"
	"github.com/trick77/toolkit/llmwire/llmwiretest"

	"github.com/trick77/noergler/internal/diff"
	"github.com/trick77/noergler/internal/prompts"
)

// loopRequest is what a loop's gateway request is checked for.
type loopRequest struct {
	Messages []struct {
		Role       string `json:"role"`
		Content    any    `json:"content"`
		ToolCallID string `json:"tool_call_id"`
	} `json:"messages"`
	Tools          []any           `json:"tools"`
	ToolChoice     any             `json:"tool_choice"`
	ResponseFormat json.RawMessage `json:"response_format"`
}

func decodeLoopRequest(t *testing.T, body []byte) loopRequest {
	t.Helper()
	var req loopRequest
	if err := json.Unmarshal(body, &req); err != nil {
		t.Fatal(err)
	}
	return req
}

// toolResults are the request's tool messages as "id=content".
func (r loopRequest) toolResults() []string {
	var out []string
	for _, m := range r.Messages {
		if m.Role == "tool" {
			s, _ := m.Content.(string)
			out = append(out, m.ToolCallID+"="+s)
		}
	}
	return out
}

func fixedTool(name, result string, runs *int, worker bool) MentionTool {
	return MentionTool{Name: name, Description: "d", Worker: worker, Run: func(context.Context, string) string {
		*runs++
		return result
	}}
}

// A Worker call stops the loop until the caller ran it; the turn's results go
// back in the calls' order, whichever ran first, and a repeated call runs once.
func TestToolLoopStopsAtAWorkerTool(t *testing.T) {
	f := &fakeGateway{chatBodies: []string{toolCallBody("read_file", "team_config", "read_file"), chatBody(`{"answer": "done"}`)}}
	c := toolClient(t, f)
	ctx := context.Background()
	reads, configs := 0, 0
	l, off := c.StartMention(MentionRequest{Prompt: "x", Tools: []MentionTool{
		fixedTool("read_file", "code", &reads, true), fixedTool("team_config", "cfg", &configs, false)}})
	if l == nil {
		t.Fatalf("no loop: %q", off)
	}

	if l.Step(ctx) {
		t.Fatal("Step is done with a worker call open")
	}
	if got := l.Pending(); !slices.Equal(got, []PendingCall{{Name: "read_file", Arguments: "{}"}}) {
		t.Errorf("pending = %+v, want the one repeated call", got)
	}
	if reads != 0 || configs != 1 {
		t.Errorf("reads = %d, configs = %d, want 0, 1 before RunPending", reads, configs)
	}
	// Stepping on without the results sends nothing.
	if l.Step(ctx) || f.gotChat != 1 {
		t.Errorf("Step with a call pending: %d gateway calls, want still 1", f.gotChat)
	}

	l.RunPending(ctx)
	if reads != 1 || len(l.Pending()) != 0 {
		t.Errorf("reads = %d, pending = %+v after RunPending", reads, l.Pending())
	}
	if !l.Step(ctx) {
		t.Fatal("Step is not done after the answer")
	}
	got := decodeLoopRequest(t, f.chatRequests[1]).toolResults()
	if want := []string{"call_0=code", "call_1=cfg", "call_2=code"}; !slices.Equal(got, want) {
		t.Errorf("tool results = %v, want %v", got, want)
	}
	res := l.MentionResult()
	if res.Outcome != OutcomeOK || res.Answer != "done" || len(res.Rounds) != 2 || !res.Cost.Answered ||
		!slices.Equal(res.ToolCalls, []string{"read_file", "team_config", "read_file"}) {
		t.Errorf("result = %+v", res)
	}
}

func TestToolLoopRefusePending(t *testing.T) {
	f := &fakeGateway{chatBodies: []string{toolCallBody("team_config", "read_file"), chatBody(`{"answer": "done"}`)}}
	c := toolClient(t, f)
	ctx := context.Background()
	reads, configs := 0, 0
	l, _ := c.StartMention(MentionRequest{Prompt: "x", Tools: []MentionTool{
		fixedTool("read_file", "code", &reads, true), fixedTool("team_config", "cfg", &configs, false)}})
	if l.Step(ctx) {
		t.Fatal("Step is done with a worker call open")
	}
	l.RefusePending("no more reads")
	if !l.Step(ctx) {
		t.Fatal("Step is not done after the answer")
	}
	got := decodeLoopRequest(t, f.chatRequests[1]).toolResults()
	if want := []string{"call_0=cfg", "call_1=no more reads"}; !slices.Equal(got, want) {
		t.Errorf("tool results = %v, want %v", got, want)
	}
	if ran := l.MentionResult().ToolCalls; reads != 0 || !slices.Equal(ran, []string{"team_config"}) {
		t.Errorf("reads = %d, tool calls = %v, want only what ran", reads, ran)
	}
}

func TestToolLoopNoMoreToolsForcesTheFinalRound(t *testing.T) {
	f := &fakeGateway{chatBodies: []string{toolCallBody("read_file"), chatBody(`{"answer": "done"}`)}}
	c := toolClient(t, f)
	ctx := context.Background()
	reads := 0
	l, _ := c.StartMention(MentionRequest{Prompt: "x", Tools: []MentionTool{fixedTool("read_file", "code", &reads, true)}})
	if l.Step(ctx) {
		t.Fatal("Step is done with a worker call open")
	}
	l.RefusePending("cap")
	l.NoMoreTools()
	if !l.Step(ctx) {
		t.Fatal("the final round must finish the loop")
	}
	last := decodeLoopRequest(t, f.chatRequests[1])
	if f.gotChat != 2 || len(last.Tools) == 0 || last.ToolChoice != "none" {
		t.Errorf("calls = %d, tools = %d, tool_choice = %v, want 2, the tools with none", f.gotChat, len(last.Tools), last.ToolChoice)
	}
}

// A round without a Worker call stops the loop too, its calls not yet run:
// refused at the cap, the next gateway call is the final one.
func TestToolLoopStopsAfterARoundWithoutWorkerTools(t *testing.T) {
	f := &fakeGateway{chatBodies: []string{toolCallBody("team_config"), toolCallBody("team_config"), chatBody(`{"answer": "done"}`)}}
	c := toolClient(t, f)
	ctx := context.Background()
	configs := 0
	l, _ := c.StartMention(MentionRequest{Prompt: "x", Tools: []MentionTool{
		fixedTool("read_file", "code", new(int), true), fixedTool("team_config", "cfg", &configs, false)}})

	if l.Step(ctx) || f.gotChat != 1 {
		t.Fatalf("calls = %d, want the loop open after one", f.gotChat)
	}
	if configs != 0 || l.NeedsWorker() || !slices.Equal(l.Pending(), []PendingCall{{Name: "team_config", Arguments: "{}"}}) {
		t.Errorf("configs = %d, needs worker = %v, pending = %+v", configs, l.NeedsWorker(), l.Pending())
	}
	l.RunPending(ctx)
	if l.Step(ctx) || f.gotChat != 2 || configs != 1 {
		t.Fatalf("calls = %d, configs = %d, want the loop open after two, the first round's tool run", f.gotChat, configs)
	}
	l.RefusePending("cap")
	l.NoMoreTools()
	if !l.Step(ctx) {
		t.Fatal("the final round must finish the loop")
	}

	last := decodeLoopRequest(t, f.chatRequests[2])
	if got, want := last.toolResults(), []string{"call_0=cfg", "call_0=cap"}; !slices.Equal(got, want) {
		t.Errorf("tool results = %v, want %v", got, want)
	}
	if f.gotChat != 3 || configs != 1 || last.ToolChoice != "none" {
		t.Errorf("calls = %d, configs = %d, tool_choice = %v, want 3, 1, none", f.gotChat, configs, last.ToolChoice)
	}
}

// A round with a Worker call among others needs the worker until it ran.
func TestToolLoopNeedsWorker(t *testing.T) {
	f := &fakeGateway{chatBodies: []string{toolCallBody("team_config", "read_file"), chatBody(`{"answer": "done"}`)}}
	c := toolClient(t, f)
	ctx := context.Background()
	l, _ := c.StartMention(MentionRequest{Prompt: "x", Tools: []MentionTool{
		fixedTool("read_file", "code", new(int), true), fixedTool("team_config", "cfg", new(int), false)}})
	if l.Step(ctx) || !l.NeedsWorker() {
		t.Error("a round with a worker call must need the worker")
	}
	l.RunPending(ctx)
	if l.NeedsWorker() {
		t.Error("nothing is pending after RunPending")
	}
}

func contextTestSchema() *llmwire.ResponseFormat {
	return &llmwire.ResponseFormat{Kind: llmwire.FormatJSONSchema, Name: "review_response", Strict: true,
		Schema: map[string]any{"type": "object", "properties": map[string]any{"overview": map[string]any{"type": "string"}},
			"required": []any{"overview"}, "additionalProperties": false}}
}

// A review's schema and tools go out on every round, the last one asks for no
// tool, and the final JSON is the review. Worker tools run in place in Review.
func TestReviewToolLoop(t *testing.T) {
	f := &fakeGateway{costHeader: "0.001", chatBodies: []string{toolCallBody("read_file"), toolCallBody("read_file"),
		toolCallBody("read_file"), chatBody(`{"overview": "fine"}</think>`)}}
	c := toolClient(t, f)
	reads := 0

	got := c.Review(context.Background(), ReviewRequest{Prompt: "PR", ResponseSchema: contextTestSchema(),
		Tools: []MentionTool{fixedTool("read_file", "code", &reads, true)}})

	if got.Outcome != OutcomeOK || got.Review.Summary.Overview != "fine" || got.Raw != `{"overview": "fine"}` {
		t.Fatalf("got %+v (err %v)", got, got.Err)
	}
	if f.gotChat != MaxToolRounds+1 || reads != MaxToolRounds || len(got.Rounds) != MaxToolRounds+1 || len(got.ToolCalls) != MaxToolRounds || got.ToolsOff != "" {
		t.Errorf("calls = %d, reads = %d, result %+v", f.gotChat, reads, got)
	}
	if got.Cost.NanoUSD == nil || *got.Cost.NanoUSD != 4_000_000 || !got.Cost.Answered {
		t.Errorf("cost = %+v, want the four rounds summed", got.Cost)
	}
	for i, body := range f.chatRequests {
		req := decodeLoopRequest(t, body)
		want := "auto"
		if i == MaxToolRounds {
			want = "none"
		}
		if len(req.Tools) != 1 || len(req.ResponseFormat) == 0 || req.ToolChoice != want {
			t.Errorf("round %d: tools = %d, response_format = %s, tool_choice = %v, want 1, the schema, %s",
				i, len(req.Tools), req.ResponseFormat, req.ToolChoice, want)
		}
		if req.Messages[0].Content != ReviewSystemMessage || req.Messages[1].Content != "PR" {
			t.Errorf("round %d does not open with the review's system message and prompt", i)
		}
	}
}

func TestReviewToolLoopFailures(t *testing.T) {
	tools := func() []MentionTool { return []MentionTool{countingTool("t", new(int))} }

	f := &fakeGateway{chatBodies: []string{toolCallBody("t"), chatBody("no json")}}
	got := toolClient(t, f).Review(context.Background(), ReviewRequest{Prompt: "x", Tools: tools()})
	if got.Outcome != OutcomeUnparseable || got.Raw != "no json" {
		t.Errorf("no JSON: outcome %v, raw %q", got.Outcome, got.Raw)
	}

	// A broken later round keeps what was billed and the default summary.
	f = &fakeGateway{costHeader: "0.001", chatBodies: []string{toolCallBody("t"), "not json"}}
	got = toolClient(t, f).Review(context.Background(), ReviewRequest{Prompt: "x", Tools: tools()})
	if got.Outcome != OutcomeError || got.Err == nil || len(got.Rounds) != 1 || got.Cost.NanoUSD == nil ||
		got.Review.Summary.VerdictDecision != DefaultVerdictDecision {
		t.Errorf("broken round: %+v", got)
	}
}

// The tool history outgrowing the window is not the PR being too large.
func TestToolLoopOverflow(t *testing.T) {
	const overflow = `data: {"error":{"message":"maximum context length exceeded","code":"context_length_exceeded"}}` + "\n\n"
	f := &fakeGateway{chatBodies: []string{toolCallBody("t"), overflow}}
	got := toolClient(t, f).Review(context.Background(), ReviewRequest{Prompt: "x", Tools: []MentionTool{countingTool("t", new(int))}})
	if got.Outcome != OutcomeTooLarge || !got.ToolOverflow {
		t.Errorf("later round: outcome %v (err %v), overflow %v", got.Outcome, got.Err, got.ToolOverflow)
	}
	f = &fakeGateway{chatBodies: []string{overflow}}
	got = toolClient(t, f).Review(context.Background(), ReviewRequest{Prompt: "x", Tools: []MentionTool{countingTool("t", new(int))}})
	if got.Outcome != OutcomeTooLarge || got.ToolOverflow {
		t.Errorf("first round: outcome %v (err %v), overflow %v", got.Outcome, got.Err, got.ToolOverflow)
	}
}

// Without tools, or where they cannot be offered, a review is the one call.
func TestReviewWithoutToolsIsOneCall(t *testing.T) {
	tools := []MentionTool{countingTool("t", new(int))}
	for name, tc := range map[string]struct {
		support bool
		req     func(c *Client) ReviewRequest
		off     string
	}{
		"none given": {true, func(*Client) ReviewRequest { return ReviewRequest{Prompt: "x"} }, ""},
		"no support": {false, func(*Client) ReviewRequest { return ReviewRequest{Prompt: "x", Tools: tools} },
			"the model's profile has no tool support"},
		"no room": {true, func(c *Client) ReviewRequest {
			return ReviewRequest{Prompt: "x", Tools: tools, ToolHeadroom: ContextToolHeadroomTokens,
				PromptTokens: c.FitCeiling() - ContextToolHeadroomTokens + 1}
		}, "no room: "},
	} {
		t.Run(name, func(t *testing.T) {
			f := &fakeGateway{chatBody: chatBody(`{"overview": "ok"}`)}
			c := toolClient(t, f)
			c.tools = tc.support
			got := c.Review(context.Background(), tc.req(c))
			if got.Outcome != OutcomeOK || f.gotChat != 1 || len(got.Rounds) != 1 || strings.Contains(string(f.lastChatBody), `"tools"`) {
				t.Errorf("outcome %v, calls %d, rounds %d, body %s", got.Outcome, f.gotChat, len(got.Rounds), f.lastChatBody)
			}
			if !strings.HasPrefix(got.ToolsOff, tc.off) || (got.ToolsOff == "") != (tc.off == "") {
				t.Errorf("ToolsOff = %q, want %q", got.ToolsOff, tc.off)
			}
		})
	}
}

// The same prompt fits the small headroom and not the one for code.
func TestToolHeadroomIsTheRequests(t *testing.T) {
	c := toolClient(t, &fakeGateway{})
	req := MentionRequest{Prompt: "x", PromptTokens: c.FitCeiling() - ToolHeadroomTokens, Tools: []MentionTool{countingTool("t", new(int))}}
	if l, off := c.StartMention(req); l == nil {
		t.Errorf("default headroom: no loop, %q", off)
	}
	req.ToolHeadroom = ContextToolHeadroomTokens
	if l, off := c.StartMention(req); l != nil || !strings.HasPrefix(off, "no room: ") {
		t.Errorf("code headroom: loop %v, reason %q", l != nil, off)
	}
}

// Several models take tool_choice "auto" only, and llmwire refuses "none"
// there: the final round goes out with "auto", and a call made anyway is not
// run.
func TestToolLoopFinalRoundOnAnAutoOnlyProfile(t *testing.T) {
	for name, tc := range map[string]struct {
		last    string
		outcome Outcome
		raw     string
		logged  bool
	}{
		"answers":         {chatBody(`{"overview": "fine"}`), OutcomeOK, `{"overview": "fine"}`, false},
		"calls once more": {toolCallBody("t"), OutcomeUnparseable, "", true},
	} {
		t.Run(name, func(t *testing.T) {
			// The first call is the startup ping.
			f := &fakeGateway{chatBodies: []string{chatBody("ok"), toolCallBody("t"), toolCallBody("t"), toolCallBody("t"), tc.last}}
			var logs bytes.Buffer
			c := autoOnlyClient(t, f, &logs)
			runs := 0

			got := c.Review(context.Background(), ReviewRequest{Prompt: "x", Tools: []MentionTool{countingTool("t", &runs)}})

			if got.Err != nil || got.Outcome != tc.outcome || got.Raw != tc.raw || len(got.Rounds) != MaxToolRounds+1 {
				t.Errorf("outcome = %v (err %v), raw %q, %d rounds", got.Outcome, got.Err, got.Raw, len(got.Rounds))
			}
			if f.gotChat != 1+MaxToolRounds+1 || runs != MaxToolRounds {
				t.Errorf("calls = %d, runs = %d, want %d, %d", f.gotChat, runs, 1+MaxToolRounds+1, MaxToolRounds)
			}
			const cause = "final round returned 1 tool call(s) and no answer"
			if n := strings.Count(logs.String(), cause); (n == 1) != tc.logged || n > 1 {
				t.Errorf("cause logged %d times, want it: %v\n%s", n, tc.logged, &logs)
			}
			if tc.logged && (!got.Review.ParseFailed || got.Review.Summary.VerdictDecision != DefaultVerdictDecision ||
				len(got.Review.Diagnostics) != 1 || !strings.Contains(got.Review.Diagnostics[0].Message, cause)) {
				t.Errorf("review = %+v, want failed with the cause alone", got.Review)
			}

			// Only the last request carries the note, after the history the
			// round before ended on.
			for i, body := range f.chatRequests[1:] {
				req := decodeLoopRequest(t, body)
				if req.ToolChoice != "auto" || len(req.Tools) != 1 {
					t.Errorf("round %d: tool_choice = %v, tools = %d, want auto with the tools", i, req.ToolChoice, len(req.Tools))
				}
				end := req.Messages[len(req.Messages)-1]
				if noted := end.Role == "user" && end.Content == finalRoundNote; noted != (i == MaxToolRounds) {
					t.Errorf("round %d ends on %s %q", i, end.Role, end.Content)
				}
				if i == MaxToolRounds && req.Messages[len(req.Messages)-2].Role != "tool" {
					t.Errorf("the note does not follow the tool results: %+v", req.Messages)
				}
			}
		})
	}
}

// Where "none" goes out it says it all: no note. A call made against it gets
// the same named end, in a mention too.
func TestToolLoopFinalRoundWithNone(t *testing.T) {
	f := &fakeGateway{chatBodies: []string{toolCallBody("t"), toolCallBody("t"), toolCallBody("t"), toolCallBody("t")}}
	c := toolClient(t, f)
	var logs bytes.Buffer
	c.log = slog.New(slog.NewTextHandler(&logs, nil))

	got := c.Mention(context.Background(), MentionRequest{Prompt: "x", Tools: []MentionTool{countingTool("t", new(int))}})

	if got.Answer != "" || f.gotChat != MaxToolRounds+1 || !strings.Contains(logs.String(), "final round returned 1 tool call(s) and no answer") {
		t.Errorf("answer %q, calls %d, logs %s", got.Answer, f.gotChat, &logs)
	}
	if strings.Contains(string(f.lastChatBody), finalRoundNote) {
		t.Errorf("the note goes out beside tool_choice none: %s", f.lastChatBody)
	}
}

// autoOnlyClient is a started client on a profile that takes tool_choice
// "auto" alone.
func autoOnlyClient(t *testing.T, f *fakeGateway, logs *bytes.Buffer) *Client {
	t.Helper()
	doc := strings.Replace(string(llmwiretest.Profiles()), "providers:\n", "providers:\n  litellm: {}\n", 1)
	doc = strings.ReplaceAll(doc, "tool_choice_values: [auto, none, required]\n      supports_forced_choice: true", "tool_choice_values: [auto]")
	reg, err := llmwire.NewRegistry([]byte(doc))
	if err != nil {
		t.Fatal(err)
	}
	const alias = "gateway-alias"
	srv := f.start(t, alias)
	c := newTestClient(t, srv, alias, func(o *Options) {
		o.Registry, o.Logger = reg, slog.New(slog.NewTextHandler(logs, nil))
	})
	if err := c.Startup(context.Background()); err != nil {
		t.Fatal(err)
	}
	return c
}

// Tools and the strict schema go out together, on Chat Completions and on
// Responses (the two protocols fakeGateway speaks).
func TestReviewSendsToolsWithTheSchema(t *testing.T) {
	for model, key := range map[string]string{
		llmwiretest.ChatModel: "response_format", llmwiretest.ResponsesModel: "text",
	} {
		t.Run(model, func(t *testing.T) {
			const alias = "gateway-alias"
			f := &fakeGateway{}
			srv := f.start(t, alias)
			c := newTestClient(t, srv, alias, func(o *Options) {
				o.Model, o.ContextWindow, o.Env = model, 1_000_000, routed(srv.URL, model, alias)
			})
			c.tools = true
			c.Review(context.Background(), ReviewRequest{Prompt: "x", ResponseSchema: contextTestSchema(),
				Tools: []MentionTool{countingTool("t", new(int))}})
			var body map[string]any
			if err := json.Unmarshal(f.lastChatBody, &body); err != nil {
				t.Fatal(err)
			}
			if body["tools"] == nil || body[key] == nil {
				t.Errorf("body = %s, want tools and %s", f.lastChatBody, key)
			}
		})
	}
}

// {context_tools}: nothing when off, the block above the language block when
// on, counted with the template, its numbers the loop's.
func TestContextToolsBlock(t *testing.T) {
	count := counter(t)
	req := AssembleRequest{Template: prompts.Review, Files: []diff.FileReviewData{{Path: "a.go", Diff: "@@ -1 +1 @@\n-x\n+y"}},
		RepoInstructions: "keep {context_tools} literal"}
	off := AssembleReviewPrompt(req, count)
	req.ContextTools = true
	on := AssembleReviewPrompt(req, count)
	mentionOff := RenderMentionPrompt(MentionPromptRequest{Template: prompts.Mention})
	mentionOn := RenderMentionPrompt(MentionPromptRequest{Template: prompts.Mention, ContextTools: true})

	for name, p := range map[string]struct{ off, on, calls string }{
		"review": {off.Prompt, on.Prompt, "4 calls a turn, 12 a review"}, "mention": {mentionOff, mentionOn, "4 calls a turn, 12 an answer"},
	} {
		if strings.Contains(p.off, "read_file") || strings.Contains(p.off, "## Reading more code") {
			t.Errorf("%s: tools described without tools", name)
		}
		block, lang, untrusted := strings.Index(p.on, "\n\n## Reading more code\n\n"), strings.Index(p.on, "\n\n## Output language"), strings.Index(p.on, "\n## Untrusted input")
		if block < 0 || lang < block || untrusted < lang {
			t.Errorf("%s: block at %d, language at %d, untrusted at %d, want that order", name, block, lang, untrusted)
		}
		if !strings.Contains(p.on, p.calls) {
			t.Errorf("%s: lacks %q", name, p.calls)
		}
	}
	if MaxToolCallsPerTurn != 4 || MaxToolCallsPerTurn*MaxToolRounds != 12 {
		t.Error("the loop's caps moved: the {context_tools} blocks name them")
	}
	if !strings.Contains(on.Prompt, "keep {context_tools} literal") {
		t.Error("a {context_tools} inside repo_instructions was expanded")
	}
	if d := on.Breakdown.Template - off.Breakdown.Template; d < count(reviewContextTools)-2 {
		t.Errorf("the template count grew by %d, want the block's %d", d, count(reviewContextTools))
	}
	// "Read-only" in a change-request prompt made the model refuse fixes.
	if readOnly.MatchString(mentionContextTools) {
		t.Error("the mention block says read-only")
	}
}
