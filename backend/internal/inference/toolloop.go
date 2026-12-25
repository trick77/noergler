package inference

import (
	"context"
	"fmt"
	"log/slog"
	"slices"
	"strconv"
	"strings"

	"github.com/trick77/toolkit/llmwire"
)

// ToolLoop is one conversation with tools, the mention Q&A's or a review's:
// up to MaxToolRounds rounds with the tools on offer, then one asking for
// none, which forces an answer. Each round is a full streamed call with the
// whole history.
//
// It is resumable for two reasons: the caller checks the ownership and the
// cost cap between every two rounds, and a Worker tool calls Bitbucket while
// the gateway call must not hold the review worker. Step runs on the pool and
// stops after each round, RunPending (or RefusePending) runs on the worker
// when NeedsWorker, then Step goes on. One goroutine at a time: the hand-over
// between them is the caller's.
type ToolLoop struct {
	// Rounds is each call's own cost, one per billed round.
	Rounds []CallCost
	// ToolCalls names each tool run, in the calls' order, a repeated call
	// included; CappedCalls counts the calls past MaxToolCallsPerTurn.
	ToolCalls   []string
	CappedCalls int
	// ToolOverflow is OutcomeTooLarge caused by the tool history: the first
	// round fitted.
	ToolOverflow bool

	c        *Client
	messages []llmwire.Message
	tools    []llmwire.Tool
	byName   map[string]MentionTool
	format   *llmwire.ResponseFormat
	// review: the final content is parsed as one, in Step, where the
	// caller's context puts team and pr_tag on the parser's log lines.
	review bool

	round       int
	noMoreTools bool
	// turn holds the last turn's results until its pending calls have
	// theirs: they go into the history in the calls' order.
	turn    []toolAnswer
	pending []pendingTool
	// needsWorker: a pending call is a Worker tool's.
	needsWorker bool

	done    bool
	content string
	parsed  ParsedReview
	outcome Outcome
	err     error
}

// PendingCall is a call waiting for its result.
type PendingCall struct {
	Name, Arguments string
}

type pendingTool struct {
	PendingCall
	run func(ctx context.Context, arguments string) string
}

// toolAnswer is what one call id gets back.
type toolAnswer struct {
	id, name string
	capped   bool
	result   string
	// pending is the index into ToolLoop.pending of the call whose result
	// this is, -1 when result already holds it. A repeated call shares one.
	pending int
}

// Loop is a ToolLoop as its caller steps it. One goroutine at a time: handing
// it from the pool to the worker and back is the caller's to order.
type Loop interface {
	// Step sends one gateway call: true when the model is done, false when
	// it asked for tools. Runs on the inference pool.
	Step(ctx context.Context) bool
	// NeedsWorker: a pending call calls Bitbucket, so RunPending must run on
	// the review worker. False: it may run on the pool.
	NeedsWorker() bool
	// Pending lists the calls waiting for RunPending or RefusePending.
	Pending() []PendingCall
	// RunPending runs them.
	RunPending(ctx context.Context)
	// RefusePending answers each of them with result instead; nothing runs.
	RefusePending(result string)
	// NoMoreTools makes the next gateway call the last one.
	NoMoreTools()
	// RoundCosts is each billed call's cost so far, readable between steps.
	RoundCosts() []CallCost
	// ReviewResult and MentionResult are the result of a loop started as
	// one, valid only after Step returned true.
	ReviewResult() ReviewResult
	MentionResult() MentionResult
}

var _ Loop = (*ToolLoop)(nil)

// StartMention is the loop for a mention, for a caller that steps it itself;
// Mention does it in one go. Nil when no tools are offered, with the reason
// when the request had some: answer with a plain Mention then. The Fix call
// is not the loop's: the caller makes it on the result's Apply.
func (c *Client) StartMention(req MentionRequest) (Loop, string) {
	return asLoop(c.startMention(req))
}

// StartReview is StartMention for a review: the response schema and the tools
// go out on every round. Nil means one plain Review call.
func (c *Client) StartReview(req ReviewRequest) (Loop, string) {
	return asLoop(c.startReview(req))
}

// asLoop keeps a missing loop a nil interface: a nil *ToolLoop inside one
// would compare unequal to nil.
func asLoop(l *ToolLoop, off string) (Loop, string) {
	if l == nil {
		return nil, off
	}
	return l, off
}

func (c *Client) startMention(req MentionRequest) (*ToolLoop, string) {
	if offered, off := c.toolsOffered(req.Tools, req.PromptTokens, req.ToolHeadroom); !offered {
		return nil, off
	}
	return c.newToolLoop([]llmwire.Message{llmwire.System(MentionQASystemMessage), llmwire.User(req.Prompt)}, req.Tools), ""
}

func (c *Client) startReview(req ReviewRequest) (*ToolLoop, string) {
	if offered, off := c.toolsOffered(req.Tools, req.PromptTokens, req.ToolHeadroom); !offered {
		return nil, off
	}
	l := c.newToolLoop(c.reviewMessages(req), req.Tools)
	l.format, l.review = req.ResponseSchema, true
	return l, ""
}

// toolsOffered decides whether a request's tools go out, and why not. The
// room check covers the pre-flight one (tooLarge): a prompt that leaves the
// headroom fits.
func (c *Client) toolsOffered(tools []MentionTool, promptTokens, headroom int) (bool, string) {
	if headroom <= 0 {
		headroom = ToolHeadroomTokens
	}
	switch {
	case len(tools) == 0:
		return false, ""
	case !c.tools:
		return false, "the model's profile has no tool support"
	case c.Ready() && promptTokens+headroom > c.FitCeiling():
		return false, "no room: " + strconv.Itoa(promptTokens) + "+" + strconv.Itoa(headroom) +
			" tokens exceed the fit ceiling of " + strconv.Itoa(c.FitCeiling())
	}
	return true, ""
}

func (c *Client) newToolLoop(messages []llmwire.Message, tools []MentionTool) *ToolLoop {
	l := &ToolLoop{c: c, messages: messages, tools: make([]llmwire.Tool, len(tools)), byName: make(map[string]MentionTool, len(tools))}
	for i, t := range tools {
		params := t.Parameters
		if params == nil {
			params = map[string]any{"type": "object", "properties": map[string]any{}, "additionalProperties": false}
		}
		l.tools[i] = llmwire.Tool{Name: t.Name, Description: t.Description, Parameters: params}
		l.byName[t.Name] = t
	}
	return l
}

// Step sends one gateway call. True: the model is done, read the result.
// False: it asked for tools; RunPending or RefusePending, then Step again.
// One call per Step, so the caller stands between every two billed rounds.
// While calls are pending it sends nothing and stays false.
func (l *ToolLoop) Step(ctx context.Context) (done bool) {
	if l.done || len(l.pending) > 0 {
		return l.done
	}
	// The tools stay defined in every round: a history holding tool
	// calls without them is refused by some routes (Anthropic, Bedrock).
	// The last round asks for none instead. llmwire refuses that on a
	// profile that takes "auto" only, so there "auto" goes out again and
	// a call the model makes anyway is not run.
	final := l.noMoreTools || l.round >= MaxToolRounds
	if final && l.c.noChoiceNone {
		// Nothing else in that request says the tools are over. At the
		// end, so everything before it stays as sent (prefix cache).
		l.messages = append(l.messages, llmwire.User(finalRoundNote))
	}
	chat := llmwire.ChatRequest{Model: l.c.model, Reasoning: l.c.reasoning(), Messages: l.messages, Tools: l.tools,
		ToolChoice: llmwire.ToolChoice{Mode: llmwire.ToolChoiceAuto}}
	if final && !l.c.noChoiceNone {
		chat.ToolChoice.Mode = llmwire.ToolChoiceNone
	}
	if l.format != nil {
		chat.ResponseFormat = *l.format
	}
	resp, warnings, err := l.c.chat(ctx, chat)
	if err != nil {
		// The rounds before were billed: their total stands, and so does
		// this one's when its stream was cut after the usage.
		if cost := paid(resp, warnings); cost.Answered {
			l.Rounds = append(l.Rounds, cost)
		}
		l.done, l.outcome, l.err = true, classifyCallError(ctx, err), err
		// Past the first round the PR fitted: what overflowed is the
		// tool history, and "the PR is too large" would be untrue.
		l.ToolOverflow = l.outcome == OutcomeTooLarge && l.round > 0
		return true
	}
	l.Rounds = append(l.Rounds, costOf(resp, warnings))
	if len(resp.ToolCalls) == 0 || final {
		l.finish(ctx, resp.Content, len(resp.ToolCalls))
		return true
	}
	// The turn as the model sent it: on the Responses protocol it carries
	// the reasoning item, and a rebuilt turn without it is refused.
	l.messages = append(l.messages, resp.Assistant())
	l.round++
	l.answer(ctx, resp.ToolCalls)
	return false
}

// finalRoundNote ends the final request where tool_choice "none" cannot say it.
const finalRoundNote = "No more tools are available: do not call any. Answer now with what you have, in the format asked for above."

// finish takes the final content; calls counts the tool calls the turn made
// anyway, which are not run.
func (l *ToolLoop) finish(ctx context.Context, content string, calls int) {
	// A stray </think> was seen after a multi-turn tool history (llmwire
	// FINDINGS §2): it is markup, never the answer.
	l.done, l.content = true, strings.ReplaceAll(content, "</think>", "")
	if calls > 0 && strings.TrimSpace(l.content) == "" {
		// Named here, or it reads as a refusal or as broken JSON.
		d := ParseDiagnostic{Level: slog.LevelWarn,
			Message: fmt.Sprintf("final round returned %d tool call(s) and no answer: not run, no further gateway call", calls)}
		l.c.log.Log(ctx, d.Level, d.Message)
		if l.review {
			l.outcome = OutcomeUnparseable
			l.parsed = ParsedReview{Summary: NewReviewSummary(), ParseFailed: true, Diagnostics: []ParseDiagnostic{d}}
		}
		return
	}
	if !l.review {
		return
	}
	if l.parsed = l.c.parseReview(ctx, l.content); l.parsed.ParseFailed {
		l.outcome = OutcomeUnparseable
	}
}

// answer takes a turn's calls, the first MaxToolCallsPerTurn of them. With a
// Worker call among them it queues those and runs the others here; without
// one it queues them all, so the caller can refuse them where it stands.
// Every call id gets a result, or the next request is refused.
func (l *ToolLoop) answer(ctx context.Context, calls []llmwire.ToolCall) {
	l.turn = nil
	l.needsWorker = slices.ContainsFunc(calls[:min(len(calls), MaxToolCallsPerTurn)],
		func(call llmwire.ToolCall) bool { return l.byName[call.Name].Worker })
	first := map[string]int{}
	for i, call := range calls {
		a := toolAnswer{id: call.ID, name: call.Name, pending: -1}
		key := call.Name + "\x00" + call.Arguments
		prior, repeated := first[key]
		tool, known := l.byName[call.Name]
		switch {
		case i >= MaxToolCallsPerTurn:
			a.capped, a.result = true, toolCapResult
			l.CappedCalls++
		case repeated:
			a.result, a.pending = l.turn[prior].result, l.turn[prior].pending
		case !known:
			a.result = `{"error": "unknown tool"}`
		case tool.Worker || !l.needsWorker:
			a.pending = len(l.pending)
			l.pending = append(l.pending, pendingTool{PendingCall{call.Name, call.Arguments}, tool.Run})
		default:
			a.result = tool.Run(ctx, call.Arguments)
		}
		if !repeated {
			first[key] = i
		}
		l.turn = append(l.turn, a)
	}
	if len(l.pending) == 0 {
		l.settle(nil, false)
	}
}

// settle puts the turn's results into the history, in the calls' order.
func (l *ToolLoop) settle(results []string, refused bool) {
	for _, a := range l.turn {
		if a.pending >= 0 {
			a.result = results[a.pending]
		}
		l.messages = append(l.messages, llmwire.ToolResult(a.id, a.result))
		if !a.capped && (a.pending < 0 || !refused) {
			l.ToolCalls = append(l.ToolCalls, a.name)
		}
	}
	l.turn, l.pending, l.needsWorker = nil, nil, false
}

// NeedsWorker reports whether a pending call calls Bitbucket.
func (l *ToolLoop) NeedsWorker() bool { return l.needsWorker }

// Pending lists the calls waiting for their result, each repeated one once.
func (l *ToolLoop) Pending() []PendingCall {
	out := make([]PendingCall, len(l.pending))
	for i, p := range l.pending {
		out[i] = p.PendingCall
	}
	return out
}

// RunPending runs the pending calls, one after the other: only ever on the
// review worker when NeedsWorker.
func (l *ToolLoop) RunPending(ctx context.Context) {
	results := make([]string, len(l.pending))
	for i, p := range l.pending {
		results[i] = p.run(ctx, p.Arguments)
	}
	l.settle(results, false)
}

// RefusePending answers every pending call with result; nothing runs.
func (l *ToolLoop) RefusePending(result string) {
	results := make([]string, len(l.pending))
	for i := range results {
		results[i] = result
	}
	l.settle(results, true)
}

// NoMoreTools makes the next gateway call the final round, whatever the round
// counter says: the PR's cost cap is reached. Pending calls still need their
// result first.
func (l *ToolLoop) NoMoreTools() { l.noMoreTools = true }

// RoundCosts is Rounds.
func (l *ToolLoop) RoundCosts() []CallCost { return l.Rounds }

// run steps the loop to its end with the Worker tools run in place, for a
// caller that needs no worker.
func (l *ToolLoop) run(ctx context.Context) {
	for !l.Step(ctx) {
		l.RunPending(ctx)
	}
}

// MentionResult is the mention's result, once Step returned true.
func (l *ToolLoop) MentionResult() MentionResult {
	res := MentionResult{Outcome: l.outcome, Err: l.err, Cost: SumCosts(l.Rounds), Rounds: l.Rounds,
		ToolCalls: l.ToolCalls, CappedCalls: l.CappedCalls, ToolOverflow: l.ToolOverflow}
	if l.outcome == OutcomeOK {
		res.Answer, res.Apply = ParseMentionEnvelope(l.content)
	}
	return res
}

// ReviewResult is the review's result, once Step returned true.
func (l *ToolLoop) ReviewResult() ReviewResult {
	res := ReviewResult{Outcome: l.outcome, Err: l.err, Review: l.parsed, Raw: l.content, Cost: SumCosts(l.Rounds),
		Rounds: l.Rounds, ToolCalls: l.ToolCalls, CappedCalls: l.CappedCalls, ToolOverflow: l.ToolOverflow}
	if l.err != nil {
		res.Review = ParsedReview{Summary: NewReviewSummary()}
	}
	return res
}
