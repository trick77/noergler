package inference

import (
	"context"
	"errors"
	"fmt"
	"strconv"
	"strings"

	"github.com/trick77/toolkit/llmwire"

	"github.com/trick77/noergler/internal/visual"
)

// Outcome says how a review call ended. Every value but OutcomeOK is a skip
// the caller turns into a posted notice rather than a silent no-review.
type Outcome int

const (
	// OutcomeOK is a response that parsed.
	OutcomeOK Outcome = iota
	// OutcomeTimedOut is the hard wall-clock cap firing.
	OutcomeTimedOut
	// OutcomeTooLarge is the prompt exceeding the model's real limit, whether
	// caught by the pre-flight check, a 413, or a 400 naming an overflow.
	OutcomeTooLarge
	// OutcomeUnparseable is an empty or non-JSON response, including a refusal.
	OutcomeUnparseable
	// OutcomeError is anything else: a dial failure, a 5xx, a 401.
	OutcomeError
	// OutcomeRateLimited is the gateway's rate limit: a 429, or the same
	// refusal as an error frame inside an open stream.
	OutcomeRateLimited
)

func (o Outcome) String() string {
	switch o {
	case OutcomeOK:
		return "ok"
	case OutcomeTimedOut:
		return "timed_out"
	case OutcomeTooLarge:
		return "too_large"
	case OutcomeUnparseable:
		return "unparseable"
	case OutcomeRateLimited:
		return "rate_limited"
	default:
		return "error"
	}
}

// ReviewResult is one review call: what the model said, what it cost, and how
// it ended.
type ReviewResult struct {
	Outcome Outcome
	Review  ParsedReview
	Cost    CallCost
	// Raw is the model's content verbatim, the assistant turn the Almanach
	// note call replays so the gateway's prefix cache can serve the
	// conversation. Empty when the gateway never answered.
	Raw string
	// Err carries the underlying failure for OutcomeError, OutcomeTimedOut and
	// OutcomeTooLarge. Nil on success.
	Err error
	// Rounds is each billed call's own cost, one without tools; Cost is their
	// SumCosts.
	Rounds []CallCost
	// ToolCalls, CappedCalls, ToolOverflow and ToolsOff are MentionResult's.
	ToolCalls    []string
	CappedCalls  int
	ToolOverflow bool
	ToolsOff     string
}

// contextOverflowMarkers identify a 400 that is really an overflow. The
// pre-flight fit check catches almost every case; this is the backstop for a
// model whose real limit is below its advertised window.
var contextOverflowMarkers = []string{
	"context length",
	"context window",
	"context_length_exceeded",
	"context_window_exceeded",
}

// ReviewRequest is one review call's inputs. The prompt is already assembled.
type ReviewRequest struct {
	Prompt string
	// PromptTokens is the caller's count of Prompt, used for the pre-flight
	// fit check. Zero skips the check.
	PromptTokens int
	// ResponseSchema, when set, is sent as a strict JSON schema.
	ResponseSchema *llmwire.ResponseFormat
	// Images are the screenshot pairs to describe, sent in a second user
	// message after the prompt so the prompt's prefix stays cacheable. Sent
	// only to a model whose profile has vision; PromptTokens includes them.
	Images []VisualImage
	// VisualKnown are the sentences the PR's summary already shows for
	// screenshots described in earlier calls, sent with Images so a new
	// screenshot of the same change can reuse one verbatim and fold with it.
	// The caller counts VisualKnownText into PromptTokens; the evals send
	// one call per case and none.
	VisualKnown []string
	// Tools the model may call before it answers. None, or a model whose
	// profile has no tool support, or a prompt without the headroom: one
	// plain call.
	Tools []MentionTool
	// ToolHeadroom is the tokens the tool history may add; 0 =
	// ToolHeadroomTokens.
	ToolHeadroom int
}

// VisualImage is one changed screenshot, cut to what changed.
type VisualImage struct {
	// ID is what the model answers under in visual_changes: "V1", "V2".
	ID   string
	Path string
	// Before and After are data: URIs; Before is "" for an added screenshot.
	Before, After string
	// Cropped: both show the changed region only, not the whole screen.
	Cropped bool
}

// visualMessage is the user turn carrying the screenshots: the sentences
// already shown, if any, then per pair a label and the before and after
// image.
func visualMessage(images []VisualImage, known []string) llmwire.Message {
	parts := []llmwire.Part{{Kind: llmwire.PartText, Text: VisualIntro}}
	if text := VisualKnownText(known); text != "" {
		parts = append(parts, llmwire.Part{Kind: llmwire.PartText, Text: text})
	}
	for _, img := range images {
		parts = append(parts, llmwire.Part{Kind: llmwire.PartText, Text: VisualLabel(img)})
		if img.Before != "" {
			parts = append(parts, llmwire.Part{Kind: llmwire.PartImage, URL: img.Before})
		}
		parts = append(parts, llmwire.Part{Kind: llmwire.PartImage, URL: img.After})
	}
	return llmwire.Message{Role: llmwire.RoleUser, Parts: parts}
}

// VisualIntro heads the screenshot turn. The rules are in review.txt; this
// only says what follows. Exported so the caller counts it into the fit
// check with the labels.
const VisualIntro = "Changed test screenshots of this PR, for `visual_changes`. Name each id in exactly one item."

// VisualKnownHeader heads the earlier sentences; review.txt names it and
// says what to do with them, this part only lists them.
const VisualKnownHeader = "Earlier sentences, from this PR's other screenshots:"

// VisualKnownText is the part listing the sentences earlier calls wrote for
// the PR's other screenshots; "" for none. Screenshots of one change sent
// in different calls folded only when the model happened to word them alike
// (user, 2026-11-02): handed the earlier sentence, it can copy it.
func VisualKnownText(known []string) string {
	if len(known) == 0 {
		return ""
	}
	var b strings.Builder
	b.WriteString(VisualKnownHeader)
	for _, s := range known {
		b.WriteString("\n- ")
		b.WriteString(s)
	}
	return b.String()
}

// NewVisualImage is the n-th (from 0) image of a call, from its pixel diff,
// and what it costs the fit check: the images' estimate plus the text the
// turn wraps them in, its intro counted with the first. The review and the
// evals build images through it, so both weigh the images the same; the
// earlier sentences only a review sends are counted on top.
func NewVisualImage(n int, path string, res visual.Result, count CountFunc) (VisualImage, int) {
	img := VisualImage{ID: fmt.Sprintf("V%d", n+1), Path: path, After: visual.DataURI(res.After), Cropped: res.Cropped}
	if res.Before != nil {
		img.Before = visual.DataURI(res.Before)
	}
	cost := res.Tokens + count(VisualLabel(img))
	if n == 0 {
		cost += count(VisualIntro)
	}
	return img, cost
}

// VisualTextTokens is the text a call's screenshot turn wraps its images in:
// the intro once and each label. NewVisualImage's costs over a call sum to
// this plus the images' own estimate.
func VisualTextTokens(images []VisualImage, count CountFunc) int {
	if len(images) == 0 {
		return 0
	}
	n := count(VisualIntro)
	for _, img := range images {
		n += count(VisualLabel(img))
	}
	return n
}

// VisualLabel is the text before one pair's images.
func VisualLabel(img VisualImage) string {
	label := img.ID + ": `" + img.Path + "`"
	switch {
	case img.Before == "":
		return label + " (added; one image)"
	case img.Cropped:
		return label + " (before, then after; cropped to the changed region)"
	}
	return label + " (before, then after)"
}

// Vision reports whether the model's profile takes images, as read at
// startup. Asked of the profile, never probed.
func (c *Client) Vision() bool { return c.vision }

// Review runs one review: one call, or a tool loop when the request has tools
// and they can be offered, every tool run in place.
//
// The pre-flight check (tooLarge) refuses a prompt that cannot fit before
// spending anything: the whole PR is reviewed in one call, so an overflow is
// a skip, not a partial review.
func (c *Client) Review(ctx context.Context, req ReviewRequest) ReviewResult {
	l, toolsOff := c.StartReview(req)
	if l != nil {
		l.run(ctx)
		return l.ReviewResult()
	}
	if err := c.tooLarge(req.PromptTokens); err != nil {
		return ReviewResult{Outcome: OutcomeTooLarge, Review: ParsedReview{Summary: NewReviewSummary()}, ToolsOff: toolsOff, Err: err}
	}

	chat := llmwire.ChatRequest{
		Model:     c.model,
		Reasoning: c.reasoning(),
		Messages:  c.reviewMessages(req),
	}
	if req.ResponseSchema != nil {
		chat.ResponseFormat = *req.ResponseSchema
	}

	resp, warnings, err := c.chat(ctx, chat)
	if err != nil {
		out := ReviewResult{
			Outcome:  classifyCallError(ctx, err),
			Review:   ParsedReview{Summary: NewReviewSummary()},
			Cost:     paid(resp, warnings),
			ToolsOff: toolsOff,
			Err:      err,
		}
		if out.Cost.Answered {
			out.Rounds = []CallCost{out.Cost}
		}
		return out
	}

	cost := costOf(resp, warnings)
	out := ReviewResult{Review: c.parseReview(ctx, resp.Content), Cost: cost, Rounds: []CallCost{cost}, Raw: resp.Content, ToolsOff: toolsOff}
	if out.Review.ParseFailed {
		out.Outcome = OutcomeUnparseable
	}
	return out
}

// reviewMessages opens a review's conversation.
func (c *Client) reviewMessages(req ReviewRequest) []llmwire.Message {
	messages := []llmwire.Message{llmwire.System(ReviewSystemMessage), llmwire.User(req.Prompt)}
	// Never to a model without vision: llmwire refuses the whole request,
	// and the caller has already said "not compared" for these.
	if len(req.Images) > 0 && c.vision {
		messages = append(messages, visualMessage(req.Images, req.VisualKnown))
	}
	return messages
}

// parseReview parses a review answer. The parser is pure, so its
// operator-facing lines surface here, where the caller's context carries team
// and pr_tag. Emitting them inside the parser would leave them unbound.
func (c *Client) parseReview(ctx context.Context, content string) ParsedReview {
	parsed := ParseReview(content)
	for _, d := range parsed.Diagnostics {
		c.log.Log(ctx, d.Level, d.Message)
	}
	return parsed
}

// MentionRequest is one mention call's inputs.
type MentionRequest struct {
	Prompt       string
	PromptTokens int
	// Tools the model may call. Ignored on a model whose profile has no
	// tool support: the answer is then one plain call, as before.
	Tools []MentionTool
	// ToolHeadroom is the tokens the tool history may add; 0 =
	// ToolHeadroomTokens.
	ToolHeadroom int
	// Fix is the fix call, made only when the answer says `apply` (the PR
	// author asked noergler to apply its own earlier answer); nil when
	// noergler may not, or cannot, apply it here.
	Fix *FindingFixRequest
}

// MentionResult is one mention, one call or a tool loop of several.
type MentionResult struct {
	Outcome Outcome
	// Answer is the rendered markdown, empty unless the outcome is OK.
	Answer string
	// Cost is the whole answer's, SumCosts of Rounds.
	Cost CallCost
	// Rounds is each call's own cost, one per round, for the per-call log.
	Rounds []CallCost
	// ToolCalls names each tool run, in order; CappedCalls counts the calls
	// past MaxToolCallsPerTurn that were refused.
	ToolCalls   []string
	CappedCalls int
	// ToolOverflow is OutcomeTooLarge caused by the tool history, not by
	// the PR: the first round fitted.
	ToolOverflow bool
	// ToolsOff is why the tools were not offered, "" when they were or the
	// request had none: a model without them answers settings questions
	// with "cannot see", so the caller logs it.
	ToolsOff string
	Err      error
	// Apply is the envelope's `apply`: the comment asks noergler to apply
	// the suggestion of its answer replied to. The model's reading only:
	// code decides whether that may happen.
	Apply bool
	// Fix is the fix call's result, nil when none was made.
	Fix *FindingFixResult
}

// Mention answers a developer's question about a PR.
//
// Unlike a review there is no schema and no unparseable outcome: the envelope
// parser falls back to the raw text, so a model that ignores the envelope
// still produces a usable reply.
//
// An answer that says `apply`, with a Fix request, makes the fix call on
// the same pool slot, as a finding reply does: the posting stage can stage
// nothing.
func (c *Client) Mention(ctx context.Context, req MentionRequest) MentionResult {
	res := c.mention(ctx, req)
	if res.Outcome == OutcomeOK && res.Apply && req.Fix != nil {
		fix := c.FindingFix(ctx, *req.Fix)
		res.Fix = &fix
	}
	return res
}

func (c *Client) mention(ctx context.Context, req MentionRequest) MentionResult {
	l, toolsOff := c.StartMention(req)
	if l != nil {
		return c.mentionWithTools(ctx, l)
	}
	resp, cost, outcome, err := c.answerAs(ctx, MentionQASystemMessage, req.Prompt, req.PromptTokens, nil)
	if outcome != OutcomeOK {
		out := MentionResult{Outcome: outcome, ToolsOff: toolsOff, Err: err}
		if cost.Answered {
			out.Cost, out.Rounds = cost, []CallCost{cost}
		}
		return out
	}
	answer, apply := ParseMentionEnvelope(resp.Content)
	return MentionResult{Answer: answer, Apply: apply, Cost: cost, Rounds: []CallCost{cost}, ToolsOff: toolsOff}
}

// Tools reports whether the model's profile takes tool calls, as read at
// startup. Asked of the profile, never probed.
func (c *Client) Tools() bool { return c.tools }

// TooLargeError is the pre-flight refusal: the assembled prompt exceeds the
// context window less the reply reserve.
type TooLargeError struct {
	PromptTokens int
	Ceiling      int
}

func (e *TooLargeError) Error() string {
	return "prompt of " + strconv.Itoa(e.PromptTokens) + " tokens exceeds the fit ceiling of " + strconv.Itoa(e.Ceiling)
}

// classifyCallError maps a failed call to an outcome.
//
// llmwire applies the call timeout to a context it derives itself, so the
// caller's ctx.Err() stays nil and its sentinels are plain errors that never
// unwrap to context.DeadlineExceeded. A stream fails on one of three bounds:
// the call cap, the headers (ErrNoResponseHeaders) or a silence past
// IdleTimeout (ErrStreamIdle). All are the model being too slow and all must
// read as a timeout, or a hung model is reported to the operator as a generic
// error.
func classifyCallError(ctx context.Context, err error) Outcome {
	if isOverflow(err) {
		return OutcomeTooLarge
	}
	if isRateLimited(err) {
		return OutcomeRateLimited
	}
	if errors.Is(err, llmwire.ErrCallCap) || errors.Is(err, llmwire.ErrNoResponseHeaders) ||
		errors.Is(err, llmwire.ErrStreamIdle) {
		return OutcomeTimedOut
	}
	// A caller's own deadline counts too: the review queue bounds a job.
	if errors.Is(err, context.DeadlineExceeded) || errors.Is(ctx.Err(), context.DeadlineExceeded) {
		return OutcomeTimedOut
	}
	return OutcomeError
}

// rateLimitCode is the provider's code for a rate limit sent inside a 2xx
// stream. llmwire classifies such a frame (status 0) as ErrUpstream; only
// APIError.Code tells it apart.
const rateLimitCode = "rate_limit_exceeded"

// The LiteLLM proxy's spelling of a rate limit inside a 2xx stream:
// {"code":"429","type":"throttling_error"}.
const (
	rateLimitInBandCode = "429"
	rateLimitInBandType = "throttling_error"
)

// isRateLimited reports whether an error is the gateway's rate limit: a 429
// (llmwire.ErrRateLimited, a *llmwire.RateLimitError), an error frame
// carrying rateLimitCode, or an in-band (status 0) frame in the LiteLLM
// proxy's spelling. A LiteLLM budget cap also arrives as a 429
// (type "budget_exceeded", "Budget has been exceeded"): it is excluded by its
// marker and stays OutcomeError, so it can never ignore a PR.
func isRateLimited(err error) bool {
	var api *llmwire.APIError
	if errors.As(err, &api) && isBudgetCap(api) {
		return false
	}
	if errors.Is(err, llmwire.ErrRateLimited) {
		return true
	}
	if api == nil {
		return false
	}
	if api.Code == rateLimitCode {
		return true
	}
	return api.StatusCode == 0 && (api.Code == rateLimitInBandCode || api.Type == rateLimitInBandType)
}

// isBudgetCap reports whether an API error is a key's budget cap: "budget"
// in its code, type or message, any case.
func isBudgetCap(api *llmwire.APIError) bool {
	body := strings.ToLower(api.Code + " " + api.Type + " " + api.Message)
	return strings.Contains(body, "budget")
}

// isOverflow reports whether an error is a context-window overflow: a 413, or
// a 400 whose body names one of the markers, or the same refusal as an error
// frame inside an open stream (status 0: the 200 was already sent).
func isOverflow(err error) bool {
	var api *llmwire.APIError
	if !errors.As(err, &api) {
		return false
	}
	if api.StatusCode == 413 {
		return true
	}
	if api.StatusCode != 400 && api.StatusCode != 0 {
		return false
	}
	body := strings.ToLower(api.Message + " " + api.Code + " " + api.Type + " " + api.Param)
	for _, marker := range contextOverflowMarkers {
		if strings.Contains(body, marker) {
			return true
		}
	}
	return false
}
