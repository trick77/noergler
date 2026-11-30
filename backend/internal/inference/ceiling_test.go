package inference

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"testing"

	"github.com/trick77/toolkit/llmwire"
)

// The fit ceiling is the window less the reply reserve (OutputTokenReserve),
// not the compression budget.
//
// Using the budget instead would skip PRs the model can hold: with a 1M window
// and the default knobs the budget is 628k and the ceiling 936k, and
// compression legitimately produces prompts between the two.
func TestFitCeilingIsNotTheCompressionBudget(t *testing.T) {
	const alias = "gateway-alias"
	f := &fakeGateway{}
	srv := f.start(t, alias)
	c := newTestClient(t, srv, alias, func(o *Options) { o.ContextWindow = 1_000_000 })

	if got, want := c.FitCeiling(), 1_000_000-OutputTokenReserve; got != want {
		t.Errorf("FitCeiling = %d, want %d", got, want)
	}
	if got := c.InputTokenBudget(); got != 628_000 {
		t.Errorf("InputTokenBudget = %d, want 628000", got)
	}
	if c.FitCeiling() <= c.InputTokenBudget() {
		t.Fatal("the ceiling must exceed the compression budget, or large PRs are skipped")
	}
}

// A prompt between the budget and the ceiling is reviewed, not skipped. This
// is the case the wrong ceiling silently lost.
func TestPromptBetweenBudgetAndCeilingIsReviewed(t *testing.T) {
	f := &fakeGateway{chatBody: chatBody(`{"overview": "ok"}`)}
	c := reviewClient(t, f)

	between := (c.InputTokenBudget() + c.FitCeiling()) / 2
	got := c.Review(context.Background(), ReviewRequest{Prompt: "x", PromptTokens: between})
	if got.Outcome != OutcomeOK {
		t.Errorf("Outcome = %v, want ok for a prompt the model can hold", got.Outcome)
	}
	if f.gotChat != 1 {
		t.Error("the model should have been called")
	}
}

// llmwire's own timeouts must read as timed out, not as a generic error: it
// applies CallTimeout to a derived context, so neither sentinel unwraps to
// context.DeadlineExceeded.
func TestLLMWireTimeoutSentinelsClassifyAsTimedOut(t *testing.T) {
	if errors.Is(llmwire.ErrCallCap, context.DeadlineExceeded) {
		t.Error("assumption broken: ErrCallCap now unwraps to DeadlineExceeded")
	}
	for _, err := range []error{llmwire.ErrCallCap, llmwire.ErrNoResponseHeaders, llmwire.ErrStreamIdle} {
		if got := classifyCallError(context.Background(), err); got != OutcomeTimedOut {
			t.Errorf("classifyCallError(%v) = %v, want timed_out", err, got)
		}
	}
}

// An overflow refused inside an open stream arrives as an error frame after
// the 200, status 0: it is the same too-large as a 400, not a gateway fault.
func TestInStreamOverflowIsTooLarge(t *testing.T) {
	frame := &llmwire.APIError{Code: "context_length_exceeded", Message: "too long"}
	if got := classifyCallError(context.Background(), frame); got != OutcomeTooLarge {
		t.Errorf("in-stream overflow = %v, want too_large", got)
	}
	other := &llmwire.APIError{Code: "1210", Message: "upstream exploded"}
	if got := classifyCallError(context.Background(), other); got != OutcomeError {
		t.Errorf("in-stream other error = %v, want error", got)
	}
}

// A stream cut after its usage was billed and is recorded like an answer; one
// that never got that far, or never opened, reported nothing.
func TestPaidKeepsOnlyABilledStream(t *testing.T) {
	if got := paid(nil, nil); got.Answered || got.NanoUSD != nil {
		t.Errorf("no stream = %+v, want the zero cost", got)
	}
	if got := paid(&llmwire.ChatResponse{}, nil); got.Answered {
		t.Errorf("no usage = %+v, want not answered", got)
	}
	resp := &llmwire.ChatResponse{Usage: llmwire.Usage{
		Input:  llmwire.InputTokens{Total: new(int64(100))},
		Output: llmwire.OutputTokens{Total: new(int64(5))},
		Cost:   llmwire.Cost{NanoUSD: 7_000, Provenance: llmwire.Reported},
	}}
	got := paid(resp, []llmwire.Warning{{Kind: llmwire.WarnOther, Feature: "f", Details: "d"}})
	if !got.Answered || got.NanoUSD == nil || *got.NanoUSD != 7_000 || len(got.Warnings) != 1 {
		t.Errorf("billed stream = %+v, want answered at 7000 nano with its warning", got)
	}
}

// A caller's own deadline still counts, and an unrelated error does not.
func TestClassifyCallError(t *testing.T) {
	if got := classifyCallError(context.Background(), context.DeadlineExceeded); got != OutcomeTimedOut {
		t.Errorf("a caller deadline = %v, want timed_out", got)
	}
	if got := classifyCallError(context.Background(), errors.New("boom")); got != OutcomeError {
		t.Errorf("an unrelated error = %v, want error", got)
	}
	overflow := &llmwire.APIError{StatusCode: 413}
	if got := classifyCallError(context.Background(), overflow); got != OutcomeTooLarge {
		t.Errorf("a 413 = %v, want too_large", got)
	}
}

// A rate limit is its own outcome, whether a 429 or an error frame inside an
// open stream (status 0, which llmwire files as ErrUpstream: only the code
// tells it apart). An overflow stays too_large.
func TestRateLimitIsItsOwnOutcome(t *testing.T) {
	var status429 error = &llmwire.RateLimitError{APIError: &llmwire.APIError{StatusCode: 429, Class: llmwire.ErrRateLimited}}
	if got := classifyCallError(context.Background(), status429); got != OutcomeRateLimited {
		t.Errorf("a 429 = %v, want rate_limited", got)
	}
	wrapped := fmt.Errorf("chat: %w", status429)
	if got := classifyCallError(context.Background(), wrapped); got != OutcomeRateLimited {
		t.Errorf("a wrapped 429 = %v, want rate_limited", got)
	}
	frame := &llmwire.APIError{Code: "rate_limit_exceeded", Class: llmwire.ErrUpstream, Message: "slow down"}
	if got := classifyCallError(context.Background(), frame); got != OutcomeRateLimited {
		t.Errorf("an in-stream rate limit = %v, want rate_limited", got)
	}
	overflow := &llmwire.APIError{Code: "context_length_exceeded", Message: "too long"}
	if got := classifyCallError(context.Background(), overflow); got != OutcomeTooLarge {
		t.Errorf("an in-stream overflow = %v, want too_large", got)
	}
	// A LiteLLM budget cap is a 429 too, but never a rate limit: it must
	// never ignore a PR.
	var budget error = &llmwire.RateLimitError{APIError: &llmwire.APIError{StatusCode: 429, Class: llmwire.ErrRateLimited,
		Type: "budget_exceeded", Message: "Budget has been exceeded! Current cost: 12.5, Max budget: 10.0"}}
	if got := classifyCallError(context.Background(), budget); got != OutcomeError {
		t.Errorf("a budget 429 = %v, want error", got)
	}
	// The LiteLLM proxy's in-band frame, and its budget variant.
	proxy := &llmwire.APIError{Code: "429", Type: "throttling_error", Class: llmwire.ErrUpstream, Message: "rate limit reached"}
	if got := classifyCallError(context.Background(), proxy); got != OutcomeRateLimited {
		t.Errorf("an in-stream LiteLLM throttling frame = %v, want rate_limited", got)
	}
	byType := &llmwire.APIError{Type: "throttling_error", Class: llmwire.ErrUpstream}
	if got := classifyCallError(context.Background(), byType); got != OutcomeRateLimited {
		t.Errorf("an in-stream throttling_error = %v, want rate_limited", got)
	}
	proxyBudget := &llmwire.APIError{Code: "429", Type: "budget_exceeded", Class: llmwire.ErrUpstream,
		Message: "Budget has been exceeded"}
	if got := classifyCallError(context.Background(), proxyBudget); got != OutcomeError {
		t.Errorf("an in-stream budget frame = %v, want error", got)
	}
	// Code "429" on a real status is not the in-band spelling.
	status500 := &llmwire.APIError{StatusCode: 500, Code: "429", Class: llmwire.ErrUpstream}
	if got := classifyCallError(context.Background(), status500); got != OutcomeError {
		t.Errorf("a 500 with code 429 = %v, want error", got)
	}
	byMessage := &llmwire.APIError{StatusCode: 429, Class: llmwire.ErrRateLimited, Message: "BUDGET has been exceeded"}
	if got := classifyCallError(context.Background(), byMessage); got != OutcomeError {
		t.Errorf("a 429 naming the budget = %v, want error", got)
	}
	if got := OutcomeRateLimited.String(); got != "rate_limited" {
		t.Errorf("String = %q, want rate_limited", got)
	}
	// Appended: the values before it keep their meaning.
	if OutcomeRateLimited <= OutcomeError {
		t.Error("OutcomeRateLimited must come after OutcomeError")
	}
}

// The wire contract accepts an integral float and refuses a fractional one.
func TestCoerceIntAcceptsIntegralFloat(t *testing.T) {
	cases := []struct {
		raw  string
		want int
		ok   bool
	}{
		{`5`, 5, true},
		{`"5"`, 5, true},
		{`5.0`, 5, true},
		{`5.5`, 0, false},
		{`"abc"`, 0, false},
		// null is refused: Go would unmarshal it into an int as 0, but a
		// required field holding null is invalid, not 0.
		{`null`, 0, false},
		// The wire contract coerces a bool too: line=true yields a finding
		// with line 1.
		{`true`, 1, true},
		{`false`, 0, true},
		{`-3.0`, -3, true},
	}
	for _, tc := range cases {
		got, ok := coerceInt(json.RawMessage(tc.raw))
		if ok != tc.ok || (ok && got != tc.want) {
			t.Errorf("coerceInt(%s) = (%d, %v), want (%d, %v)", tc.raw, got, ok, tc.want, tc.ok)
		}
	}
}

// confidence is a REQUIRED field in the response schema, so a model emitting
// it as 95.0 would otherwise drop every finding in the batch and report a
// silently empty review.
func TestIntegralFloatConfidenceKeepsTheFinding(t *testing.T) {
	got := ParseReview(`{"findings":[{"file":"a.py","line":1,"severity":"issue","comment":"c","confidence":95.0}]}`)
	if len(got.Findings) != 1 {
		t.Fatalf("got %d findings, want 1: an integral float confidence must not drop it", len(got.Findings))
	}
	if got.Findings[0].Confidence == nil || *got.Findings[0].Confidence != 95 {
		t.Errorf("Confidence = %v, want 95", got.Findings[0].Confidence)
	}
}

func TestIntegralFloatLineKeepsTheFinding(t *testing.T) {
	got := ParseReview(`{"findings":[{"file":"a.py","line":5.0,"severity":"issue","comment":"c"}]}`)
	if len(got.Findings) != 1 {
		t.Fatalf("got %d findings, want 1", len(got.Findings))
	}
	if got.Findings[0].Line != 5 {
		t.Errorf("Line = %d, want 5", got.Findings[0].Line)
	}
}

// A fractional line would move the finding, so it is refused.
func TestFractionalLineDropsTheFinding(t *testing.T) {
	got := ParseReview(`{"findings":[{"file":"a.py","line":5.5,"severity":"issue","comment":"c"}]}`)
	if len(got.Findings) != 0 {
		t.Errorf("got %+v, want the finding dropped", got.Findings)
	}
}
