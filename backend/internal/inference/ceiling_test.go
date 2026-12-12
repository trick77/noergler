package inference

import (
	"context"
	"encoding/json"
	"errors"
	"testing"

	"github.com/trick77/toolkit/llmwire"
)

// The fit ceiling is the window less the reply reserve (OutputTokenReserve),
// not the compression budget: a prompt between the two is reviewed, not
// skipped. Compression legitimately produces such prompts (budget 628k,
// ceiling 936k on a 1M window); the wrong ceiling silently lost them.
func TestPromptBetweenBudgetAndCeilingIsReviewed(t *testing.T) {
	f := &fakeGateway{chatBody: chatBody(`{"overview": "ok"}`)}
	c := reviewClient(t, f)

	if got, want := c.FitCeiling(), 1_000_000-OutputTokenReserve; got != want {
		t.Errorf("FitCeiling = %d, want %d", got, want)
	}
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
	frame := &llmwire.APIError{Code: "rate_limit_exceeded", Class: llmwire.ErrUpstream, Message: "slow down"}
	if got := classifyCallError(context.Background(), frame); got != OutcomeRateLimited {
		t.Errorf("an in-stream rate limit = %v, want rate_limited", got)
	}
	// An overflow inside an open stream (status 0) is the same too-large as
	// a 400, not a gateway fault.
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
	proxyBudget := &llmwire.APIError{Code: "429", Type: "budget_exceeded", Class: llmwire.ErrUpstream,
		Message: "Budget has been exceeded"}
	if got := classifyCallError(context.Background(), proxyBudget); got != OutcomeError {
		t.Errorf("an in-stream budget frame = %v, want error", got)
	}
}

// The wire contract accepts an integral float and refuses a fractional one
// (it would move the finding).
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
