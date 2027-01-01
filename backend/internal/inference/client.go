package inference

import (
	"context"
	"errors"
	"fmt"
	"log/slog"
	"net/http"
	"os"
	"strings"
	"time"

	"github.com/trick77/toolkit/llmwire"

	"github.com/trick77/noergler/internal/config"
	"github.com/trick77/noergler/internal/httpstats"
)

// Client is one team's inference client.
//
// Safe for concurrent use: llmwire's Client guards its own state and wraps
// *http.Client. noergler does not serialize calls here: the transport does
// not need it. Serialization is deliberate but it is the review queue's
// policy (a single review worker), not this package's property.
type Client struct {
	wire   *llmwire.Client
	model  string
	effort string
	// vendor: Options.AllowVendor, the eval CLI's vendor route.
	vendor bool
	// fresh: Options.FreshAnswers.
	fresh bool
	// sent is the reasoning setting llmwire put on the wire for the startup
	// ping, which is the one every review sends too. Empty before Startup.
	sent string

	// tools is the profile's tool support, read at startup. A model without
	// it answers a mention in one plain call; it is never a startup fault.
	tools bool
	// noChoiceNone: the profile does not take tool_choice "none", which
	// llmwire refuses there, read at startup. A tool loop's final round then
	// goes out with "auto".
	noChoiceNone bool
	// vision is the profile's image input support, read at startup. A model
	// without it is sent no screenshots; never a startup fault.
	vision bool

	// timeout is the wall-clock cap armed on every call; the notices quote it.
	timeout time.Duration

	// window is the context window resolved at startup, 0 until Startup runs.
	// An explicit OPENAI_CONTEXT_WINDOW wins and is set here directly.
	window int
	// pingCost is what the startup ping cost, for the boot-time pricing line.
	pingCost CallCost
	// budget knobs, read from config once.
	headroom  int
	threshold int
	tail      float64

	// log emits the parser's diagnostics, which ParseReview returns as data
	// rather than logging itself. Never nil; New substitutes a discarding
	// logger.
	log *slog.Logger
}

// Options is what a team's client needs beyond its llmwire profile.
type Options struct {
	// Model is an llmwire profile id, never a gateway alias.
	Model string
	// ReasoningEffort is the operator's reasoning level for every call. Empty
	// means the model's balanced level. A set level is checked against the
	// profile's levels by Startup, before any request.
	ReasoningEffort string
	// Registry holds the profiles. Nil means llmwire's built-in one; tests
	// pass llmwiretest's.
	Registry *llmwire.Registry
	// APIKey is the team's key, answered to llmwire through Lookup rather than
	// Config.APIKey: FromEnv refuses a key set directly on a gateway-routed
	// model.
	APIKey string
	// ContextWindow overrides the gateway's figure. 0 means resolve it.
	ContextWindow int
	// CallTimeout is the hard wall-clock cap on one call. noergler imposes
	// it; the model is unaware of any deadline. 0 means
	// config.DefaultCallTimeout.
	CallTimeout time.Duration

	HeadroomTokens int
	Threshold      int
	Tail           float64

	Logger *slog.Logger
	// Env is where llmwire reads its settings. Nil means the process
	// environment; tests pass a map.
	Env func(string) (string, bool)
	// AllowVendor lets a profile not routed through the gateway go to its
	// vendor's host with that vendor's key. The eval CLI's vendor route
	// only: serve never sets it, a team is gateway-only (Startup).
	AllowVendor bool
	// FreshAnswers asks LiteLLM to skip its response cache on every call. An
	// eval repeats one prompt to see the model vary; a cached answer is the
	// earlier run again. LiteLLM's own field: never for another host.
	FreshAnswers bool
}

// New builds a team's client.
//
// Config.BaseURL is deliberately left empty. FromEnv short-circuits when it is
// set, skipping gateway routing entirely, which would send a profile missing
// from LLMWIRE_LITELLM_MODELS to its vendor's host with whatever key is around.
// Leaving it empty makes that case an error instead.
func New(opt Options) (*Client, error) {
	if strings.TrimSpace(opt.Model) == "" {
		return nil, fmt.Errorf("inference: model is required")
	}

	env := opt.Env
	if env == nil {
		env = os.LookupEnv
	}

	// The parser's diagnostics are logged from Review, which may run before a
	// caller has set a logger in tests. Discard rather than panic: a missing
	// log line must not take a review down.
	log := opt.Logger
	if log == nil {
		log = slog.New(slog.DiscardHandler)
	}

	timeout := opt.CallTimeout
	if timeout <= 0 {
		timeout = config.DefaultCallTimeout
	}

	c := &Client{
		model:     opt.Model,
		effort:    opt.ReasoningEffort,
		timeout:   timeout,
		window:    opt.ContextWindow,
		headroom:  opt.HeadroomTokens,
		threshold: opt.Threshold,
		tail:      opt.Tail,
		log:       log,
		vendor:    opt.AllowVendor,
		fresh:     opt.FreshAnswers,
	}

	wire, err := llmwire.FromEnv(opt.Model, llmwire.Config{
		CallTimeout:   timeout,
		HeaderTimeout: HeaderTimeout,
		IdleTimeout:   IdleTimeout,
		Logger:        opt.Logger,
		Lookup:        teamLookup(opt.APIKey, env),
		HTTPClient:    countingClient(timeout),
		Registry:      opt.Registry,
		// APIKey stays empty: the team's key is answered through Lookup.
	})
	if err != nil {
		return nil, fmt.Errorf("inference: build client for %s: %w", opt.Model, err)
	}
	c.wire = wire
	return c, nil
}

// countingClient is llmwire's own default client with the transport wrapped so
// inference requests reach the per-review HTTP totals. Without it the totals
// line reported inference=0 on every review while the call plainly happened,
// because bitbucket and jira are the only wrapped transports.
//
// Supplying an HTTPClient means llmwire skips building its own, so the tuned
// pieces are reproduced here: the stdlib default is cloned (keeping proxy
// support, dial timeouts and pooling) and ResponseHeaderTimeout is set LONGER
// than llmwire's header bound so llmwire's guard still reports the timeout
// under its own named bound rather than the transport's generic one.
//
// That bound is the larger of two: a stream arms llmwire's header guard with
// HeaderTimeout, the non-streaming routes on the same client (the model
// listing) with the call cap. A backstop under a guard once won the race (90s
// against a 300s guard), and every slow review failed with net/http's generic
// "timeout awaiting response headers" instead of ErrNoResponseHeaders.
func countingClient(timeout time.Duration) *http.Client {
	tr := http.DefaultTransport.(*http.Transport).Clone()
	tr.ResponseHeaderTimeout = max(HeaderTimeout, timeout) + headerBackstopHeadroom
	return &http.Client{Transport: httpstats.Transport("inference", tr)}
}

// HeaderTimeout bounds the wait for a stream's headers: a host may open the
// stream only once the model has a first token, which a long prompt and
// hidden reasoning put minutes off. IdleTimeout bounds a started stream's
// silence, reasoning deltas re-arming it, so a stalled stream ends there,
// not at the call cap. The gateway gives up on a silent connection at 300 s;
// both sit under it, so llmwire's named bound fires first: at 300 s the
// gateway's cut won the race, read as a broken stream (an error, no notice)
// instead of a timeout. llmwire's 60s and 90s defaults cut a reasoning model
// before its first token (evals: "stream idle for 1m30s").
const (
	HeaderTimeout = 4*time.Minute + 30*time.Second
	IdleTimeout   = 4*time.Minute + 30*time.Second
)

// TimeoutOf is the bound behind a timed-out call, for the notice and the log
// line that quote it: the header or idle bound when one of those fired, the
// call cap otherwise. The cap is asked first: a cap shorter than
// HeaderTimeout that fires while the headers are still awaited carries both
// ErrCallCap and ErrNoResponseHeaders (llmwire v0.3.5), and the cap is what
// stopped the call.
func (c *Client) TimeoutOf(err error) time.Duration {
	switch {
	case errors.Is(err, llmwire.ErrCallCap):
		return c.timeout
	case errors.Is(err, llmwire.ErrStreamIdle):
		return IdleTimeout
	case errors.Is(err, llmwire.ErrNoResponseHeaders):
		return HeaderTimeout
	}
	return c.timeout
}

// chat is every gateway call: one ChatStream, read to its end, the answer
// assembled into the response shape the callers read. Streamed because the
// gateway cuts a call that sends no byte for 300 s, and a call without
// streaming sends nothing until the whole answer is written (2026-11-06,
// as Almanach since its #91).
//
// The response comes back with the error too, nil only when the stream never
// opened: a stream cut after its usage arrived was paid for (see paid). The
// model stays empty: a stream names none of its own, and llm_calls.model is
// what answered, never the profile asked for; the deployment is in Gateway.
func (c *Client) chat(ctx context.Context, req llmwire.ChatRequest) (*llmwire.ChatResponse, []llmwire.Warning, error) {
	if c.fresh {
		req.ExtraBody = map[string]any{"cache": map[string]any{"no-cache": true}}
	}
	stream, warnings, err := c.wire.ChatStream(ctx, req)
	if err != nil {
		return nil, warnings, err
	}
	defer func() { _ = stream.Close() }()
	res, err := stream.Collect(nil)
	resp := &llmwire.ChatResponse{
		Content: res.Content, Reasoning: res.Reasoning, ToolCalls: res.ToolCalls,
		FinishReason: res.FinishReason, Usage: res.Usage,
		Timing: res.Timing, Gateway: res.Gateway, ReasoningSent: res.ReasoningSent,
		ResponseItems: res.ResponseItems,
	}
	return resp, stream.Warnings(), err
}

// paid is the cost of a failed call, Answered only when the stream got as
// far as its usage: then the call was billed and is recorded like an answer,
// otherwise nothing was reported and the zero CallCost says so.
func paid(resp *llmwire.ChatResponse, warnings []llmwire.Warning) CallCost {
	if resp == nil {
		return CallCost{}
	}
	if n, ok := resp.Usage.Total(); !ok || n == 0 {
		return CallCost{}
	}
	return costOf(resp, warnings)
}

// costOf is an answered call's cost with llmwire's warnings on it, the one
// place that pairs them: an unpriced call's row then says why.
func costOf(resp *llmwire.ChatResponse, warnings []llmwire.Warning) CallCost {
	out := CostFrom(resp)
	out.Warnings = WarningLines(warnings)
	return out
}

// CallTimeout is the wall-clock cap armed on every call of this client, as
// configured or config.DefaultCallTimeout. A notice quotes TimeoutOf, which
// is this unless a stream's header or idle bound fired first.
func (c *Client) CallTimeout() time.Duration { return c.timeout }

// headerBackstopHeadroom mirrors llmwire's unexported constant of the same
// name. It is the margin that keeps llmwire's header guard ahead of the
// transport's backstop; see countingClient.
//
// llmwire computes the backstop from its RESOLVED HeaderTimeout, which for a
// stream is the HeaderTimeout this Config sets.
const headerBackstopHeadroom = 30 * time.Second

// teamLookup answers the gateway's key variable with this team's key and
// delegates everything else, so per-team keys need no llmwire change.
func teamLookup(apiKey string, env func(string) (string, bool)) func(string) (string, bool) {
	return func(name string) (string, bool) {
		if name == gatewayAPIKeyEnv && apiKey != "" {
			return apiKey, true
		}
		return env(name)
	}
}

// gatewayAPIKeyEnv is the variable llmwire reads a gateway-routed model's key
// from. Each team answers it with its own TEAM_<SLUG>_OPENAI_API_KEY.
//
//nolint:gosec // G101: the name of an env var, not a key
const gatewayAPIKeyEnv = "LLMWIRE_LITELLM_API_KEY"

// Model is the llmwire profile id this client was built for.
func (c *Client) Model() string { return c.model }

// Label is the model string a reader sees: the profile id with the reasoning
// setting appended. It is what the summary footnote shows and what a run row
// stores.
//
// Not Model(): that one names the profile llmwire routes on, and the reasoning
// setting is part of what produced a review, so a run recorded without it
// cannot be told apart from the same model at another level. After Startup it
// is what llmwire actually sent, so an unset level still records the one the
// model's balanced default resolved to. The profile id rather than the gateway
// alias is deliberate: the alias is the operator's private naming and has no
// business in a PR comment.
func (c *Client) Label() string { return config.ModelLabel(c.model, c.Effort()) }

// Effort is the reasoning setting Label carries: what llmwire sent, once
// Startup has run.
func (c *Client) Effort() string {
	if c.sent != "" {
		return c.sent
	}
	return c.effort
}

// reasoning is the reasoning request every call carries. Code review is
// analysis a reader keeps, so the default is the model's balanced level,
// never the minimal one: on some models that is thinking switched off.
func (c *Client) reasoning() llmwire.ReasoningRequest {
	if c.effort == "" {
		return llmwire.ReasoningBalanced()
	}
	return llmwire.ReasoningEffort(c.effort)
}

// ContextWindow is the resolved window in tokens, 0 before Startup.
func (c *Client) ContextWindow() int { return c.window }

// Ready reports whether Startup has resolved a context window.
//
// Worth checking before InputTokenBudget in any path that could run before
// Startup: an unresolved window is 0, and the curve floors at 2000 rather than
// failing, which would silently compress every PR to nothing.
func (c *Client) Ready() bool { return c.window > 0 }

// InputTokenBudget is the usable input budget: the diminishing-trust curve
// applied to the context window. Governs diff COMPRESSION and prompt hygiene,
// deciding how much goes into the prompt.
//
// It is not the fit ceiling: see FitCeiling, which is larger. Compressing to
// this budget and then refusing anything above it would skip PRs the model can
// hold.
//
// Meaningless until Startup has run, since an unresolved window yields the
// floor. Every caller runs after Startup, which resolves the window or
// disables the team; Ready reports the difference.
func (c *Client) InputTokenBudget() int {
	return UsableContextBudget(c.window, c.headroom, c.threshold, c.tail)
}

// TrustThreshold is the configured trust.threshold in tokens: where the
// budget curve starts to distrust the window, and above which a prompt
// that hits the rate limit counts toward ignoring the PR.
func (c *Client) TrustThreshold() int { return c.threshold }

// FitCeiling is the most the assembled prompt may occupy: the whole context
// window less the reply reserve.
//
// Distinct from InputTokenBudget on purpose. The budget is what compression
// aims at; the ceiling is what actually will not fit. With a 1M window and the
// default knobs the budget is 628k and the ceiling 936k, so a prompt that
// compression filled plus the cumulative diff and the posted findings can
// exceed the budget and still be reviewable.
func (c *Client) FitCeiling() int {
	return c.window - OutputTokenReserve
}

// tooLarge is the pre-flight every call makes: a prompt over the fit ceiling
// is refused before anything is spent. Against the ceiling, not the
// compression budget: the budget is what compression aims at, the ceiling is
// what will not fit. Needs a resolved window, or the unresolved 0 would
// reject everything. Nil when the prompt fits.
func (c *Client) tooLarge(promptTokens int) *TooLargeError {
	if promptTokens <= 0 || !c.Ready() {
		return nil
	}
	if ceiling := c.FitCeiling(); promptTokens > ceiling {
		return &TooLargeError{PromptTokens: promptTokens, Ceiling: ceiling}
	}
	return nil
}
