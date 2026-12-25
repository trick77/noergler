package api

import (
	"encoding/json"
	"net/http"
	"reflect"
	"strings"
	"testing"
	"time"

	"github.com/trick77/noergler/internal/store"
)

func n64(v int64) *int64 { return &v }

// tok is a PR link token, the PR page's and its runs' only key.
const tok = "AAAAAAAAAAAAAAAAAAAAAA"

const runPath = "/api/dashboard/prs/" + tok + "/runs/2"

// An unknown token, a malformed one, a run the PR does not have, a number
// in another spelling and an old /runs/{token} path are the same 404.
func TestRunDetailNotFound(t *testing.T) {
	h := newDashHarness(t)
	h.st.prToken, h.st.runN = "BBBBBBBBBBBBBBBBBBBBBB", 2
	for _, path := range []string{"/api/dashboard/prs/" + tok + "/runs/2", "/api/dashboard/prs/abc/runs/2",
		"/api/dashboard/prs/BBBBBBBBBBBBBBBBBBBBBB/runs/3", "/api/dashboard/prs/BBBBBBBBBBBBBBBBBBBBBB/runs/02",
		"/api/dashboard/runs/BBBBBBBBBBBBBBBBBBBBBB"} {
		w := h.get(t, path)
		if w.Code != http.StatusNotFound {
			t.Errorf("%s: status = %d, want 404", path, w.Code)
		}
	}
}

func TestRunDetailBody(t *testing.T) {
	h := newDashHarness(t)
	h.st.prToken, h.st.runN = tok, 2
	h.st.run = store.RunDetail{
		ID: 7, N: 2, Key: store.PRKey{Project: "PAY", Repo: "checkout", PRID: 1482}, TeamSlug: "platform",
		Kind: store.RunAuto, Outcome: "ok", ElapsedMS: n64(73100), CreatedAt: time.Unix(0, 0).UTC(),
		PRTitle: "Retry captures",
		Run: &store.RunFacts{ID: 3, Incremental: true, FromCommit: "9f8e7d6", ToCommit: "3c41a0b",
			ModelLabel: "gpt-5.5-medium", PromptTokens: 41210, CachedTokens: 28416, CompletionTokens: 2830,
			CostNanoUSD: n64(47_845_000), FindingsPosted: 1},
		Calls: []store.LLMCall{{Profile: "gpt-5.5-medium", Model: "gpt-5.5-2026-08-06",
			CacheReadTokens: n64(28416), CostNanoUSD: n64(47_845_000),
			CostCacheReadNanoUSD: n64(3_552_000), KeySpendNanoUSD: n64(812_400_000_000)}},
		Findings: []store.RunFinding{{Severity: "issue", FilePath: "retry.go", Line: 88,
			Headline: "Capture wird wiederholt", CommentText: "Die `Capture` in `RetryPolicy.run` ...",
			Suggestion: strp("idempotency key"), DisputeText: strp("ist gewollt"), CommentID: n64(555)}},
		Detail: &store.Pipeline{PRScope: &store.PRScope{Added: 400, Removed: 9, Files: 12}},
	}

	w := h.get(t, runPath)
	if w.Code != http.StatusOK {
		t.Fatalf("status = %d: %s", w.Code, w.Body.String())
	}
	var body map[string]any
	if err := json.Unmarshal(w.Body.Bytes(), &body); err != nil {
		t.Fatal(err)
	}
	if body["tag"] != "PAY/checkout#1482" || body["team_name"] != "Platform Engineering" ||
		body["title"] != "Retry captures" || body["n"] != float64(2) {
		t.Errorf("identity = %v / %v / %v / %v", body["tag"], body["team_name"], body["title"], body["n"])
	}
	// The run's cost at 3 decimals, as on every other dashboard figure.
	if body["cost_usd"] != "0.048" {
		t.Errorf("cost_usd = %v, want 0.048", body["cost_usd"])
	}
	call := body["call"].(map[string]any)
	// Lanes at 6 decimals: $0.004 would hide a cache read worth a tenth of
	// that.
	if call["cost_cache_read_usd"] != "0.003552" {
		t.Errorf("cache read lane = %v, want 0.003552", call["cost_cache_read_usd"])
	}
	// Absent is null, never zero.
	if call["cost_cache_write_usd"] != nil || call["cache_write_tokens"] != nil {
		t.Errorf("absent lanes = %v / %v, want null", call["cost_cache_write_usd"], call["cache_write_tokens"])
	}
	if call["key_spend_usd"] != "812.400" {
		t.Errorf("key spend = %v", call["key_spend_usd"])
	}
	// One round: the run's call is that round.
	if calls := body["calls"].([]any); len(calls) != 1 || !reflect.DeepEqual(calls[0], body["call"]) {
		t.Errorf("calls = %v, want the one call %v", calls, call)
	}
	if body["bitbucket_url"] != "https://bitbucket.example.com" {
		t.Errorf("bitbucket_url = %v", body["bitbucket_url"])
	}
	// The PR's history and total are the PR page's.
	if _, ok := body["pr"]; ok {
		t.Errorf("run body carries the PR part: %v", body["pr"])
	}
	// The whole PR's counts are the PR page's figure, not this run's.
	if strings.Contains(w.Body.String(), "pr_scope") {
		t.Errorf("run body carries the PR scope: %s", w.Body.String())
	}
	// The full text, code included: the page is reached only by its token.
	f := body["findings"].([]any)[0].(map[string]any)
	if f["comment"] != "Die `Capture` in `RetryPolicy.run` ..." || f["suggestion"] != "idempotency key" || f["dispute"] != "ist gewollt" {
		t.Errorf("finding = %v", f)
	}
	// The token leaves the server in the summary comment only: never in a
	// body, not even the page's own.
	if strings.Contains(w.Body.String(), tok) {
		t.Errorf("body carries the link token: %s", w.Body.String())
	}
	// The record the store handed over is not altered for the next reader.
	if h.st.run.Detail.PRScope == nil {
		t.Error("the handler cleared the store's record")
	}
}

// A review with tools made several gateway calls: "calls" lists them in
// round order, "call" is their total, described by the last one.
func TestRunDetailSumsTheRounds(t *testing.T) {
	h := newDashHarness(t)
	h.st.prToken, h.st.runN = tok, 2
	h.st.run = store.RunDetail{ID: 1, Outcome: "ok", Run: &store.RunFacts{ID: 1}, Calls: []store.LLMCall{
		{Profile: "p", Model: "m1", CallID: "c1", FinishReason: "tool_calls",
			InputTokens: n64(1000), OutputTokens: n64(50), CostNanoUSD: n64(10_400_000),
			CostInputNanoUSD: n64(400), HeadersMS: n64(10), TotalMS: n64(100),
			KeySpendNanoUSD: n64(1_000_000_000), Warnings: []string{"w1"}},
		{Profile: "p", Model: "m2", CallID: "c2", FinishReason: "stop",
			InputTokens: n64(3000), CacheReadTokens: n64(900), OutputTokens: n64(200), CostNanoUSD: n64(20_400_000),
			CostInputNanoUSD: n64(700), HeadersMS: n64(20), TotalMS: n64(300),
			KeySpendNanoUSD: n64(2_000_000_000), Warnings: []string{"w1", "w2"}},
	}}
	get := func() (map[string]any, []any) {
		t.Helper()
		var body map[string]any
		if err := json.Unmarshal(h.get(t, runPath).Body.Bytes(), &body); err != nil {
			t.Fatal(err)
		}
		return body["call"].(map[string]any), body["calls"].([]any)
	}
	call, calls := get()
	for k, want := range map[string]any{
		"input_tokens": 4000.0, "output_tokens": 250.0, "headers_ms": 30.0, "total_ms": 400.0,
		// Summed in nano-USD, then rounded: 0.010 + 0.020 would lose the rest.
		"cost_usd": "0.031", "cost_input_usd": "0.000001",
		// A lane one round has is that round's; one none has stays absent.
		"cache_read_tokens": 900.0, "cache_write_tokens": nil, "cost_output_usd": nil,
		"model": "m2", "call_id": "c2", "finish_reason": "stop", "key_spend_usd": "2.000",
	} {
		if call[k] != want {
			t.Errorf("call.%s = %v, want %v", k, call[k], want)
		}
	}
	if w := call["warnings"]; !reflect.DeepEqual(w, []any{"w1", "w2"}) {
		t.Errorf("warnings = %v, want each once", w)
	}
	if len(calls) != 2 || calls[0].(map[string]any)["call_id"] != "c1" || calls[1].(map[string]any)["call_id"] != "c2" ||
		calls[0].(map[string]any)["cost_usd"] != "0.010" {
		t.Errorf("calls = %v, want both rounds in order", calls)
	}

	// One unpriced round leaves the total unpriced, never a partial sum.
	h.st.run.Calls[0].CostNanoUSD = nil
	if call, _ = get(); call["cost_usd"] != nil || call["input_tokens"] != 4000.0 {
		t.Errorf("cost = %v, input = %v, want null and 4000", call["cost_usd"], call["input_tokens"])
	}
}

func strp(s string) *string { return &s }

// Never a secret on the page: a posted finding's text with a secret-like
// token is withheld, the author's dispute included, the rest still shown.
// The body is never cached.
func TestRunDetailWithholdsSecrets(t *testing.T) {
	h := newDashHarness(t)
	h.st.prToken, h.st.runN = tok, 2
	h.st.run = store.RunDetail{ID: 1, Outcome: "ok", Run: &store.RunFacts{ID: 1},
		Findings: []store.RunFinding{{Headline: "Key in config", CommentText: "the key leaks",
			DisputeText: strp("it is AKIAIOSFODNN7EXAMPLE, rotated")}}} // ship:allow-secret: fixture for the secret check
	w := h.get(t, runPath)
	if strings.Contains(w.Body.String(), "AKIA") || !strings.Contains(w.Body.String(), "the key leaks") {
		t.Errorf("body = %s", w.Body.String())
	}
	if w.Header().Get("Cache-Control") != "no-store" {
		t.Errorf("Cache-Control = %q, want no-store", w.Header().Get("Cache-Control"))
	}
}

// No gateway discount or margin (decided), and never a numeric run link.
func TestRunDetailCarriesNoMargin(t *testing.T) {
	h := newDashHarness(t)
	h.st.prToken, h.st.runN = tok, 2
	h.st.run = store.RunDetail{ID: 1, Outcome: "ok", Run: &store.RunFacts{ID: 1},
		Findings: []store.RunFinding{{Headline: "h"}}, Calls: []store.LLMCall{{Profile: "p"}}}
	body := h.get(t, runPath).Body.String()
	for _, banned := range []string{"margin", "discount", "original", "from_attempt"} {
		if strings.Contains(body, banned) {
			t.Errorf("body has %q: %s", banned, body)
		}
	}
}

// The detail record goes out as the review wrote it, under "detail".
func TestRunDetailPassesTheRecordThrough(t *testing.T) {
	h := newDashHarness(t)
	h.st.prToken, h.st.runN = tok, 2
	h.st.run = store.RunDetail{ID: 3, Outcome: "ok", Detail: &store.Pipeline{Stages: []store.StageTime{{Name: "diff", MS: 3}}}}
	var body map[string]any
	if err := json.Unmarshal(h.get(t, runPath).Body.Bytes(), &body); err != nil {
		t.Fatal(err)
	}
	stages := body["detail"].(map[string]any)["stages"].([]any)
	if len(stages) != 1 || stages[0].(map[string]any)["name"] != "diff" {
		t.Errorf("detail = %v", body["detail"])
	}
}

// An unparseable answer wrote no run, but was billed: the page shows the
// attempt's cost instead of nothing.
func TestRunDetailBilledWithoutRun(t *testing.T) {
	h := newDashHarness(t)
	h.st.prToken, h.st.runN = tok, 2
	h.st.run = store.RunDetail{ID: 2, Outcome: "unparseable", AttemptCostNanoUSD: n64(400_000_000)}
	var body map[string]any
	if err := json.Unmarshal(h.get(t, runPath).Body.Bytes(), &body); err != nil {
		t.Fatal(err)
	}
	if calls, ok := body["calls"].([]any); !ok || len(calls) != 0 {
		t.Errorf("calls = %v, want an empty list", body["calls"])
	}
	if body["cost_usd"] != "0.400" || body["run"] != nil || body["call"] != nil {
		t.Errorf("cost = %v, run = %v, call = %v", body["cost_usd"], body["run"], body["call"])
	}
}
