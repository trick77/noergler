package riptide

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"io"
	"log/slog"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"

	"github.com/trick77/noergler/internal/forward"
)

type fake struct {
	srv    *httptest.Server
	calls  int
	paths  []string
	header http.Header
	body   map[string]any
}

func newFake(t *testing.T, handler func(w http.ResponseWriter, r *http.Request)) (*fake, *Emitter) {
	t.Helper()
	f := &fake{}
	f.srv = httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		f.calls++
		f.paths = append(f.paths, r.URL.Path)
		f.header = r.Header.Clone()
		if raw, _ := io.ReadAll(r.Body); len(raw) > 0 {
			_ = json.Unmarshal(raw, &f.body)
		}
		handler(w, r)
	}))
	t.Cleanup(f.srv.Close)
	return f, New(f.srv.URL, "t", slog.New(slog.DiscardHandler))
}

func reply(status int, body string) func(http.ResponseWriter, *http.Request) {
	return func(w http.ResponseWriter, _ *http.Request) {
		w.WriteHeader(status)
		_, _ = io.WriteString(w, body)
	}
}

// sampleRollup is the shared fixture the emit tests build on.
func sampleRollup() Rollup {
	cost := int64(12_300_000) // 0.0123 USD
	return Rollup{
		Outcome:               "merged",
		PRKey:                 "PROJ/repo#1",
		Repo:                  "org/repo",
		SourceCommitSHA:       "abc1234567890abc1234567890abc1234567890a",
		MergeCommitSHA:        "def4567890abc1234567890abc1234567890abcd",
		LinesAdded:            120,
		LinesRemoved:          30,
		FilesChanged:          5,
		TotalRuns:             2,
		TotalPromptTokens:     10,
		TotalCompletionTokens: 20,
		TotalElapsedMS:        1500,
		TotalFindingsCount:    2,
		TotalCostNanoUSD:      &cost,
		ModelsUsed:            []string{"gpt-4o"},
		FirstReviewAt:         time.Date(2026, 4, 29, 11, 0, 0, 0, time.UTC),
		ClosedAt:              time.Date(2026, 4, 29, 12, 0, 0, 0, time.UTC),
	}
}

// A team without riptide configured must make no calls at all.
func TestDisabledIsANoOp(t *testing.T) {
	e := New("", "", slog.New(slog.DiscardHandler))
	e.EmitPRCompleted(context.Background(), sampleRollup()) // must not panic
	team, err := e.VerifyAtStartup(context.Background())
	if team != "" || err != nil {
		t.Fatalf("VerifyAtStartup = (%q, %v), want empty", team, err)
	}
	if got := e.Status(); got != StatusOff {
		t.Errorf("disabled: %q, want off", got)
	}
}

// --- startup verification ----------------------------------------------------

// Status is OK only after riptide answered the ping with a team.
func TestVerifyAtStartupReturnsTeam(t *testing.T) {
	f, e := newFake(t, reply(200, `{"status":"ok","team":"checkout"}`))
	if got := e.Status(); got != StatusFailing {
		t.Errorf("before the ping: %q, want failing", got)
	}
	team, err := e.VerifyAtStartup(context.Background())
	if err != nil {
		t.Fatal(err)
	}
	if team != "checkout" || e.Status() != StatusOK {
		t.Errorf("team = %q status %q, want checkout ok", team, e.Status())
	}
	if f.paths[0] != pingPath {
		t.Errorf("path = %q, want %q", f.paths[0], pingPath)
	}
	if got := f.header.Get("Authorization"); got != "Bearer t" {
		t.Errorf("Authorization = %q", got)
	}
}

// A dead token must stop the team rather than silently lose weeks of data.
func TestVerifyAtStartup401IsFatal(t *testing.T) {
	_, e := newFake(t, reply(401, `{"detail":"bad token"}`))
	_, err := e.VerifyAtStartup(context.Background())
	if !errors.Is(err, ErrAuth) {
		t.Fatalf("err = %v, want ErrAuth", err)
	}
}

// Anything else is survivable: riptide being unhappy is not our problem, a
// redirect is a misconfigured URL, an unreadable body leaves the name unknown.
// A stale ok does not survive the failed ping: the ping sets the word.
func TestVerifyAtStartupOtherErrorsAreNotFatal(t *testing.T) {
	for _, h := range []func(http.ResponseWriter, *http.Request){
		reply(503, `nope`),
		reply(200, `not json`),
		func(w http.ResponseWriter, r *http.Request) {
			http.Redirect(w, r, "https://elsewhere.example.com/auth/ping", http.StatusFound)
		},
	} {
		_, e := newFake(t, h)
		e.set(StatusOK)
		team, err := e.VerifyAtStartup(context.Background())
		if err != nil || team != "" || e.Status() != StatusFailing {
			t.Errorf("got (%q, %v) status %q, want an empty team, no error, failing", team, err, e.Status())
		}
	}
}

// Each emit sets the status to its own outcome: a riptide that was down at
// startup turns ok with its first accepted rollup, and any lost rollup stops
// it reading ok.
func TestStatusFollowsEmits(t *testing.T) {
	code := 503
	_, e := newFake(t, func(w http.ResponseWriter, _ *http.Request) { w.WriteHeader(code) })
	_, _ = e.VerifyAtStartup(context.Background())
	for _, s := range []struct {
		code int
		want string
	}{{202, StatusOK}, {500, StatusFailing}, {401, StatusRejected}} {
		code = s.code
		e.EmitPRCompleted(context.Background(), Rollup{Outcome: "merged"})
		if got := e.Status(); got != s.want {
			t.Errorf("after a %d: %q, want %q", s.code, got, s.want)
		}
	}
}

// --- emitting ----------------------------------------------------------------

func TestEmitPostsTheExpectedBody(t *testing.T) {
	// 202 on purpose: any 2xx is success, not only 200.
	f, e := newFake(t, reply(202, ``))
	r := sampleRollup()
	r.ReviewerHandle = "noergler-svc"
	e.EmitPRCompleted(context.Background(), r)

	if f.paths[0] != emitPath {
		t.Fatalf("path = %q, want %q", f.paths[0], emitPath)
	}
	want := map[string]any{
		"event_type":              "pr_completed",
		"outcome":                 "merged",
		"pr_key":                  "PROJ/repo#1",
		"repo":                    "org/repo",
		"lines_added":             float64(120),
		"lines_removed":           float64(30),
		"files_changed":           float64(5),
		"total_runs":              float64(2),
		"total_prompt_tokens":     float64(10),
		"total_completion_tokens": float64(20),
		"total_elapsed_ms":        float64(1500),
		"total_findings_count":    float64(2),
		"first_review_at":         "2026-04-29T11:00:00Z",
		"closed_at":               "2026-04-29T12:00:00Z",
		// The handle and the account kind travel together.
		"reviewer_handle":       "noergler-svc",
		"reviewer_account_kind": "bot",
	}
	for k, v := range want {
		if f.body[k] != v {
			t.Errorf("%s = %#v, want %#v", k, f.body[k], v)
		}
	}
	// Cost crosses as a string so neither side rounds it through a float.
	if got := f.body["total_cost_usd"]; got != "0.0123" {
		t.Errorf("total_cost_usd = %#v, want the string \"0.0123\"", got)
	}
	if models, ok := f.body["models_used"].([]any); !ok || len(models) != 1 || models[0] != "gpt-4o" {
		t.Errorf("models_used = %#v", f.body["models_used"])
	}
}

// An unpriced rollup still ships: the outcome, diff size and token counts are
// worth having. The cost key is absent rather than zero.
func TestEmitOmitsCostWhenUnpriced(t *testing.T) {
	f, e := newFake(t, reply(202, ``))
	r := sampleRollup()
	r.TotalCostNanoUSD = nil
	e.EmitPRCompleted(context.Background(), r)

	if _, present := f.body["total_cost_usd"]; present {
		t.Errorf("total_cost_usd present with value %#v, want the key absent", f.body["total_cost_usd"])
	}
	if f.body["outcome"] != "merged" || f.body["total_runs"] != float64(2) {
		t.Errorf("the rest of the rollup must still ship: %v", f.body)
	}
}

// A taken rollup says so at Info: without the line a merge leaves no trace
// on noergler's side that riptide got it. A refused one keeps the wire's
// warning and no "taken", and is never retried.
func TestEmitLogsTakenRollup(t *testing.T) {
	for _, tc := range []struct {
		status int
		body   string
		want   string // "" = no rollup line at Info
	}{
		{202, ``, `msg="rollup taken" area=riptide pr_key=PROJ/repo#1 outcome=merged`},
		{202, `{"status":"deduped"}`, `msg="rollup answered" area=riptide pr_key=PROJ/repo#1 answer=deduped outcome=merged`},
		{500, ``, ""},
	} {
		f, _ := newFake(t, reply(tc.status, tc.body))
		var buf bytes.Buffer
		e := New(f.srv.URL, "t", slog.New(slog.NewTextHandler(&buf, nil)))
		e.EmitPRCompleted(context.Background(), sampleRollup())
		if f.calls != 1 {
			t.Errorf("status %d: made %d calls, want exactly 1 (never retried)", tc.status, f.calls)
		}
		logs := buf.String()
		if tc.want == "" {
			if strings.Contains(logs, "level=INFO msg=\"rollup") {
				t.Errorf("status %d: an Info rollup line on a miss:\n%s", tc.status, logs)
			}
			continue
		}
		if !strings.Contains(logs, tc.want) {
			t.Errorf("status %d %q: log lacks %q:\n%s", tc.status, tc.body, tc.want, logs)
		}
	}
}

// A rollup without a price names the models to price.
func TestEmitUnpricedNamesTheModels(t *testing.T) {
	f, _ := newFake(t, reply(202, ``))
	var buf bytes.Buffer
	r := sampleRollup()
	r.TotalCostNanoUSD = nil
	New(f.srv.URL, "t", slog.New(slog.NewTextHandler(&buf, nil))).EmitPRCompleted(context.Background(), r)
	if logs := buf.String(); !strings.Contains(logs, "level=WARN") || !strings.Contains(logs, "outcome=merged models_used=[gpt-4o]") {
		t.Errorf("no warning naming the unpriced models:\n%s", logs)
	}
}

// Redirects are not followed, so a 3xx lands here as a response. It has to count
// as a miss: a redirected endpoint would otherwise drop every rollup silently,
// and the claim taken before the POST means there is no second attempt.
func TestEmitTreatsRedirectAsAMiss(t *testing.T) {
	var logged bool
	f, _ := newFake(t, func(w http.ResponseWriter, r *http.Request) {
		http.Redirect(w, r, "https://elsewhere.example.com/webhooks/noergler", http.StatusMovedPermanently)
	})
	warn := slog.New(slog.NewTextHandler(io.Discard, &slog.HandlerOptions{
		Level: slog.LevelWarn,
		ReplaceAttr: func([]string, slog.Attr) slog.Attr {
			logged = true
			return slog.Attr{}
		},
	}))
	e := New(f.srv.URL, "t", warn)
	e.EmitPRCompleted(context.Background(), sampleRollup())

	if f.calls != 1 {
		t.Errorf("made %d calls, want 1 (the redirect must not be followed)", f.calls)
	}
	if !logged {
		t.Error("a redirected emit produced no warning; it would vanish silently")
	}
}

// --- formatting --------------------------------------------------------------

// Money is rendered as a plain decimal: no exponent ("1E-9" for a single
// nano-USD would be rejected by a strict parser) and no trailing zeros.
func TestFormatNanoUSD(t *testing.T) {
	tests := []struct {
		nano int64
		want string
	}{
		{1, "0.000000001"},
		{1_000_000_000, "1"},
		{1_234_567_890_123, "1234.567890123"},
		{2_500_000_000, "2.5"},
	}
	for _, tc := range tests {
		if got := forward.FormatNanoUSD(tc.nano); got != tc.want {
			t.Errorf("FormatNanoUSD(%d) = %q, want %q", tc.nano, got, tc.want)
		}
	}
}

func TestFormatTime(t *testing.T) {
	in := time.Date(2026, 4, 29, 14, 0, 0, 123456000, time.FixedZone("CEST", 2*60*60))
	if got, want := formatTime(in), "2026-04-29T12:00:00.123456Z"; got != want {
		t.Errorf("formatTime() = %q, want %q (UTC, microseconds)", got, want)
	}
}
