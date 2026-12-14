package api

import (
	"bytes"
	"cmp"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"log/slog"
	"net/http"
	"net/http/httptest"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/trick77/noergler/internal/almanach"
	"github.com/trick77/noergler/internal/config"
	"github.com/trick77/noergler/internal/forward"
	"github.com/trick77/noergler/internal/httpapi"
	"github.com/trick77/noergler/internal/inference"
	"github.com/trick77/noergler/internal/queue"
	"github.com/trick77/noergler/internal/riptide"
	"github.com/trick77/noergler/internal/store"
	"github.com/trick77/noergler/internal/teams"
	"github.com/trick77/noergler/web"
	"github.com/trick77/ship/kit/logging"
	"github.com/trick77/toolkit/llmwire"
	"github.com/trick77/toolkit/llmwire/llmwiretest"
)

type fakeDashQueue struct{ snap queue.Snapshot }

func (f *fakeDashQueue) Snapshot() queue.Snapshot { return f.snap }

type fakeDashStore struct {
	attempts  []store.AttemptRow
	breakdown []store.OutcomeCount
	totals    store.Totals
	reviewed  int
	seen      int
	// dailySince and attemptsSince record where the daily reads started.
	dailySince    *time.Time
	attemptsSince *time.Time
	byTeam        []store.TeamTotals
	fixCounts     []store.FixCount
	acts          []store.ActivityCount
	outcomes      []store.FindingOutcomeCount
	daily         []store.Bucket
	dailyAtt      []store.AttemptBucket
	activity      []store.TeamActivity
	// ignored is the per-team count of notes Almanach ignored; ignoredSince
	// records the window the handler asked for.
	// ignoredErr fails the count read alone; ignoredReads counts the reads.
	ignored      map[string]int
	ignoredSince time.Time
	ignoredErr   error
	ignoredReads int
	// page and run are served for prToken (run for runN only); any other
	// token or number is "not found".
	page    store.PRPage
	run     store.RunDetail
	prToken string
	runN    int
	prCost  *int64
	// prCostErr fails only the PR total, after the detail read worked.
	prCostErr error
	// calls are the PR's reply and question calls.
	calls []store.CommentCall

	// prevTotals and prev* are the previous window's; prevSince and
	// prevUntil record what the handler asked for.
	prevTotals             store.Totals
	prevReviewed, prevSeen int
	prevSince, prevUntil   time.Time
	// first is the instance's first row; nil, never ran.
	first *time.Time

	// scanSummary and scanDays are the security scan reads; scanErr fails
	// both alone. scanSince and scanDayReads/scanDayLimit record the asks.
	scanSummary  map[string]store.ScanSummary
	scanDays     map[string][]store.ScanDayRow
	scanErr      error
	scanSince    time.Time
	scanDayReads int
	scanDayLimit int
	// scanCost is the scan ledger's daily cost; scanCostSince records the ask.
	scanCost      []store.ScanCostBucket
	scanCostSince *time.Time

	err error
	// lastTeam, lastOutcome and lastLimit record what the handler asked for.
	lastTeam    string
	lastOutcome store.AttemptFilter
	lastLimit   int
}

func (f *fakeDashStore) RecentAttempts(_ context.Context, team string, outcome store.AttemptFilter, limit int) ([]store.AttemptRow, error) {
	f.lastTeam, f.lastOutcome, f.lastLimit = team, outcome, limit
	return f.attempts, f.err
}
func (f *fakeDashStore) PRPage(_ context.Context, token string) (store.PRPage, bool, error) {
	if f.err != nil {
		return store.PRPage{}, false, f.err
	}
	return f.page, token == f.prToken, nil
}
func (f *fakeDashStore) PRRun(_ context.Context, token string, n int) (store.RunDetail, bool, error) {
	if f.err != nil {
		return store.RunDetail{}, false, f.err
	}
	return f.run, token == f.prToken && n == f.runN, nil
}
func (f *fakeDashStore) PRCost(context.Context, store.PRKey) (*int64, error) {
	if f.prCostErr != nil {
		return nil, f.prCostErr
	}
	return f.prCost, f.err
}
func (f *fakeDashStore) PRCommentCalls(context.Context, store.PRKey) ([]store.CommentCall, bool, error) {
	return f.calls, false, f.err
}
func (f *fakeDashStore) OutcomeBreakdown(context.Context, time.Time) ([]store.OutcomeCount, error) {
	return f.breakdown, f.err
}
func (f *fakeDashStore) FixCountsSince(context.Context, time.Time) ([]store.FixCount, error) {
	return f.fixCounts, f.err
}
func (f *fakeDashStore) ActivitySince(context.Context, time.Time) ([]store.ActivityCount, error) {
	return f.acts, f.err
}
func (f *fakeDashStore) FindingOutcomesSince(context.Context, time.Time) ([]store.FindingOutcomeCount, error) {
	return f.outcomes, f.err
}
func (f *fakeDashStore) TotalsSince(context.Context, time.Time) (store.Totals, error) {
	return f.totals, f.err
}
func (f *fakeDashStore) PRCountsSince(context.Context, time.Time) (int, int, error) {
	return f.reviewed, f.seen, f.err
}
func (f *fakeDashStore) TotalsBetween(_ context.Context, since, until time.Time) (store.Totals, error) {
	f.prevSince, f.prevUntil = since, until
	return f.prevTotals, f.err
}
func (f *fakeDashStore) PRCountsBetween(context.Context, time.Time, time.Time) (int, int, error) {
	return f.prevReviewed, f.prevSeen, f.err
}
func (f *fakeDashStore) FirstActivity(context.Context) (*time.Time, error) {
	return f.first, f.err
}
func (f *fakeDashStore) TotalsByTeam(context.Context, time.Time) ([]store.TeamTotals, error) {
	return f.byTeam, f.err
}
func (f *fakeDashStore) DailyByTeam(_ context.Context, since time.Time) ([]store.Bucket, error) {
	f.dailySince = &since
	return f.daily, f.err
}
func (f *fakeDashStore) DailyAttempts(_ context.Context, since time.Time) ([]store.AttemptBucket, error) {
	f.attemptsSince = &since
	return f.dailyAtt, f.err
}
func (f *fakeDashStore) ActivityByTeam(context.Context) ([]store.TeamActivity, error) {
	return f.activity, f.err
}
func (f *fakeDashStore) AlmanachIgnoredByTeam(_ context.Context, since time.Time) (map[string]int, error) {
	f.ignoredSince = since
	f.ignoredReads++
	if f.ignoredErr != nil {
		return nil, f.ignoredErr
	}
	return f.ignored, f.err
}

func (f *fakeDashStore) ScanSummaryByTeam(_ context.Context, since time.Time) (map[string]store.ScanSummary, error) {
	f.scanSince = since
	if err := cmp.Or(f.scanErr, f.err); err != nil {
		return nil, err
	}
	return f.scanSummary, nil
}
func (f *fakeDashStore) RecentScanDays(_ context.Context, team string, limit int) ([]store.ScanDayRow, error) {
	f.scanDayReads++
	f.scanDayLimit = limit
	if err := cmp.Or(f.scanErr, f.err); err != nil {
		return nil, err
	}
	return f.scanDays[team], nil
}
func (f *fakeDashStore) DailyScanCost(_ context.Context, since time.Time) ([]store.ScanCostBucket, error) {
	f.scanCostSince = &since
	return f.scanCost, f.err
}

type dashHarness struct {
	srv *httpapi.Server
	q   *fakeDashQueue
	st  *fakeDashStore
	llm *inference.Client
	rt  *teams.Runtime
}

// newDashLLM builds a team client that is never started: the roster reads its
// label, which needs no gateway.
func newDashLLM(t *testing.T) *inference.Client {
	t.Helper()
	reg, err := llmwire.NewRegistry([]byte(strings.Replace(string(llmwiretest.Profiles()),
		"providers:\n", "providers:\n  litellm: {}\n", 1)))
	if err != nil {
		t.Fatal(err)
	}
	env := map[string]string{
		"LLMWIRE_LITELLM_MODELS":   llmwiretest.ChatModel + "=gateway-alias",
		"LLMWIRE_LITELLM_BASE_URL": "https://gateway.invalid",
	}
	c, err := inference.New(inference.Options{
		Model: llmwiretest.ChatModel, Registry: reg, APIKey: "k",
		Logger: slog.New(slog.DiscardHandler),
		Env: func(n string) (string, bool) {
			v, ok := env[n]
			return v, ok
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	return c
}

func newDashHarness(t *testing.T) *dashHarness {
	t.Helper()
	team := &config.Team{
		Slug:     "platform",
		Name:     "Platform Engineering",
		Projects: []config.ProjectScope{{Key: "INF"}, {Key: "SHARED", Repos: []string{"lib"}}},
	}
	team.Review.ExcludeRepos = []string{"*-infra"}
	team.Review.ExcludeSourceBranches = []string{"dependabot/*"}
	team.Review.IgnoreAuthors = []string{"renovate"}
	llm := newDashLLM(t)
	rt := teams.NewRuntime(team, &fakeReviewer{}, llm, nil)

	var buf bytes.Buffer
	log := slog.New(logging.NewSplunkHandler(&buf, slog.LevelDebug, "noergler", "test"))
	reg := teams.NewRegistry(
		map[string]*teams.Runtime{"platform": rt},
		map[string]string{"mobile": "TEAM_MOBILE_OPENAI_API_KEY is unset"},
		log,
	).WithNames(map[string]string{"mobile": "Mobile Apps"})
	q := &fakeDashQueue{}
	st := &fakeDashStore{}
	srv := httpapi.New(reg.Status, log)
	Register(srv, Deps{
		Teams: reg, Queue: &fakeQueue{}, Log: log,
		BitbucketURL: "https://bitbucket.example.com",
		Dashboard:    q, DashboardStore: st,
	})
	return &dashHarness{srv: srv, q: q, st: st, llm: llm, rt: rt}
}

func (h *dashHarness) get(t *testing.T, path string) *httptest.ResponseRecorder {
	t.Helper()
	w := httptest.NewRecorder()
	h.srv.Handler().ServeHTTP(w, httptest.NewRequest(http.MethodGet, path, nil))
	return w
}

// probe GETs a probe path as a direct local caller: kit's probes answer no
// one else.
func (h *dashHarness) probe(t *testing.T, path string) *httptest.ResponseRecorder {
	t.Helper()
	w := httptest.NewRecorder()
	req := httptest.NewRequest(http.MethodGet, path, nil)
	req.RemoteAddr = "127.0.0.1:40000"
	h.srv.Handler().ServeHTTP(w, req)
	return w
}

// The dashboard is unauthenticated, so anything it serves is public. A
// disable reason can name an env var, which is why /readyz withholds them
// and why this must too.
func TestDashboardNeverServesADisableReason(t *testing.T) {
	h := newDashHarness(t)

	for _, path := range []string{"/api/dashboard/live", "/api/dashboard/teams"} {
		body := h.get(t, path).Body.String()
		if strings.Contains(body, "TEAM_MOBILE_OPENAI_API_KEY") {
			t.Errorf("%s leaked the disable reason: %s", path, body)
		}
		// Live lists only enabled teams that have run; the roster is where
		// a disabled team must still show up.
		if path == "/api/dashboard/teams" && !strings.Contains(body, "mobile") {
			t.Errorf("%s must still list the disabled team, got %s", path, body)
		}
	}
}

// The pool is six slots wide by default, not one. A panel that showed a
// single in-flight row would misreport what the instance is doing.
func TestLiveReportsThePoolAndBothLists(t *testing.T) {
	h := newDashHarness(t)
	now := time.Now()
	h.q.snap = queue.Snapshot{
		Capacity: 6, PerTeam: 2, Staged: 3, Depth: 1,
		Running: []queue.RunningItem{{
			Key:  store.PRKey{Project: "INF", Repo: "api", PRID: 9},
			Team: "platform", Kind: "review", Since: now, Waited: 2 * time.Second,
		}},
		Waiting: []queue.WaitingItem{{
			Key:  store.PRKey{Project: "INF", Repo: "api", PRID: 10},
			Team: "platform", Since: now,
		}},
	}

	var got liveBody
	if err := json.Unmarshal(h.get(t, "/api/dashboard/live").Body.Bytes(), &got); err != nil {
		t.Fatal(err)
	}
	if got.PoolCapacity != 6 || got.PoolPerTeam != 2 || got.Staged != 3 {
		t.Errorf("pool = %+v, want 6/2 staged 3", got)
	}
	if len(got.Running) != 1 || got.Running[0].Tag != "INF/api#9" {
		t.Errorf("running = %+v", got.Running)
	}
	if got.Running[0].WaitedMS != 2000 {
		t.Errorf("waited = %dms, want 2000", got.Running[0].WaitedMS)
	}
	if len(got.Waiting) != 1 || got.Waiting[0].Tag != "INF/api#10" {
		t.Errorf("waiting = %+v", got.Waiting)
	}
}

// An unpriced run is not a free run: its cost stays null rather than
// becoming "0.000".
func TestRunsRendersOutcomesAndCost(t *testing.T) {
	h := newDashHarness(t)
	ms := int64(72400)
	n := 6
	cost := int64(218_000_000)
	h.st.attempts = []store.AttemptRow{
		{
			Attempt: store.Attempt{
				Key:      store.PRKey{Project: "INF", Repo: "api", PRID: 9},
				TeamSlug: "platform", Kind: store.RunAuto, Outcome: "ok",
				ElapsedMS: &ms,
			},
			CreatedAt: time.Now(), Findings: &n, CostNanoUSD: &cost,
		},
		{
			Attempt: store.Attempt{
				Key:      store.PRKey{Project: "INF", Repo: "api", PRID: 8},
				TeamSlug: "platform", Kind: store.RunAuto,
				Outcome: "skipped", Reason: "head_unchanged",
			},
			CreatedAt: time.Now(),
		},
	}

	var got runsBody
	if err := json.Unmarshal(h.get(t, "/api/dashboard/runs").Body.Bytes(), &got); err != nil {
		t.Fatal(err)
	}
	if len(got.Runs) != 2 {
		t.Fatalf("runs = %d, want 2", len(got.Runs))
	}
	if got.Runs[0].Cost == nil || *got.Runs[0].Cost != "0.218" {
		t.Errorf("cost = %v, want the 3-decimal string 0.218", got.Runs[0].Cost)
	}
	// The stored reason is machine-readable; the label is what a person
	// reads. Both travel, so the page never has to own the vocabulary.
	if got.Runs[1].Reason != "head_unchanged" {
		t.Errorf("reason = %q", got.Runs[1].Reason)
	}
	if got.Runs[1].ReasonMsg != "HEAD unchanged since last review" {
		t.Errorf("label = %q", got.Runs[1].ReasonMsg)
	}
	if got.Runs[1].Cost != nil {
		t.Errorf("cost = %q, want null for an unpriced run", *got.Runs[1].Cost)
	}
}

func TestRunsPassesTheQueryThrough(t *testing.T) {
	h := newDashHarness(t)
	h.get(t, "/api/dashboard/runs?team=payments&limit=25&outcome=failed")
	if h.st.lastTeam != "payments" || h.st.lastLimit != 25 || h.st.lastOutcome != store.AttemptsFailed {
		t.Errorf("store asked for team=%q limit=%d outcome=%q", h.st.lastTeam, h.st.lastLimit, h.st.lastOutcome)
	}
	// Unknown values are the whole feed, not a 4xx: the route is
	// unauthenticated and read-only, and a mistyped query string should
	// show the runs rather than an error the page cannot explain.
	h.get(t, "/api/dashboard/runs?outcome=nonsense")
	if h.st.lastOutcome != store.AttemptsAll {
		t.Errorf("unknown outcome asked the store for %q, want all", h.st.lastOutcome)
	}
}

// The name is what the page prints, the slug is what the logs and the webhook
// path use, so both ride the wire. A disabled team keeps its teams.yaml name.
// A team dropped from teams.yaml while its rows live on falls back to the slug
// rather than serving a blank cell.
func TestDashboardNamesTeamsAndFallsBackToTheSlug(t *testing.T) {
	h := newDashHarness(t)
	h.st.attempts = []store.AttemptRow{
		{
			Attempt:   store.Attempt{TeamSlug: "platform", Key: store.PRKey{Project: "INF", Repo: "api", PRID: 1}, Outcome: "ok"},
			CreatedAt: time.Now(),
		},
		{
			// A team with rows but no live config: gone from teams.yaml.
			Attempt:   store.Attempt{TeamSlug: "retired", Key: store.PRKey{Project: "OLD", Repo: "x", PRID: 2}, Outcome: "ok"},
			CreatedAt: time.Now(),
		},
	}

	var runs runsBody
	if err := json.Unmarshal(h.get(t, "/api/dashboard/runs").Body.Bytes(), &runs); err != nil {
		t.Fatal(err)
	}
	if runs.Runs[0].TeamName != "Platform Engineering" || runs.Runs[0].Team != "platform" {
		t.Errorf("configured team = %q/%q", runs.Runs[0].Team, runs.Runs[0].TeamName)
	}
	if runs.Runs[1].TeamName != "retired" {
		t.Errorf("unknown team named %q, want the slug", runs.Runs[1].TeamName)
	}

	// mobile is disabled and has no Runtime: its name comes from teams.yaml
	// via the registry, not the slug.
	var roster teamsBody
	if err := json.Unmarshal(h.get(t, "/api/dashboard/teams").Body.Bytes(), &roster); err != nil {
		t.Fatal(err)
	}
	for _, team := range roster.Teams {
		want := map[string]string{"platform": "Platform Engineering", "mobile": "Mobile Apps"}[team.Slug]
		if team.Name != want {
			t.Errorf("roster team %q named %q, want %q", team.Slug, team.Name, want)
		}
	}
}

// The browser has no other way to learn the Bitbucket base: BITBUCKET_URL is
// read in this process and the SPA ships as static files.
func TestDashboardServesTheBitbucketBase(t *testing.T) {
	h := newDashHarness(t)

	var live liveBody
	if err := json.Unmarshal(h.get(t, "/api/dashboard/live").Body.Bytes(), &live); err != nil {
		t.Fatal(err)
	}
	if live.BitbucketURL != "https://bitbucket.example.com" {
		t.Errorf("live bitbucket_url = %q", live.BitbucketURL)
	}
}

func TestMetricsReportsUnpricedBesideTheTotal(t *testing.T) {
	h := newDashHarness(t)
	cost := int64(31_470_000_000)
	h.st.totals = store.Totals{Runs: 1284, CostNanoUSD: &cost, Unpriced: 23}

	var got metricsBody
	if err := json.Unmarshal(h.get(t, "/api/dashboard/metrics").Body.Bytes(), &got); err != nil {
		t.Fatal(err)
	}
	if got.Totals.Cost == nil || *got.Totals.Cost != "31.470" {
		t.Errorf("cost = %v, want 31.470", got.Totals.Cost)
	}
	if got.Totals.Unpriced != 23 {
		t.Errorf("unpriced = %d, want 23 reported separately", got.Totals.Unpriced)
	}
}

// Lines reviewed leave as plain integers under the names the page reads, on
// the totals, each team and each day.
func TestMetricsCarriesLinesReviewed(t *testing.T) {
	h := newDashHarness(t)
	h.st.totals = store.Totals{Runs: 3, LinesAdded: 1200, LinesRemoved: 340, LinesUncounted: 1}
	h.st.byTeam = []store.TeamTotals{{TeamSlug: "platform", Totals: store.Totals{Runs: 3, LinesAdded: 1200, LinesRemoved: 340}}}
	h.st.daily = []store.Bucket{{Day: time.Now().UTC(), TeamSlug: "platform", Runs: 3, Lines: 1540}}

	var got struct {
		Totals map[string]any   `json:"totals"`
		ByTeam []map[string]any `json:"by_team"`
		Daily  []map[string]any `json:"daily"`
	}
	if err := json.Unmarshal(h.get(t, "/api/dashboard/metrics?days=7").Body.Bytes(), &got); err != nil {
		t.Fatal(err)
	}
	if got.Totals["lines_added"] != 1200.0 || got.Totals["lines_removed"] != 340.0 ||
		got.Totals["lines_uncounted_runs"] != 1.0 {
		t.Errorf("totals = %v, want lines_added 1200, lines_removed 340", got.Totals)
	}
	if len(got.ByTeam) != 1 || got.ByTeam[0]["lines_added"] != 1200.0 || got.ByTeam[0]["lines_removed"] != 340.0 {
		t.Errorf("by_team = %v", got.ByTeam)
	}
	if len(got.Daily) != 1 || got.Daily[0]["lines"] != 1540.0 {
		t.Errorf("daily = %v, want lines 1540", got.Daily)
	}
}

// Fix requests per team: requested sums every outcome, committed the ones
// that landed; a team without any reads zero, never null.
func TestMetricsCountsFixRequests(t *testing.T) {
	h := newDashHarness(t)
	h.st.byTeam = []store.TeamTotals{{TeamSlug: "platform"}, {TeamSlug: "payments"}}
	h.st.fixCounts = []store.FixCount{
		{TeamSlug: "platform", Outcome: store.FixCommitted, Count: 3},
		{TeamSlug: "platform", Outcome: store.FixNoWrite, Count: 2},
	}

	var got struct {
		ByTeam []struct {
			Team  string    `json:"team"`
			Fixes fixesBody `json:"fixes"`
		} `json:"by_team"`
	}
	if err := json.Unmarshal(h.get(t, "/api/dashboard/metrics?days=7").Body.Bytes(), &got); err != nil {
		t.Fatal(err)
	}
	if len(got.ByTeam) != 2 {
		t.Fatalf("by_team = %+v", got.ByTeam)
	}
	p := got.ByTeam[0].Fixes
	if p.Requested != 5 || p.Committed != 3 || len(p.Outcomes) != 2 || p.Outcomes[1] != (fixOutcomeCount{store.FixNoWrite, 2}) {
		t.Errorf("platform fixes = %+v", p)
	}
	if q := got.ByTeam[1].Fixes; q.Requested != 0 || q.Committed != 0 || q.Outcomes == nil {
		t.Errorf("payments fixes = %+v, want zero with an empty list", q)
	}
}

// The activity rows go out as they came, one shape for every kind; the
// tasks also sum per team for the table's column.
func TestMetricsCarriesActivityPerDay(t *testing.T) {
	h := newDashHarness(t)
	d1 := time.Date(2026, 11, 12, 0, 0, 0, 0, time.UTC)
	h.st.byTeam = []store.TeamTotals{{TeamSlug: "platform"}}
	h.st.acts = []store.ActivityCount{
		{Day: d1, TeamSlug: "platform", Kind: store.ActivityFinding, Count: 5},
		{Day: d1, TeamSlug: "platform", Kind: store.ActivityTask, Count: 1},
		{Day: d1.AddDate(0, 0, 2), TeamSlug: "platform", Kind: store.ActivityTask, Count: 2},
		{Day: d1.AddDate(0, 0, 2), TeamSlug: "payments", Kind: store.ActivityEngagement, Count: 2},
	}

	var got struct {
		ByTeam []struct {
			Team        string `json:"team"`
			Tasks       int    `json:"tasks"`
			Engagements int    `json:"engagements"`
		} `json:"by_team"`
		Activity []activityDayBody `json:"activity_daily"`
	}
	if err := json.Unmarshal(h.get(t, "/api/dashboard/metrics?days=7").Body.Bytes(), &got); err != nil {
		t.Fatal(err)
	}
	want := []activityDayBody{{"2026-11-12", "platform", "finding", 5}, {"2026-11-12", "platform", "task", 1},
		{"2026-11-14", "platform", "task", 2}, {"2026-11-14", "payments", "engagement", 2}}
	if !slices.Equal(got.Activity, want) {
		t.Errorf("activity_daily = %+v, want %+v", got.Activity, want)
	}
	// payments ran nothing in the window: listed after the ranked teams,
	// for its engagements.
	if len(got.ByTeam) != 2 || got.ByTeam[0].Tasks != 3 || got.ByTeam[1].Team != "payments" ||
		got.ByTeam[1].Engagements != 2 {
		t.Errorf("by_team = %+v, want platform with 3 tasks, then payments with 2 engagements", got.ByTeam)
	}
}

// The outcome rows go out as the store counted them.
func TestMetricsCarriesFindingOutcomes(t *testing.T) {
	h := newDashHarness(t)
	h.st.outcomes = []store.FindingOutcomeCount{
		{TeamSlug: "platform", Severity: "issue", Band: store.BandHigh, Outcome: store.OutcomeApplied, Count: 3},
		{TeamSlug: "platform", Severity: "issue", Band: store.BandHigh, Outcome: store.OutcomeFixed, Count: 4},
		{TeamSlug: "platform", Severity: "suggestion", Band: store.BandLow, Outcome: store.OutcomeOpen, Count: 2},
	}
	var got struct {
		Outcomes []findingOutcomeBody `json:"finding_outcomes"`
	}
	if err := json.Unmarshal(h.get(t, "/api/dashboard/metrics?days=7").Body.Bytes(), &got); err != nil {
		t.Fatal(err)
	}
	want := []findingOutcomeBody{{"platform", "issue", "95+", "applied", 3}, {"platform", "issue", "95+", "fixed", 4},
		{"platform", "suggestion", "<90", "open", 2}}
	if !slices.Equal(got.Outcomes, want) {
		t.Errorf("finding_outcomes = %+v, want %+v", got.Outcomes, want)
	}
}

// PR counts sit beside the run totals, never in place of them: the tile
// shows PRs, its note the runs.
func TestMetricsReportsPRCountsBesideTheRuns(t *testing.T) {
	h := newDashHarness(t)
	h.st.totals = store.Totals{Runs: 619}
	h.st.reviewed, h.st.seen = 45, 120

	var got metricsBody
	if err := json.Unmarshal(h.get(t, "/api/dashboard/metrics?days=30").Body.Bytes(), &got); err != nil {
		t.Fatal(err)
	}
	if got.PRs.Reviewed != 45 || got.PRs.Seen != 120 || got.Totals.Runs != 619 {
		t.Errorf("prs = %+v, runs = %d, want 45/120 and 619", got.PRs, got.Totals.Runs)
	}
}

// The previous window is as long as this one and ends at the same time of
// day, so today's few hours are compared with that day's same few hours.
func TestMetricsComparesThePreviousWindowCutAtTheSameHour(t *testing.T) {
	h := newDashHarness(t)
	h.st.prevTotals = store.Totals{Runs: 40, FindingsPosted: 90}
	h.st.prevReviewed, h.st.prevSeen = 12, 20
	longAgo := time.Now().AddDate(-1, 0, 0)
	h.st.first = &longAgo

	before := time.Now()
	var got metricsBody
	if err := json.Unmarshal(h.get(t, "/api/dashboard/metrics?days=7").Body.Bytes(), &got); err != nil {
		t.Fatal(err)
	}
	p := got.Previous
	if p == nil {
		t.Fatal("previous = null, want the window before")
	}
	if want := got.Since.AddDate(0, 0, -7); !p.Since.Equal(want) || !h.st.prevSince.Equal(want) {
		t.Errorf("previous since = %s, asked %s, want %s", p.Since, h.st.prevSince, want)
	}
	if lo, hi := before.AddDate(0, 0, -7), time.Now().AddDate(0, 0, -7); p.Until.Before(lo) || p.Until.After(hi) ||
		!h.st.prevUntil.Equal(p.Until) {
		t.Errorf("previous until = %s, want now minus 7 days", p.Until)
	}
	if p.Totals.Runs != 40 || p.Totals.FindingsPosted != 90 || p.PRs.Reviewed != 12 || p.PRs.Seen != 20 {
		t.Errorf("previous = %+v", p)
	}
}

// A previous window that starts before the instance's first row is not
// whole: compared with it, every tile would read a surge.
func TestMetricsHasNoPreviousBeforeTheFirstRow(t *testing.T) {
	h := newDashHarness(t)
	h.st.first = new(time.Now().AddDate(0, 0, -10))
	body := h.get(t, "/api/dashboard/metrics?days=7").Body.String()
	if !strings.Contains(body, `"previous":null`) {
		t.Errorf("body = %s, want previous null", body)
	}
}

// The daily series reach six days before the window so the 7-day trend has a
// full week behind the first day; the window itself does not move.
func TestMetricsDailySeriesLeadTheWindowByAWeek(t *testing.T) {
	h := newDashHarness(t)
	var got metricsBody
	if err := json.Unmarshal(h.get(t, "/api/dashboard/metrics?days=30").Body.Bytes(), &got); err != nil {
		t.Fatal(err)
	}
	if want := got.Since.AddDate(0, 0, -6); !got.LeadSince.Equal(want) {
		t.Errorf("lead_since = %s, want %s (six days before since)", got.LeadSince, want)
	}
	if h.st.dailySince == nil || !h.st.dailySince.Equal(got.LeadSince) ||
		h.st.attemptsSince == nil || !h.st.attemptsSince.Equal(got.LeadSince) {
		t.Errorf("daily read from %v, attempts from %v, want both from lead_since %s",
			h.st.dailySince, h.st.attemptsSince, got.LeadSince)
	}
}

// The scan's cost is its own series from lead_since: a priced day as a
// 3-decimal string, an unpriced one null with its count, never "0.000".
func TestMetricsCarriesScanCostPerDay(t *testing.T) {
	h := newDashHarness(t)
	d1 := time.Date(2026, 11, 12, 0, 0, 0, 0, time.UTC)
	h.st.scanCost = []store.ScanCostBucket{
		{Day: d1, TeamSlug: "platform", CostNanoUSD: new(int64(1_250_000_000))},
		{Day: d1.AddDate(0, 0, 1), TeamSlug: "payments", Unpriced: 2},
	}
	w := h.get(t, "/api/dashboard/metrics?days=30")
	var got struct {
		LeadSince time.Time        `json:"lead_since"`
		ScanDaily []map[string]any `json:"scan_daily"`
	}
	if err := json.Unmarshal(w.Body.Bytes(), &got); err != nil {
		t.Fatal(err)
	}
	if len(got.ScanDaily) != 2 {
		t.Fatalf("scan_daily = %v, want 2 rows", got.ScanDaily)
	}
	if p := got.ScanDaily[0]; p["day"] != "2026-11-12" || p["team"] != "platform" || p["cost_usd"] != "1.250" ||
		p["unpriced_calls"] != 0.0 {
		t.Errorf("priced day = %v", p)
	}
	u, ok := got.ScanDaily[1]["cost_usd"]
	if !ok || u != nil || got.ScanDaily[1]["unpriced_calls"] != 2.0 {
		t.Errorf("unpriced day = %v, want cost_usd null and 2 unpriced calls", got.ScanDaily[1])
	}
	if h.st.scanCostSince == nil || !h.st.scanCostSince.Equal(got.LeadSince) {
		t.Errorf("scan cost read from %v, want lead_since %s", h.st.scanCostSince, got.LeadSince)
	}
}

// Scan cost never enters a review figure: totals, by_team, daily and
// previous read the same with and without it.
func TestMetricsKeepsScanCostOutOfTheReviewTotals(t *testing.T) {
	read := func(scan []store.ScanCostBucket) metricsBody {
		h := newDashHarness(t)
		cost := int64(2_000_000_000)
		h.st.totals = store.Totals{Runs: 4, CostNanoUSD: &cost}
		h.st.byTeam = []store.TeamTotals{{TeamSlug: "platform", Totals: store.Totals{Runs: 4, CostNanoUSD: &cost}}}
		h.st.daily = []store.Bucket{{Day: time.Now().UTC(), TeamSlug: "platform", Runs: 4, CostNanoUSD: &cost}}
		h.st.prevTotals = store.Totals{Runs: 1, CostNanoUSD: &cost}
		h.st.first = new(time.Now().AddDate(-1, 0, 0))
		h.st.scanCost = scan
		var got metricsBody
		if err := json.Unmarshal(h.get(t, "/api/dashboard/metrics?days=7").Body.Bytes(), &got); err != nil {
			t.Fatal(err)
		}
		return got
	}
	without := read(nil)
	with := read([]store.ScanCostBucket{{Day: time.Now().UTC(), TeamSlug: "platform", CostNanoUSD: new(int64(9_000_000_000))}})
	if len(with.ScanDaily) != 1 {
		t.Fatalf("scan_daily = %+v, want the one row", with.ScanDaily)
	}
	if *with.Totals.Cost != *without.Totals.Cost || *with.Totals.Cost != "2.000" {
		t.Errorf("totals cost = %s with scan, %s without, want 2.000 both", *with.Totals.Cost, *without.Totals.Cost)
	}
	if *with.ByTeam[0].Cost != "2.000" || *with.Daily[0].Cost != "2.000" || len(with.Daily) != 1 ||
		with.Previous == nil || *with.Previous.Totals.Cost != "2.000" {
		t.Errorf("review figures moved with scan cost: by_team %+v, daily %+v, previous %+v",
			with.ByTeam, with.Daily, with.Previous)
	}
}

// No scan ever ran: an empty list, never null.
func TestMetricsScanCostIsEmptyNotNull(t *testing.T) {
	h := newDashHarness(t)
	body := h.get(t, "/api/dashboard/metrics?days=7").Body.String()
	if !strings.Contains(body, `"scan_daily":[]`) {
		t.Errorf("body = %s, want scan_daily []", body)
	}
}

// The default window is the CURRENT CALENDAR MONTH, not a rolling 14 days:
// a key's spend is budgeted and invoiced by the month, and a rolling figure
// cannot be reconciled with a bill. It has no previous: last month is whole,
// this one is not.
func TestMetricsDefaultsToTheCurrentMonth(t *testing.T) {
	h := newDashHarness(t)

	var got metricsBody
	if err := json.Unmarshal(h.get(t, "/api/dashboard/metrics").Body.Bytes(), &got); err != nil {
		t.Fatal(err)
	}
	if got.Window != "month" || got.Previous != nil {
		t.Errorf("window = %q, previous = %+v, want month without previous", got.Window, got.Previous)
	}
	// UTC, matching the DB session the daily buckets are truncated in.
	now := time.Now().UTC()
	if got.Since.Day() != 1 || got.Since.Month() != now.Month() || got.Since.Year() != now.Year() {
		t.Errorf("since = %s, want the first of this month", got.Since)
	}
	if _, off := got.Since.Zone(); got.Since.Hour() != 0 || got.Since.Minute() != 0 || off != 0 {
		t.Errorf("since = %s, want UTC midnight", got.Since)
	}
	// Exclusive end, so the page can lay out the month without deciding
	// where it ends itself.
	if !got.Until.After(now) || got.Until.Day() != 1 {
		t.Errorf("until = %s, want the first of next month", got.Until)
	}
}

// An unbounded rolling window would seq-scan however much history exists.
func TestMetricsClampsARollingWindow(t *testing.T) {
	h := newDashHarness(t)
	var got metricsBody
	if err := json.Unmarshal(h.get(t, "/api/dashboard/metrics?days=9999").Body.Bytes(), &got); err != nil {
		t.Fatal(err)
	}
	if days := time.Since(got.Since).Hours() / 24; got.Window != "rolling" || days > 91 {
		t.Errorf("window = %q over %.0f days, want rolling and clamped", got.Window, days)
	}
}

// A dashboard that renders zeroes when the database is down is worse than
// one that says it could not read: the first looks like a quiet instance.
func TestMetricsFailsLoudlyWhenTheStoreDoes(t *testing.T) {
	h := newDashHarness(t)
	h.st.err = errors.New("database is down")

	if code := h.get(t, "/api/dashboard/metrics").Code; code != http.StatusInternalServerError {
		t.Errorf("status = %d, want 500", code)
	}
}

// Live is different on purpose: the queue is in memory and always answers,
// so a broken store costs the per-team history but not the panel. An
// operator watching a failing instance needs to see what is running.
func TestLiveStillAnswersWhenTheStoreIsDown(t *testing.T) {
	h := newDashHarness(t)
	h.st.err = errors.New("database is down")
	h.q.snap = queue.Snapshot{Capacity: 6, PerTeam: 2}

	w := h.get(t, "/api/dashboard/live")
	if w.Code != http.StatusOK {
		t.Fatalf("status = %d, want 200", w.Code)
	}
	var got liveBody
	if err := json.Unmarshal(w.Body.Bytes(), &got); err != nil {
		t.Fatal(err)
	}
	if got.PoolCapacity != 6 {
		t.Errorf("pool = %d, want the queue's answer regardless of the store", got.PoolCapacity)
	}
	// No history means no team has a run to show, so the list is empty
	// rather than the request failing.
	if len(got.Teams) != 0 {
		t.Errorf("teams = %d, want none without history", len(got.Teams))
	}
}

func TestTeamsStillAnswersWhenTheStoreIsDown(t *testing.T) {
	h := newDashHarness(t)
	h.st.err = errors.New("database is down")

	w := h.get(t, "/api/dashboard/teams")
	if w.Code != http.StatusOK {
		t.Fatalf("status = %d, want 200", w.Code)
	}
	var got teamsBody
	if err := json.Unmarshal(w.Body.Bytes(), &got); err != nil {
		t.Fatal(err)
	}
	if len(got.Teams) != 2 {
		t.Errorf("teams = %d, want the roster from the registry", len(got.Teams))
	}
}

// scanOnRoster reads the platform and mobile teams' scan blocks off the
// roster, with the raw body for leak checks.
func scanOnRoster(t *testing.T, h *dashHarness) (platform, mobile securityScanBody, raw string) {
	t.Helper()
	w := h.get(t, "/api/dashboard/teams")
	if w.Code != http.StatusOK {
		t.Fatalf("status = %d, want 200", w.Code)
	}
	raw = w.Body.String()
	var got teamsBody
	if err := json.Unmarshal([]byte(raw), &got); err != nil {
		t.Fatal(err)
	}
	for _, tm := range got.Teams {
		switch tm.Slug {
		case "platform":
			platform = tm.SecurityScan
		case "mobile":
			mobile = tm.SecurityScan
		}
	}
	return platform, mobile, raw
}

func setScan(t *testing.T, rt *teams.Runtime, on bool) {
	t.Helper()
	if err := rt.UpdateSettings(func(s store.TeamSettings) store.TeamSettings {
		s.SecurityScan = on
		return s
	}, nil); err != nil {
		t.Fatal(err)
	}
}

// The status follows the switch off the snapshot; no_permission only while
// it is on. A disabled team is off with a zero body, and a team that never
// scanned is not asked for its days.
func TestTeamsSecurityScanStatus(t *testing.T) {
	h := newDashHarness(t)

	p, m, raw := scanOnRoster(t, h)
	if p.Status != "off" || m.Status != "off" {
		t.Errorf("status = %q/%q, want off for both", p.Status, m.Status)
	}
	if h.st.scanDayReads != 0 {
		t.Errorf("switch off, never scanned: %d day reads, want none", h.st.scanDayReads)
	}
	if !strings.Contains(raw, `"recent":[]`) || strings.Contains(raw, `"recent":null`) {
		t.Errorf("recent must be [] when empty: %s", raw)
	}
	if ago := time.Since(h.st.scanSince); ago < 30*24*time.Hour-time.Minute || ago > 30*24*time.Hour+time.Minute {
		t.Errorf("window = %v, want 30 days", ago)
	}

	setScan(t, h.rt, true)
	if p, _, _ = scanOnRoster(t, h); p.Status != "on" {
		t.Errorf("switch on: status = %q, want on", p.Status)
	}
	if h.st.scanDayReads != 1 || h.st.scanDayLimit != 10 {
		t.Errorf("day reads = %d (limit %d), want one of 10", h.st.scanDayReads, h.st.scanDayLimit)
	}

	h.st.scanSummary = map[string]store.ScanSummary{"platform": {NoPermission: true}}
	if p, _, _ = scanOnRoster(t, h); p.Status != "no_permission" {
		t.Errorf("status = %q, want no_permission", p.Status)
	}
	setScan(t, h.rt, false)
	if p, _, _ = scanOnRoster(t, h); p.Status != "off" {
		t.Errorf("switch off beats no_permission: status = %q", p.Status)
	}
	// The disabled team stays at zero whatever the store holds for it.
	h.st.scanSummary["mobile"] = store.ScanSummary{Critical: 4}
	if _, m, _ = scanOnRoster(t, h); m.Status != "off" || m.Counts.Critical != 0 || m.LastDay != nil || len(m.Recent) != 0 {
		t.Errorf("disabled team = %+v, want off and zero", m)
	}
}

// Counters and cost come off the summary: cost null without a priced call,
// never "0.000". Recent keeps the store's order, drops days without a scan,
// caps at 10, and links a scan PR only where there is one. A team with
// history keeps showing it after its switch went off.
func TestTeamsSecurityScanFigures(t *testing.T) {
	h := newDashHarness(t)
	last := time.Date(2026, 12, 13, 0, 0, 0, 0, time.UTC)
	h.st.scanSummary = map[string]store.ScanSummary{"platform": {
		LastDay: &last, Critical: 2, NotCritical: 5, Dropped: 3, Unpriced: 1,
	}}
	pr := 42
	days := []store.ScanDayRow{
		{Day: last, Project: "INF", Repo: "api", FilesScanned: 40, FilesTotal: 120, Critical: 2, PRID: &pr},
		{Day: last.AddDate(0, 0, -1)}, // no scan that day
		{Day: last.AddDate(0, 0, -2), Project: "SHARED", Repo: "lib", FilesScanned: 9, FilesTotal: 9},
	}
	for i := 3; i < 14; i++ {
		days = append(days, store.ScanDayRow{Day: last.AddDate(0, 0, -i), Project: "INF", Repo: fmt.Sprintf("r%d", i)})
	}
	h.st.scanDays = map[string][]store.ScanDayRow{"platform": days}

	p, _, _ := scanOnRoster(t, h)
	if p.Status != "off" {
		t.Errorf("status = %q, want off: the switch is", p.Status)
	}
	if p.LastDay == nil || *p.LastDay != "2026-12-13" {
		t.Errorf("last_day = %v, want 2026-12-13", p.LastDay)
	}
	if p.Counts != (scanCountsBody{Critical: 2, NotCritical: 5, Dropped: 3}) || p.Unpriced != 1 {
		t.Errorf("counts = %+v unpriced %d", p.Counts, p.Unpriced)
	}
	if p.Cost30d != nil {
		t.Errorf("no priced call: cost = %q, want null", *p.Cost30d)
	}
	if len(p.Recent) != 10 {
		t.Fatalf("recent = %d rows, want 10", len(p.Recent))
	}
	first := p.Recent[0]
	if first.Day != "2026-12-13" || first.Project != "INF" || first.Repo != "api" ||
		first.FilesScanned != 40 || first.FilesTotal != 120 || first.Critical != 2 {
		t.Errorf("first row = %+v", first)
	}
	if first.PRURL == nil || *first.PRURL != "https://bitbucket.example.com/projects/INF/repos/api/pull-requests/42" {
		t.Errorf("pr_url = %v", first.PRURL)
	}
	if p.Recent[1].Repo != "lib" || p.Recent[1].PRURL != nil {
		t.Errorf("second row = %+v, want lib without a PR (the empty day left out)", p.Recent[1])
	}
	if p.Recent[9].Repo != "r10" {
		t.Errorf("last row = %+v, want r10: order kept, capped", p.Recent[9])
	}

	cost := int64(1_234_000_000)
	h.st.scanSummary["platform"] = store.ScanSummary{LastDay: &last, CostNanoUSD: &cost}
	if p, _, _ = scanOnRoster(t, h); p.Cost30d == nil || *p.Cost30d != "1.234" {
		t.Errorf("cost = %v, want 1.234", p.Cost30d)
	}
}

// A store error costs the scan figures, not the roster: status from the
// switch, zero counters, no recent days.
func TestTeamsSecurityScanWhenTheStoreIsDown(t *testing.T) {
	h := newDashHarness(t)
	setScan(t, h.rt, true)
	h.st.scanErr = errors.New("db down")

	p, m, _ := scanOnRoster(t, h)
	if p.Status != "on" || p.Counts != (scanCountsBody{}) || p.Cost30d != nil || p.LastDay != nil || len(p.Recent) != 0 {
		t.Errorf("platform = %+v, want on with zero figures", p)
	}
	if m.Status != "off" {
		t.Errorf("mobile = %q, want off", m.Status)
	}
}

// The chart series travel as day/team/count rows, and a day with no cost
// keeps a null rather than a zero.
func TestMetricsRendersTheSeries(t *testing.T) {
	h := newDashHarness(t)
	day := time.Now().Truncate(24 * time.Hour)
	cost := int64(1_250_000_000)
	h.st.daily = []store.Bucket{
		{Day: day, TeamSlug: "platform", Runs: 4, FindingsPosted: 9, CostNanoUSD: &cost},
		{Day: day, TeamSlug: "mobile", Runs: 1, Unpriced: 1},
	}
	h.st.dailyAtt = []store.AttemptBucket{{Day: day, Outcome: "skipped", Count: 7}}
	h.st.byTeam = []store.TeamTotals{{TeamSlug: "platform", Totals: store.Totals{Runs: 4, CostNanoUSD: &cost}}}
	h.st.breakdown = []store.OutcomeCount{
		{Outcome: "skipped", Reason: "empty_diff", Count: 7},
		{Outcome: "error", Count: 1},
	}

	var got metricsBody
	if err := json.Unmarshal(h.get(t, "/api/dashboard/metrics").Body.Bytes(), &got); err != nil {
		t.Fatal(err)
	}
	if len(got.Daily) != 2 || got.Daily[0].Day != day.UTC().Format(time.DateOnly) {
		t.Errorf("daily = %+v", got.Daily)
	}
	if got.Daily[0].Cost == nil || *got.Daily[0].Cost != "1.250" {
		t.Errorf("cost = %v, want 1.250", got.Daily[0].Cost)
	}
	if got.Daily[1].Cost != nil {
		t.Errorf("an unpriced day must stay null, got %q", *got.Daily[1].Cost)
	}
	if got.Daily[0].FindingsPosted != 9 || got.Daily[0].Unpriced != 0 ||
		got.Daily[1].FindingsPosted != 0 || got.Daily[1].Unpriced != 1 {
		t.Errorf("findings/unpriced per day = %+v", got.Daily)
	}
	if len(got.Attempts) != 1 || got.Attempts[0].Count != 7 {
		t.Errorf("attempts = %+v", got.Attempts)
	}
	if len(got.ByTeam) != 1 || got.ByTeam[0].Team != "platform" {
		t.Errorf("by team = %+v", got.ByTeam)
	}
	// A skip carries its human label; an outcome that is not a skip has
	// none, because its own name is already the answer.
	if got.Breakdown[0].Label != "Empty diff" {
		t.Errorf("breakdown label = %q", got.Breakdown[0].Label)
	}
	if got.Breakdown[1].Label != "" {
		t.Errorf("a non-skip needs no label, got %q", got.Breakdown[1].Label)
	}
}

func TestTeamsListsClaimsAndSettings(t *testing.T) {
	h := newDashHarness(t)

	var got teamsBody
	if err := json.Unmarshal(h.get(t, "/api/dashboard/teams").Body.Bytes(), &got); err != nil {
		t.Fatal(err)
	}
	if len(got.Teams) != 2 {
		t.Fatalf("teams = %d, want the enabled and the disabled one", len(got.Teams))
	}
	var platform teamBody
	for _, tm := range got.Teams {
		if tm.Slug == "platform" {
			platform = tm
		}
	}
	if !platform.Enabled {
		t.Error("platform must be enabled")
	}
	// A whole-project claim carries no repo; a narrowed one carries each.
	if len(platform.Claims) != 2 {
		t.Fatalf("claims = %+v, want one per scope entry", platform.Claims)
	}
	if platform.Claims[0].Project != "INF" || platform.Claims[0].Repo != "" {
		t.Errorf("whole-project claim = %+v", platform.Claims[0])
	}
	if platform.Claims[1].Repo != "lib" {
		t.Errorf("narrowed claim = %+v", platform.Claims[1])
	}
	if len(platform.ExcludeRepos) != 1 || platform.ExcludeRepos[0] != "*-infra" {
		t.Errorf("exclude repos = %+v", platform.ExcludeRepos)
	}
	if !slices.Equal(platform.ExcludeSourceBranches, []string{"dependabot/*"}) {
		t.Errorf("source branches = %v", platform.ExcludeSourceBranches)
	}
}

// The roster names the model a team reviews with: the client's own label,
// the one its runs record. Never the gateway alias, and nothing for a
// disabled team, whose configured model may be why it is disabled.
func TestTeamsNamesTheModel(t *testing.T) {
	h := newDashHarness(t)

	raw := h.get(t, "/api/dashboard/teams").Body.String()
	var got teamsBody
	if err := json.Unmarshal([]byte(raw), &got); err != nil {
		t.Fatal(err)
	}
	for _, tm := range got.Teams {
		switch tm.Slug {
		case "platform":
			if tm.Model == "" || tm.Model != h.llm.Label() {
				t.Errorf("model = %q, want the client's label %q", tm.Model, h.llm.Label())
			}
		case "mobile":
			if tm.Model != "" {
				t.Errorf("disabled team model = %q, want none", tm.Model)
			}
		}
	}
	if strings.Contains(raw, "gateway-alias") {
		t.Error("the gateway alias is the operator's naming and must not be served")
	}
	if strings.Count(raw, `"model"`) != 1 {
		t.Errorf("want one model key, for the enabled team only: %s", raw)
	}
}

// A forwarder (riptide, Almanach) shows as a fixed word from the last call
// (the startup ping, then each emit), never the URL or the token; off
// without an emitter, absent for a disabled team. set points the team's
// emitter at a URL with a token and pings; get reads the roster's word.
func forwarderOnRoster(t *testing.T, name string, set func(h *dashHarness, url, token string), get func(teamBody) string) {
	t.Helper()
	h := newDashHarness(t)
	state := func() (map[string]string, string) {
		raw := h.get(t, "/api/dashboard/teams").Body.String()
		var got teamsBody
		if err := json.Unmarshal([]byte(raw), &got); err != nil {
			t.Fatal(err)
		}
		out := map[string]string{}
		for _, tm := range got.Teams {
			out[tm.Slug] = get(tm)
		}
		return out, raw
	}
	if got, _ := state(); got["platform"] != forward.StatusOff || got["mobile"] != "" {
		t.Errorf("%s = %v, want platform off, mobile absent", name, got)
	}

	up := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		_, _ = w.Write([]byte(`{"status":"ok","team":"platform"}`))
	}))
	t.Cleanup(up.Close)
	set(h, up.URL, name+"-secret")
	got, raw := state()
	if got["platform"] != forward.StatusOK {
		t.Errorf("%s = %q, want ok", name, got["platform"])
	}
	for _, leak := range []string{up.URL, name + "-secret"} {
		if strings.Contains(raw, leak) {
			t.Errorf("%q reached the unauthenticated roster", leak)
		}
	}

	set(h, "http://127.0.0.1:1", "t")
	if got, _ := state(); got["platform"] != forward.StatusFailing {
		t.Errorf("%s = %q, want failing", name, got["platform"])
	}
}

func TestTeamsShowsRiptide(t *testing.T) {
	forwarderOnRoster(t, "riptide", func(h *dashHarness, url, token string) {
		h.rt.Riptide = riptide.New(url, token, slog.New(slog.DiscardHandler))
		_, _ = h.rt.Riptide.VerifyAtStartup(context.Background())
	}, func(tm teamBody) string { return tm.Riptide })
}

func TestTeamsShowsAlmanach(t *testing.T) {
	forwarderOnRoster(t, "almanach", func(h *dashHarness, url, token string) {
		h.rt.Almanach = almanach.New(url, token, slog.New(slog.DiscardHandler))
		_, _ = h.rt.Almanach.VerifyAtStartup(context.Background())
	}, func(tm teamBody) string { return tm.Almanach })
}

// The roster counts a team's notes Almanach ignored in the last 7 days,
// beside the feed's word, which stays ok for them. None with the feed off;
// a failed count read leaves the roster answering without it.
func TestTeamsCountsIgnoredAlmanachNotes(t *testing.T) {
	h := newDashHarness(t)
	h.st.ignored = map[string]int{"platform": 3}
	ignoredOf := func() int {
		var got teamsBody
		if err := json.Unmarshal(h.get(t, "/api/dashboard/teams").Body.Bytes(), &got); err != nil {
			t.Fatal(err)
		}
		for _, tm := range got.Teams {
			if tm.Slug == "platform" {
				return tm.AlmanachIgnored7d
			}
		}
		t.Fatal("platform missing")
		return 0
	}
	if n := ignoredOf(); n != 0 {
		t.Errorf("feed off: ignored = %d, want none shown", n)
	}
	if h.st.ignoredReads != 0 {
		t.Errorf("feed off everywhere: %d count reads, want none", h.st.ignoredReads)
	}

	up := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		_, _ = w.Write([]byte(`{"status":"ok","team":"platform"}`))
	}))
	t.Cleanup(up.Close)
	h.rt.Almanach = almanach.New(up.URL, "t", slog.New(slog.DiscardHandler))
	_, _ = h.rt.Almanach.VerifyAtStartup(context.Background())
	if n := ignoredOf(); n != 3 {
		t.Errorf("ignored = %d, want 3", n)
	}
	if ago := time.Since(h.st.ignoredSince); ago < 7*24*time.Hour-time.Minute || ago > 7*24*time.Hour+time.Minute {
		t.Errorf("window = %v, want 7 days", ago)
	}

	// The count read alone failing: the roster still answers, without it.
	h.st.ignoredErr = errors.New("db down")
	if n := ignoredOf(); n != 0 {
		t.Errorf("count read failed: ignored = %d, want none shown", n)
	}
}

// A team's own accounts show on the roster as source, bot and the fixed
// health status; never a reason, never a token. A disabled team has none.
func TestTeamsShowsTheAccountsHealth(t *testing.T) {
	h := newDashHarness(t)
	hh := &harness{rt: h.rt, log: slog.New(slog.DiscardHandler)}
	hh.withAccounts(t, map[teams.Kind]teams.Opened{
		teams.KindBitbucket: {Username: "plat-bot", Undecryptable: true},
		teams.KindJira:      {Token: "revoked"},
	})

	raw := h.get(t, "/api/dashboard/teams").Body.String()
	var got struct {
		Teams []struct {
			Slug             string         `json:"slug"`
			BitbucketAccount map[string]any `json:"bitbucket_account"`
			JiraAccount      map[string]any `json:"jira_account"`
		} `json:"teams"`
	}
	if err := json.Unmarshal([]byte(raw), &got); err != nil {
		t.Fatal(err)
	}
	for _, tm := range got.Teams {
		switch tm.Slug {
		case "platform":
			if bb := tm.BitbucketAccount; bb["source"] != "team" || bb["username"] != "plat-bot" || bb["status"] != "undecryptable" {
				t.Errorf("bitbucket = %v", bb)
			}
			if jr := tm.JiraAccount; jr["source"] != "team" || jr["status"] != "rejected" {
				t.Errorf("jira = %v", jr)
			}
		case "mobile":
			if tm.BitbucketAccount != nil || tm.JiraAccount != nil {
				t.Errorf("disabled team accounts = %v / %v, want null", tm.BitbucketAccount, tm.JiraAccount)
			}
		}
	}
	for _, leak := range []string{"revoked", "does not decrypt", "HTTP 401", "TEAM_MOBILE"} {
		if strings.Contains(raw, leak) {
			t.Errorf("%q reached the unauthenticated roster: %s", leak, raw)
		}
	}
}

// The routes exist only when their dependencies are wired, so an instance
// that does not want a dashboard does not serve one.
func TestDashboardRoutesAbsentWithoutDeps(t *testing.T) {
	var buf bytes.Buffer
	log := slog.New(logging.NewSplunkHandler(&buf, slog.LevelDebug, "noergler", "test"))
	reg := teams.NewRegistry(nil, nil, log)
	srv := httpapi.New(reg.Status, log)
	Register(srv, Deps{Teams: reg, Queue: &fakeQueue{}, Log: log})

	w := httptest.NewRecorder()
	srv.Handler().ServeHTTP(w, httptest.NewRequest(http.MethodGet, "/api/dashboard/live", nil))
	if w.Code != http.StatusNotFound {
		t.Errorf("status = %d, want 404 when the dashboard is not wired", w.Code)
	}
}

// The SPA sits on "/" as a catch-all. Go's ServeMux prefers the most
// specific pattern, but that is a property worth pinning: a shell served in
// place of the webhook would swallow deliveries and answer 200, and a probe
// answering HTML would read as healthy to a checker that only reads status.
func TestSPACatchAllNeverShadowsTheRealRoutes(t *testing.T) {
	h := newDashHarness(t)

	// The probes' own bodies: liveness a plain "ok", readiness JSON either way.
	if w := h.probe(t, "/healthz"); w.Code != http.StatusOK || strings.TrimSpace(w.Body.String()) != "ok" {
		t.Errorf("/healthz = %d %q, want the probe's 200 ok", w.Code, w.Body.String())
	}
	if ct := h.probe(t, "/readyz").Header().Get("Content-Type"); !strings.Contains(ct, "json") {
		t.Errorf("/readyz served %q, want the probe's JSON", ct)
	}

	// The webhook is POST-only, so a GET must not be answered by the shell
	// with a 200.
	w := httptest.NewRecorder()
	h.srv.Handler().ServeHTTP(w, httptest.NewRequest(http.MethodGet, "/webhook/platform", nil))
	if w.Code == http.StatusOK {
		t.Errorf("GET /webhook/platform = 200, want a method error rather than the shell")
	}

	// An unknown dashboard endpoint stays JSON-shaped 404, never a page.
	if body := h.get(t, "/api/dashboard/typo").Body.String(); strings.Contains(body, "<!doctype") {
		t.Errorf("a mistyped API path received the shell: %s", body)
	}

	// A real client route does get the SPA: the shell when built, the
	// placeholder's 503 in a binary without one (a fresh clone).
	want := http.StatusServiceUnavailable
	if web.HasBuiltIndex() {
		want = http.StatusOK
	}
	if code := h.get(t, "/metrics").Code; code != want {
		t.Errorf("/metrics = %d, want %d (built: %v)", code, want, web.HasBuiltIndex())
	}
}

// /teams/{slug} is both the team's API and the Teams page's link to the
// team. Through the whole mux (the SPA's own test never saw the API route
// win): a browser navigation gets the page, a client without a bearer the
// API's 401, a client with one the API.
func TestTeamLinkIsThePageForABrowser(t *testing.T) {
	h := newDashHarness(t)
	serve := func(accept, auth string) *httptest.ResponseRecorder {
		w := httptest.NewRecorder()
		req := httptest.NewRequest(http.MethodGet, "/teams/platform", nil)
		if accept != "" {
			req.Header.Set("Accept", accept)
		}
		if auth != "" {
			req.Header.Set("Authorization", auth)
		}
		h.srv.Handler().ServeHTTP(w, req)
		return w
	}
	page := http.StatusServiceUnavailable
	if web.HasBuiltIndex() {
		page = http.StatusOK
	}
	isPage := func(w *httptest.ResponseRecorder) bool {
		return w.Code == page && strings.Contains(w.Header().Get("Content-Type"), "text/html")
	}
	isAPI := func(w *httptest.ResponseRecorder) bool {
		return w.Code == http.StatusUnauthorized && strings.Contains(w.Header().Get("Content-Type"), "json")
	}
	nav := "text/html,application/xhtml+xml,*/*;q=0.8"
	for _, c := range []struct {
		name, accept, auth string
		page               bool
	}{
		{"browser", nav, "", true},
		{"browser behind an ingress's Basic auth", nav, "Basic dXNlcjpwdw==", true},
		{"client without a bearer", "", "", false},
		{"client with a bearer asking for html", "text/html", "Bearer wrong", false},
	} {
		w := serve(c.accept, c.auth)
		if c.page && !isPage(w) || !c.page && !isAPI(w) {
			t.Errorf("%s: %d %q, want the page: %v", c.name, w.Code, w.Header().Get("Content-Type"), c.page)
		}
		if !strings.Contains(w.Header().Get("Vary"), "Accept") || !strings.Contains(w.Header().Get("Vary"), "Authorization") {
			t.Errorf("%s: Vary %q, want Accept and Authorization", c.name, w.Header().Get("Vary"))
		}
	}
}

// A team can pass every startup check and still review nothing, because it
// owns no repositories. Before this state that team showed a green "ready"
// pill beside an idle instance, which is the case an operator opens the
// dashboard to find.
func TestScopeSizeDistinguishesNoneFromWholeProject(t *testing.T) {
	cases := []struct {
		name   string
		scopes []config.ProjectScope
		want   int
	}{
		{"no projects and no repos", nil, 0},
		// A project with no repo list is the WHOLE project: unbounded
		// coverage, reported as -1 rather than counted.
		{"whole project", []config.ProjectScope{{Key: "PAY"}}, -1},
		{
			"across projects",
			[]config.ProjectScope{
				{Key: "PAY", Repos: []string{"a"}},
				{Key: "INF", Repos: []string{"b", "c"}},
			},
			3,
		},
		// One whole-project claim wins: the team's coverage is unbounded
		// regardless of what else it names.
		{
			"whole project beside named repos",
			[]config.ProjectScope{{Key: "PAY", Repos: []string{"a"}}, {Key: "INF"}},
			-1,
		},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			if got := scopeSize(c.scopes); got != c.want {
				t.Errorf("scopeSize = %d, want %d", got, c.want)
			}
		})
	}
}

func TestTeamStateFoldsStartupAndScope(t *testing.T) {
	cases := []struct {
		enabled bool
		repos   int
		want    string
	}{
		{true, -1, teamReady},
		// Configured, started, owns nothing: not ready, and not disabled
		// either. The distinction is the whole point.
		{true, 0, teamNoScope},
		// A disabled team's scope is irrelevant: it takes no traffic at all.
		{false, 5, teamDisabled},
	}
	for _, c := range cases {
		if got := teamState(c.enabled, c.repos); got != c.want {
			t.Errorf("teamState(%v, %d) = %q, want %q", c.enabled, c.repos, got, c.want)
		}
	}
}

// Live lists enabled teams that have run, nothing else: mobile is disabled
// and is left out although it has history. The last run is a skip newer than
// the last success, so the two times differ and the outcome is the skip's.
func TestLiveListsOnlyEnabledTeamsThatRan(t *testing.T) {
	h := newDashHarness(t)
	reviewed := time.Date(2026, 9, 23, 8, 0, 0, 0, time.UTC)
	ran := reviewed.Add(time.Hour)
	h.st.activity = []store.TeamActivity{
		{TeamSlug: "mobile", PRs: 2, LastReviewed: &reviewed, LastRun: &ran, LastOutcome: "ok"},
		{TeamSlug: "platform", PRs: 4, LastReviewed: &reviewed, LastRun: &ran,
			LastOutcome: "skipped", LastReason: "head_unchanged"},
	}

	var got liveBody
	if err := json.Unmarshal(h.get(t, "/api/dashboard/live").Body.Bytes(), &got); err != nil {
		t.Fatal(err)
	}
	if len(got.Teams) != 1 || got.Teams[0].Slug != "platform" {
		t.Fatalf("teams = %+v, want platform alone", got.Teams)
	}
	p := got.Teams[0]
	if p.PRs != 4 || p.LastReviewed == nil || !p.LastReviewed.Equal(reviewed) || !p.LastRun.Equal(ran) {
		t.Errorf("platform = %+v, want 4 PRs, reviewed %s, ran %s", p, reviewed, ran)
	}
	if p.LastOutcome != "skipped" || p.LastReason != "head_unchanged" || p.LastReasonMsg == "" {
		t.Errorf("platform outcome = %q/%q/%q, want the skip and its label", p.LastOutcome, p.LastReason, p.LastReasonMsg)
	}
}

// Both helpers work in t's own location. time.Truncate(24h) works on
// absolute time, so it lands on UTC midnight whatever the location, and the
// two boundaries would then disagree for any location but UTC.
func TestWindowBoundariesAreMidnightInTheirLocation(t *testing.T) {
	at := time.Date(2026, 3, 17, 14, 30, 0, 0, time.Local)

	if got := dayStart(at); got.Hour() != 0 || got.Minute() != 0 || got.Day() != 17 {
		t.Errorf("dayStart = %s, want local midnight on the 17th", got)
	}
	if got := dayStart(at); got.Location() != time.Local {
		t.Errorf("dayStart location = %s, want local", got.Location())
	}
	if got := monthStart(at); got.Hour() != 0 || got.Day() != 1 {
		t.Errorf("monthStart = %s, want local midnight on the 1st", got)
	}

	// Both boundaries agree on what a day starts at, which is the property
	// the two code paths share.
	if dayStart(monthStart(at)) != monthStart(at) {
		t.Error("monthStart is not itself a day start")
	}
}

// ?days=N is N days, today included, its ends day starts: the page lays out
// since..until and titles itself "the last N days".
func TestRollingWindowIsExactlyNDays(t *testing.T) {
	h := newDashHarness(t)
	for _, n := range []int{7} {
		var got metricsBody
		q := fmt.Sprintf("/api/dashboard/metrics?days=%d", n)
		before := dayStart(time.Now().UTC())
		raw := h.get(t, q).Body.Bytes()
		today := dayStart(time.Now().UTC())
		if !today.Equal(before) {
			t.Skip("the request crossed midnight UTC")
		}
		if err := json.Unmarshal(raw, &got); err != nil {
			t.Fatal(err)
		}
		if got.Window != "rolling" {
			t.Errorf("%s: window = %q, want rolling", q, got.Window)
		}
		if !got.Until.Equal(today.AddDate(0, 0, 1)) {
			t.Errorf("%s: until = %s, want tomorrow", q, got.Until)
		}
		if !got.Since.Equal(today.AddDate(0, 0, -(n - 1))) {
			t.Errorf("%s: since = %s, want %d days including today", q, got.Since, n)
		}
	}
}

// The route is unauthenticated and cross-team. It says HOW MANY authors a
// team has configured, never who they are: the same response deliberately
// withholds a disable reason, and a username roster on it would be the same
// mistake in a different field.
func TestTeamsCountsAuthorsWithoutNamingThem(t *testing.T) {
	h := newDashHarness(t)

	raw := h.get(t, "/api/dashboard/teams").Body.String()
	if strings.Contains(raw, "renovate") {
		t.Errorf("author names reached an unauthenticated route: %s", raw)
	}

	var got teamsBody
	if err := json.Unmarshal([]byte(raw), &got); err != nil {
		t.Fatal(err)
	}
	var platform teamBody
	for _, tm := range got.Teams {
		if tm.Slug == "platform" {
			platform = tm
		}
	}
	if platform.IgnoreAuthors != 1 {
		t.Errorf("ignore_authors = %d, want the count 1", platform.IgnoreAuthors)
	}
	// A repo glob is not a person, so exclude_repos stays whole.
	if len(platform.ExcludeRepos) != 1 || platform.ExcludeRepos[0] != "*-infra" {
		t.Errorf("exclude_repos = %v, want the globs themselves", platform.ExcludeRepos)
	}
}
