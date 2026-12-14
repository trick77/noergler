package api

import (
	"cmp"
	"context"
	"fmt"
	"maps"
	"net/http"
	"net/url"
	"slices"
	"strconv"
	"time"

	"github.com/trick77/noergler/internal/almanach"
	"github.com/trick77/noergler/internal/config"
	"github.com/trick77/noergler/internal/inference"
	"github.com/trick77/noergler/internal/queue"
	"github.com/trick77/noergler/internal/review"
	"github.com/trick77/noergler/internal/store"
	"github.com/trick77/ship/kit/httpx"
)

// The dashboard is read-only and cross-team by nature: it answers "what is
// this instance doing", which no per-team route can. It carries no auth of
// its own, so the ingress is the boundary.
//
// What it therefore must NOT serve: a team's disable reason. The probes
// withhold those deliberately, because a reason can name an env var
// (TEAM_X_OPENAI_API_KEY), and an unauthenticated route that leaks the name of
// a secret is worse than one that says nothing. Slugs and states only.
//
// Every body here is a struct, never a map: encoding/json sorts map keys, and
// this repo pins struct bodies.

// DashboardQueue is the review queue as the dashboard reads it. Consumer-side,
// so a route test needs no worker.
type DashboardQueue interface {
	Snapshot() queue.Snapshot
}

// DashboardStore is the read half of the store the dashboard uses. Every
// method is read-only; nothing here writes.
type DashboardStore interface {
	RecentAttempts(ctx context.Context, team string, outcome store.AttemptFilter, limit int) ([]store.AttemptRow, error)
	OutcomeBreakdown(ctx context.Context, since time.Time) ([]store.OutcomeCount, error)
	TotalsSince(ctx context.Context, since time.Time) (store.Totals, error)
	TotalsByTeam(ctx context.Context, since time.Time) ([]store.TeamTotals, error)
	PRCountsSince(ctx context.Context, since time.Time) (reviewed, seen int, err error)
	TotalsBetween(ctx context.Context, since, until time.Time) (store.Totals, error)
	PRCountsBetween(ctx context.Context, since, until time.Time) (reviewed, seen int, err error)
	FirstActivity(ctx context.Context) (*time.Time, error)
	DailyByTeam(ctx context.Context, since time.Time) ([]store.Bucket, error)
	DailyAttempts(ctx context.Context, since time.Time) ([]store.AttemptBucket, error)
	ActivityByTeam(ctx context.Context) ([]store.TeamActivity, error)
	AlmanachIgnoredByTeam(ctx context.Context, since time.Time) (map[string]int, error)
	PRPage(ctx context.Context, token string) (store.PRPage, bool, error)
	PRRun(ctx context.Context, token string, n int) (store.RunDetail, bool, error)
	PRCost(ctx context.Context, key store.PRKey) (*int64, error)
	PRCommentCalls(ctx context.Context, key store.PRKey) ([]store.CommentCall, bool, error)
	FixCountsSince(ctx context.Context, since time.Time) ([]store.FixCount, error)
	ActivitySince(ctx context.Context, since time.Time) ([]store.ActivityCount, error)
	FindingOutcomesSince(ctx context.Context, since time.Time) ([]store.FindingOutcomeCount, error)
	ScanSummaryByTeam(ctx context.Context, since time.Time) (map[string]store.ScanSummary, error)
	RecentScanDays(ctx context.Context, team string, limit int) ([]store.ScanDayRow, error)
	DailyScanCost(ctx context.Context, since time.Time) ([]store.ScanCostBucket, error)
}

// usd renders nano-USD as a fixed-point decimal string with 3 decimals,
// through the same integer formatter as the cost log lines (no float step).
//
// A string, never a float: a JSON number would hand the browser a binary
// float of a decimal amount. Never an exponent either - 1E-9 breaks strict
// parsers, which is why this formats rather than letting the encoder choose.
// nil stays nil: an unpriced run is not a free one.
func usd(nano *int64) *string { return fmtNano(nano, inference.FormatUSD3) }

// usd6 is usd at six decimals, for the per-lane call costs.
func usd6(nano *int64) *string { return fmtNano(nano, inference.FormatUSD6) }

func fmtNano(nano *int64, format func(int64) string) *string {
	if nano == nil {
		return nil
	}
	s := format(*nano)
	return &s
}

// teamNamer answers a slug with the team's display name, for the pages that
// build their rows from the store and so know only the slug.
//
// The map is built ONCE per request and read per row, so a name cannot
// change halfway down a response. It is built with one Lookup per enabled
// team, not from a single Runtime snapshot: Name comes from teams.yaml and
// UpdateSettings never touches it, so two teams read a moment apart cannot
// disagree about it.
//
// That is the invariant to keep. Make a display name settable through
// PUT /teams/{slug}/settings and this loop starts reading N independent
// copy-on-write snapshots, and a concurrent write lands between two of them.
//
// A disabled team has no Runtime, so its name comes from teams.yaml via the
// registry; without that the roster mixes names and slugs. A team dropped
// from teams.yaml still owns review_runs rows forever, so the rows outlive
// the config that names them: that miss answers with the slug, which is what
// the logs, the webhook path and team= already print, rather than a blank
// cell.
func (d Deps) teamNamer() func(slug string) string {
	names := map[string]string{}
	enabled, disabled := d.Teams.Status()
	for _, slug := range append(enabled, disabled...) {
		names[slug] = d.Teams.Name(slug)
	}
	return func(slug string) string {
		if name, ok := names[slug]; ok {
			return name
		}
		return slug
	}
}

// Team states. "ready" is not the same claim as "configured": a team can
// pass every startup check and still review nothing, because it owns no
// repositories. Nothing else reports that, and an operator reading a green
// pill beside an idle team has no way to tell the two apart.
const (
	teamReady    = "ready"
	teamNoScope  = "no_repos"
	teamDisabled = "disabled"
)

type liveTeam struct {
	Slug string `json:"slug"`
	// Name is the display name from teams.yaml, defaulted to the slug when
	// the team has none or is no longer configured. The slug stays on the
	// wire beside it: it is the identity the logs and the webhook path use,
	// and the page keys and links off it.
	Name string `json:"name"`
	PRs  int    `json:"prs"`
	// LastReviewed is the last success. LastRun is the last run of any
	// outcome, which is what "run" means on every page; the two differ
	// exactly when the latest run was skipped or failed, and showing only
	// the success under "last run" hid that.
	LastReviewed  *time.Time `json:"last_reviewed"`
	LastRun       time.Time  `json:"last_run"`
	LastOutcome   string     `json:"last_outcome"`
	LastReason    string     `json:"last_reason,omitempty"`
	LastReasonMsg string     `json:"last_reason_label,omitempty"`
}

// scopeSize counts the repositories a team owns.
//
// 0 means no projects AND no repos: the team reviews nothing, whatever else
// is configured. -1 means at least one whole-project claim, which covers
// every repo in that project, now and every one added later; that is
// unbounded coverage, not a count, and returning a number for it would be a
// guess that goes stale the moment a repo is added.
func scopeSize(scopes []config.ProjectScope) int {
	n := 0
	for _, sc := range scopes {
		if len(sc.Repos) == 0 {
			return -1
		}
		n += len(sc.Repos)
	}
	return n
}

// teamState folds the startup verdict and the team's scope into one pill.
func teamState(enabled bool, repos int) string {
	if !enabled {
		return teamDisabled
	}
	if repos == 0 {
		return teamNoScope
	}
	return teamReady
}

type liveItem struct {
	Tag string `json:"tag"`
	// Team is the slug; TeamName is what the page prints.
	Team     string    `json:"team"`
	TeamName string    `json:"team_name"`
	Kind     string    `json:"kind,omitempty"`
	Since    time.Time `json:"since"`
	WaitedMS int64     `json:"waited_ms,omitempty"`
}

type liveBody struct {
	PoolCapacity int        `json:"pool_capacity"`
	PoolPerTeam  int        `json:"pool_per_team"`
	Staged       int        `json:"staged"`
	Depth        int        `json:"depth"`
	Running      []liveItem `json:"running"`
	Waiting      []liveItem `json:"waiting"`
	Teams        []liveTeam `json:"teams"`
	// BitbucketURL is the instance's Bitbucket base, so the page can turn a
	// PROJECT/repo#id tag into a link. The browser has no other way to know
	// it: BITBUCKET_URL is read in this process and the SPA is static files.
	// Empty when unset, and the page then renders the tag as plain text.
	BitbucketURL string `json:"bitbucket_url"`
}

// live is the "what is going on right now" panel.
func (d Deps) live(w http.ResponseWriter, r *http.Request) {
	snap := d.Dashboard.Snapshot()
	nameOf := d.teamNamer()

	body := liveBody{
		PoolCapacity: snap.Capacity,
		PoolPerTeam:  snap.PerTeam,
		Staged:       snap.Staged,
		Depth:        snap.Depth,
		Running:      make([]liveItem, 0, len(snap.Running)),
		Waiting:      make([]liveItem, 0, len(snap.Waiting)),
		BitbucketURL: d.BitbucketURL,
	}
	for _, it := range snap.Running {
		body.Running = append(body.Running, liveItem{
			Tag: it.Key.Tag(), Team: it.Team, TeamName: nameOf(it.Team), Kind: it.Kind,
			Since: it.Since, WaitedMS: it.Waited.Milliseconds(),
		})
	}
	for _, it := range snap.Waiting {
		body.Waiting = append(body.Waiting, liveItem{
			Tag: it.Key.Tag(), Team: it.Team, TeamName: nameOf(it.Team), Since: it.Since,
		})
	}

	// Enabled teams with at least one run, nothing else. A disabled team
	// and one that has never run have nothing live to show; the Teams page
	// lists every team with its state.
	enabled, _ := d.Teams.Status()
	activity := d.activityByTeam(r.Context())

	body.Teams = make([]liveTeam, 0, len(enabled))
	for _, slug := range enabled {
		a, ok := activity[slug]
		if !ok || a.LastRun == nil {
			continue
		}
		body.Teams = append(body.Teams, liveTeam{
			Slug: slug, Name: nameOf(slug), PRs: a.PRs,
			LastReviewed: a.LastReviewed, LastRun: *a.LastRun,
			LastOutcome: a.LastOutcome, LastReason: a.LastReason,
			LastReasonMsg: review.SkipReason(a.LastReason).Label(),
		})
	}

	httpx.WriteJSON(w, http.StatusOK, body)
}

type runRow struct {
	// ID is the attempt id, the run detail page's key.
	ID  int64  `json:"id"`
	Tag string `json:"tag"`
	// Team is the slug the row was stored under; TeamName is what the page
	// prints. These rows outlive teams.yaml, so a name is not always there.
	Team      string    `json:"team"`
	TeamName  string    `json:"team_name"`
	Kind      string    `json:"kind"`
	Outcome   string    `json:"outcome"`
	Reason    string    `json:"reason,omitempty"`
	ReasonMsg string    `json:"reason_label,omitempty"`
	ElapsedMS *int64    `json:"elapsed_ms"`
	Findings  *int      `json:"findings"`
	Tasks     *int      `json:"tasks"`
	Cost      *string   `json:"cost_usd"`
	CreatedAt time.Time `json:"created_at"`
	// Act is what the row is (store.Act*): review, engagement, fix or a
	// SNAPSHOT task. ID is unique within one act only.
	Act string `json:"act"`
	// Detail: an engagement's trigger (mention, reply), a fix's source
	// (finding, answer, conflict). Commit is a committed fix's.
	Detail string  `json:"detail,omitempty"`
	Commit *string `json:"commit,omitempty"`
	// Unpriced: an engagement with a call the gateway did not price; its
	// cost is null then, never the priced part alone.
	Unpriced bool `json:"unpriced,omitempty"`
}

type runsBody struct {
	Runs []runRow `json:"runs"`
	// BitbucketURL as on liveBody: this page polls its own endpoint, so it
	// cannot read the base off the live response.
	BitbucketURL string `json:"bitbucket_url"`
}

// attemptFilter reads ?outcome=. An unknown value is every row rather than an
// error: the route is unauthenticated and read-only, and a mistyped query
// string should show the feed, not a 4xx the page has no way to explain.
func attemptFilter(v string) store.AttemptFilter {
	switch store.AttemptFilter(v) {
	case store.AttemptsFailed:
		return store.AttemptsFailed
	case store.AttemptsSkipped:
		return store.AttemptsSkipped
	default:
		return store.AttemptsAll
	}
}

// runs is the feed: every attempt, including the ones that produced no run.
func (d Deps) runs(w http.ResponseWriter, r *http.Request) {
	limit, _ := strconv.Atoi(r.URL.Query().Get("limit"))
	rows, err := d.DashboardStore.RecentAttempts(
		r.Context(), r.URL.Query().Get("team"),
		attemptFilter(r.URL.Query().Get("outcome")), limit,
	)
	if err != nil {
		httpx.ServerError(w, r, fmt.Errorf("dashboard: RecentAttempts: %w", err), "could not read runs")
		return
	}

	nameOf := d.teamNamer()
	body := runsBody{Runs: make([]runRow, 0, len(rows)), BitbucketURL: d.BitbucketURL}
	for _, a := range rows {
		body.Runs = append(body.Runs, runRow{
			ID: a.ID, Tag: a.Key.Tag(), Team: a.TeamSlug, TeamName: nameOf(a.TeamSlug), Kind: string(a.Kind),
			Outcome: a.Outcome, Reason: a.Reason,
			ReasonMsg: review.SkipReason(a.Reason).Label(),
			ElapsedMS: a.ElapsedMS, Findings: a.Findings, Tasks: a.Tasks,
			Cost: usd(a.CostNanoUSD), CreatedAt: a.CreatedAt,
			Act: a.Act, Detail: a.Detail, Commit: a.Commit, Unpriced: a.Unpriced,
		})
	}
	httpx.WriteJSON(w, http.StatusOK, body)
}

type totalsBody struct {
	Runs             int     `json:"runs"`
	PromptTokens     int64   `json:"prompt_tokens"`
	CachedTokens     int64   `json:"cached_tokens"`
	CompletionTokens int64   `json:"completion_tokens"`
	FindingsPosted   int64   `json:"findings_posted"`
	Cost             *string `json:"cost_usd"`
	// Unpriced is runs the gateway did not price. Reported beside the cost,
	// never inside it.
	Unpriced int `json:"unpriced_runs"`
	// Lines reviewed: what the prompts carried, once per PR (store.Totals).
	LinesAdded   int64 `json:"lines_added"`
	LinesRemoved int64 `json:"lines_removed"`
	// LinesUncounted is runs from before the figure existed: they add no
	// lines, so the page notes the figure reads low.
	LinesUncounted int `json:"lines_uncounted_runs"`
}

type teamTotalsBody struct {
	Team     string `json:"team"`
	TeamName string `json:"team_name"`
	totalsBody
	// Fixes is the team's fix requests in the window: the PR author asked
	// noergler to apply a finding.
	Fixes fixesBody `json:"fixes"`
	// Tasks is the blocking tasks posted on the team's PRs, a review's or
	// a SNAPSHOT task, never among its findings_posted.
	Tasks int `json:"tasks"`
	// Engagements is the comments that tagged noergler or replied to it on
	// the team's PRs, whatever came of them; a fix request is not one.
	Engagements int `json:"engagements"`
}

// fixesBody counts fix requests: committed is the share that landed, the
// outcomes say why the rest did not (store.Fix* values).
type fixesBody struct {
	Requested int               `json:"requested"`
	Committed int               `json:"committed"`
	Outcomes  []fixOutcomeCount `json:"outcomes"`
}

// activityDayBody is one team's acts of one kind on one day
// (store.Activity*): the Activity chart's one series shape.
type activityDayBody struct {
	Day   string `json:"day"`
	Team  string `json:"team"`
	Kind  string `json:"kind"`
	Count int    `json:"count"`
}

type fixOutcomeCount struct {
	Outcome string `json:"outcome"`
	Count   int    `json:"count"`
}

type dayBody struct {
	Day            string  `json:"day"`
	Team           string  `json:"team"`
	Runs           int     `json:"runs"`
	FindingsPosted int64   `json:"findings_posted"`
	Cost           *string `json:"cost_usd"`
	Unpriced       int     `json:"unpriced_runs"`
	// Lines is the day's lines reviewed, added plus removed.
	Lines int64 `json:"lines"`
}

// scanCostDayBody is one team's security scan cost on one day. Its own
// series: never part of the review totals, by_team, daily or previous.
// Cost null when any call of that day was unpriced.
type scanCostDayBody struct {
	Day      string  `json:"day"`
	Team     string  `json:"team"`
	Cost     *string `json:"cost_usd"`
	Unpriced int     `json:"unpriced_calls"`
}

type outcomeDayBody struct {
	Day     string `json:"day"`
	Outcome string `json:"outcome"`
	Count   int    `json:"count"`
}

type breakdownBody struct {
	Outcome string `json:"outcome"`
	Reason  string `json:"reason,omitempty"`
	Label   string `json:"label,omitempty"`
	Count   int    `json:"count"`
}

// findingOutcomeBody is how many findings of one team, severity and
// confidence band ended in one outcome on PRs merged in the window
// (store.Outcome*, store.Band*).
type findingOutcomeBody struct {
	Team     string `json:"team"`
	Severity string `json:"severity"`
	Band     string `json:"confidence_band"`
	Outcome  string `json:"outcome"`
	Count    int    `json:"count"`
}

type prCountsBody struct {
	Reviewed int `json:"reviewed"`
	Seen     int `json:"seen"`
}

type metricsBody struct {
	Since time.Time `json:"since"`
	// Until is the exclusive end of the window, so the page can lay out a
	// month's days without deciding where the month ends itself.
	Until time.Time `json:"until"`
	// LeadSince is where daily and daily_attempts start: trendLead days
	// before Since, so the page's 7-day trend has a full week behind the
	// window's first day. Everything else covers [Since, Until).
	LeadSince time.Time `json:"lead_since"`
	// Window is "month" or "rolling", so the page can title itself honestly
	// rather than assuming which one it asked for.
	Window string     `json:"window"`
	Totals totalsBody `json:"totals"`
	// PRs counts pull requests, not runs: reviewed got at least one LLM
	// review back, seen is every PR noergler touched in the window. Top
	// level, because totalsBody is shared with by_team.
	PRs       prCountsBody     `json:"prs"`
	ByTeam    []teamTotalsBody `json:"by_team"`
	Daily     []dayBody        `json:"daily"`
	Attempts  []outcomeDayBody `json:"daily_attempts"`
	Breakdown []breakdownBody  `json:"breakdown"`
	// Activity is noergler's acts per day, team and kind over the window,
	// each act under one kind; days, teams and kinds without one are absent.
	Activity []activityDayBody `json:"activity_daily"`
	// Previous is the window before this one, cut at the same time of day
	// (now minus the window's length): a whole day against today's few
	// hours read every tile as a drop. Null for the month window, whose
	// previous month is whole against a partial one, and when the window
	// before starts ahead of the instance's first row.
	Previous *previousBody `json:"previous"`
	// FindingOutcomes is what became of the findings of PRs merged in the
	// window; rows without a finding are absent.
	FindingOutcomes []findingOutcomeBody `json:"finding_outcomes"`
	// ScanDaily is the security scan's cost per day and team, from
	// lead_since like daily. Never summed into any figure above.
	ScanDaily []scanCostDayBody `json:"scan_daily"`
}

type previousBody struct {
	Since  time.Time    `json:"since"`
	Until  time.Time    `json:"until"`
	Totals totalsBody   `json:"totals"`
	PRs    prCountsBody `json:"prs"`
}

func toTotals(t store.Totals) totalsBody {
	return totalsBody{
		Runs: t.Runs, PromptTokens: t.PromptTokens, CachedTokens: t.CachedTokens,
		CompletionTokens: t.CompletionTokens, FindingsPosted: t.FindingsPosted,
		Cost: usd(t.CostNanoUSD), Unpriced: t.Unpriced,
		LinesAdded: t.LinesAdded, LinesRemoved: t.LinesRemoved, LinesUncounted: t.LinesUncounted,
	}
}

// monthStart is midnight on the first of the month that t falls in, in t's
// location. The metrics handler passes UTC: the DB session is pinned to UTC
// (store.openConfig), so date_trunc buckets and these windows agree. The
// image ships no tzdata, so a "local" month was UTC in production anyway.
func monthStart(t time.Time) time.Time {
	return time.Date(t.Year(), t.Month(), 1, 0, 0, 0, 0, t.Location())
}

// dayStart is midnight on t's own day, in t's location.
//
// NOT time.Truncate(24h): that works on absolute time since the epoch, so it
// lands on UTC midnight whatever the location, which disagrees with
// monthStart above for any location but UTC.
func dayStart(t time.Time) time.Time {
	return time.Date(t.Year(), t.Month(), t.Day(), 0, 0, 0, 0, t.Location())
}

// activityByTeam is the per-team history the live panel and the roster show
// beside a team's state.
//
// It degrades rather than failing the request: the queue and the registry are
// in memory and always answer, so a DB hiccup should cost the history and not
// the panel an operator opened to see what is running. But it LOGS: the same
// read failing silently meant every team showed "0 PRs, never" with nothing
// anywhere to say why.
func (d Deps) activityByTeam(ctx context.Context) map[string]store.TeamActivity {
	activity := map[string]store.TeamActivity{}
	rows, err := d.DashboardStore.ActivityByTeam(ctx)
	if err != nil {
		d.Log.ErrorContext(ctx, "dashboard: ActivityByTeam failed, reporting teams without history: "+err.Error())
		return activity
	}
	for _, a := range rows {
		activity[a.TeamSlug] = a
	}
	return activity
}

// almanachIgnoredWindow is how far back the Teams page counts notes
// Almanach answered "ignored".
const almanachIgnoredWindow = 7 * 24 * time.Hour

// almanachIgnored is the per-team count of ignored notes in the window,
// failing open like activityByTeam: the roster answers, the count is
// missing, and the log says why.
func (d Deps) almanachIgnored(ctx context.Context) map[string]int {
	counts, err := d.DashboardStore.AlmanachIgnoredByTeam(ctx, time.Now().Add(-almanachIgnoredWindow))
	if err != nil {
		d.Log.ErrorContext(ctx, "dashboard: AlmanachIgnoredByTeam failed, reporting teams without the count: "+err.Error())
		return map[string]int{}
	}
	return counts
}

// trendLead is how many days before the window the daily series reach back:
// a 7-day trailing mean needs six earlier days for the window's first.
const trendLead = 6

// metrics is spend and throughput over a window.
//
// ?days=N is a rolling window of N days, today included. The metrics page,
// its only caller, asks for 30 by default, 7 or 90 on request (user's
// call): a trend that reads the same on the 1st as on the 30th, at the
// price of a cost figure that no longer matches the monthly bill. N
// outside 1..90 falls back to 14: an unbounded window would seq-scan
// however much history exists.
//
// Absent means the current calendar month, the window a key's spend is
// budgeted and invoiced in. No page asks for it; kept as the one window
// whose cost matches the bill.
func (d Deps) metrics(w http.ResponseWriter, r *http.Request) {
	now := time.Now().UTC()
	since := monthStart(now)
	days := 0
	if raw := r.URL.Query().Get("days"); raw != "" {
		days, _ = strconv.Atoi(raw)
		if days <= 0 || days > 90 {
			days = 14
		}
		since = dayStart(now.AddDate(0, 0, -(days - 1)))
	}
	ctx := r.Context()

	failed := func(what string, err error) bool {
		if err == nil {
			return false
		}
		httpx.ServerError(w, r, fmt.Errorf("dashboard: %s: %w", what, err), "could not read metrics")
		return true
	}
	st := d.DashboardStore
	totals, err := st.TotalsSince(ctx, since)
	if failed("TotalsSince", err) {
		return
	}
	byTeam, err := st.TotalsByTeam(ctx, since)
	if failed("TotalsByTeam", err) {
		return
	}
	reviewedPRs, seenPRs, err := st.PRCountsSince(ctx, since)
	if failed("PRCountsSince", err) {
		return
	}
	var previous *previousBody
	p := previousBody{Since: since.AddDate(0, 0, -days), Until: now.AddDate(0, 0, -days)}
	// A previous window reaching back before the instance's first row
	// holds only its last few days: every tile would read a surge.
	whole := false
	if days > 0 {
		first, err := st.FirstActivity(ctx)
		if failed("FirstActivity", err) {
			return
		}
		whole = first != nil && !first.After(p.Since)
	}
	if whole {
		prevTotals, err := st.TotalsBetween(ctx, p.Since, p.Until)
		if failed("TotalsBetween", err) {
			return
		}
		p.PRs.Reviewed, p.PRs.Seen, err = st.PRCountsBetween(ctx, p.Since, p.Until)
		if failed("PRCountsBetween", err) {
			return
		}
		p.Totals = toTotals(prevTotals)
		previous = &p
	}
	// The daily series start trendLead days early: the page's 7-day trend
	// needs the six days before the window's first, or its line would start
	// a week late. Totals, breakdown and PR counts stay on the window.
	leadSince := since.AddDate(0, 0, -trendLead)
	daily, err := st.DailyByTeam(ctx, leadSince)
	if failed("DailyByTeam", err) {
		return
	}
	attempts, err := st.DailyAttempts(ctx, leadSince)
	if failed("DailyAttempts", err) {
		return
	}
	scanCost, err := st.DailyScanCost(ctx, leadSince)
	if failed("DailyScanCost", err) {
		return
	}
	breakdown, err := st.OutcomeBreakdown(ctx, since)
	if failed("OutcomeBreakdown", err) {
		return
	}
	fixCounts, err := st.FixCountsSince(ctx, since)
	if failed("FixCountsSince", err) {
		return
	}
	// Per team: the columns, outcomes on hover, in outcome order. The
	// chart's per-day series is the activity read below.
	fixes := map[string]*fixesBody{}
	outcomes := map[string]map[string]int{}
	for _, c := range fixCounts {
		f := fixes[c.TeamSlug]
		if f == nil {
			f = &fixesBody{Outcomes: []fixOutcomeCount{}}
			fixes[c.TeamSlug], outcomes[c.TeamSlug] = f, map[string]int{}
		}
		f.Requested += c.Count
		if c.Outcome == store.FixCommitted {
			f.Committed += c.Count
		}
		outcomes[c.TeamSlug][c.Outcome] += c.Count
	}
	for slug, byOutcome := range outcomes {
		names := make([]string, 0, len(byOutcome))
		for o := range byOutcome {
			names = append(names, o)
		}
		slices.Sort(names)
		for _, o := range names {
			fixes[slug].Outcomes = append(fixes[slug].Outcomes, fixOutcomeCount{Outcome: o, Count: byOutcome[o]})
		}
	}
	acts, err := st.ActivitySince(ctx, since)
	if failed("ActivitySince", err) {
		return
	}
	activity := make([]activityDayBody, 0, len(acts))
	tasks, engagements := map[string]int{}, map[string]int{}
	for _, c := range acts {
		activity = append(activity, activityDayBody{Day: c.Day.UTC().Format(time.DateOnly), Team: c.TeamSlug,
			Kind: c.Kind, Count: c.Count})
		switch c.Kind {
		case store.ActivityTask:
			tasks[c.TeamSlug] += c.Count
		case store.ActivityEngagement:
			engagements[c.TeamSlug] += c.Count
		}
	}

	outcomeCounts, err := st.FindingOutcomesSince(ctx, since)
	if failed("FindingOutcomesSince", err) {
		return
	}
	findingOutcomes := make([]findingOutcomeBody, 0, len(outcomeCounts))
	for _, c := range outcomeCounts {
		findingOutcomes = append(findingOutcomes, findingOutcomeBody{Team: c.TeamSlug, Severity: c.Severity,
			Band: c.Band, Outcome: c.Outcome, Count: c.Count})
	}

	window := "month"
	until := monthStart(now).AddDate(0, 1, 0)
	if r.URL.Query().Get("days") != "" {
		window = "rolling"
		until = dayStart(now.AddDate(0, 0, 1))
	}

	body := metricsBody{
		Since:     since,
		LeadSince: leadSince,
		Until:     until,
		Window:    window,
		Totals:    toTotals(totals),
		PRs:       prCountsBody{Reviewed: reviewedPRs, Seen: seenPRs},
		ByTeam:    make([]teamTotalsBody, 0, len(byTeam)),
		Daily:     make([]dayBody, 0, len(daily)),
		Attempts:  make([]outcomeDayBody, 0, len(attempts)),
		Breakdown: make([]breakdownBody, 0, len(breakdown)),
		Activity:  activity,
		Previous:  previous,

		FindingOutcomes: findingOutcomes,
		ScanDaily:       make([]scanCostDayBody, 0, len(scanCost)),
	}
	for _, b := range scanCost {
		body.ScanDaily = append(body.ScanDaily, scanCostDayBody{
			Day: b.Day.UTC().Format(time.DateOnly), Team: b.TeamSlug,
			Cost: usd(b.CostNanoUSD), Unpriced: b.Unpriced,
		})
	}
	nameOf := d.teamNamer()
	row := func(slug string, t store.Totals) teamTotalsBody {
		f := fixesBody{Outcomes: []fixOutcomeCount{}}
		if c := fixes[slug]; c != nil {
			f = *c
		}
		return teamTotalsBody{Team: slug, TeamName: nameOf(slug), totalsBody: toTotals(t), Fixes: f,
			Tasks: tasks[slug], Engagements: engagements[slug]}
	}
	listed := map[string]bool{}
	for _, t := range byTeam {
		body.ByTeam = append(body.ByTeam, row(t.TeamSlug, t.Totals))
		listed[t.TeamSlug] = true
	}
	// A team whose only activity in the window was no run of its own (a fix
	// request on a PR reviewed earlier) still shows it, with zero totals.
	var rest []string
	for _, slug := range slices.Concat(slices.Collect(maps.Keys(fixes)), slices.Collect(maps.Keys(tasks)),
		slices.Collect(maps.Keys(engagements))) {
		if !listed[slug] {
			rest = append(rest, slug)
			listed[slug] = true
		}
	}
	slices.Sort(rest)
	for _, slug := range rest {
		body.ByTeam = append(body.ByTeam, row(slug, store.Totals{}))
	}
	for _, b := range daily {
		body.Daily = append(body.Daily, dayBody{
			Day: b.Day.UTC().Format(time.DateOnly), Team: b.TeamSlug,
			Runs: b.Runs, FindingsPosted: b.FindingsPosted,
			Cost: usd(b.CostNanoUSD), Unpriced: b.Unpriced, Lines: b.Lines,
		})
	}
	for _, b := range attempts {
		body.Attempts = append(body.Attempts, outcomeDayBody{
			Day: b.Day.UTC().Format(time.DateOnly), Outcome: b.Outcome, Count: b.Count,
		})
	}
	for _, c := range breakdown {
		e := breakdownBody{Outcome: c.Outcome, Reason: c.Reason, Count: c.Count}
		if c.Reason != "" {
			e.Label = review.SkipReason(c.Reason).Label()
		}
		body.Breakdown = append(body.Breakdown, e)
	}
	httpx.WriteJSON(w, http.StatusOK, body)
}

type claimBody struct {
	Project string `json:"project"`
	Repo    string `json:"repo,omitempty"`
}

type teamBody struct {
	Slug    string `json:"slug"`
	Name    string `json:"name"`
	Enabled bool   `json:"enabled"`
	State   string `json:"state"`
	Repos   int    `json:"repos"`
	PRs     int    `json:"prs"`
	// Same split as liveTeam: last success, and last run of any outcome.
	LastReviewed *time.Time  `json:"last_reviewed"`
	LastRun      *time.Time  `json:"last_run"`
	Claims       []claimBody `json:"claims"`
	// COUNTS, not names. The author lists are Bitbucket usernames, and this
	// route is unauthenticated and cross-team: serving them here would hand
	// out a roster of who works on what, on the same response that
	// deliberately withholds a team's disable reason. A count still answers
	// "is this team configured"; the names stay on the team's own
	// authenticated /teams/{slug} route.
	AutoReviewAuthors int `json:"auto_review_authors"`
	IgnoreAuthors     int `json:"ignore_authors"`
	// exclude_repos stays whole: a repo glob is not a person.
	ExcludeRepos []string `json:"exclude_repos"`
	// The branch globs likewise: names of branches, not of people.
	ExcludeSourceBranches []string `json:"exclude_source_branches"`
	ExcludeTargetBranches []string `json:"exclude_target_branches"`
	// AgentsMDName is the file the team keeps its review rules under (a
	// file name, not a person). Absent for a disabled team.
	AgentsMDName string `json:"agents_md_name,omitempty"`
	// Model is the started client's label, `<profile>-<effort>`, the string
	// every run records and the PR summary prints, so it is public already.
	// The profile id, never the gateway alias: that is the operator's private
	// naming. Absent for a disabled team, which has no client: its configured
	// model may be the very thing that disabled it.
	Model string `json:"model,omitempty"`
	// ModelSource is "team" when teams.yaml gives the team a model or effort
	// other than the instance's, else "default". Absent with Model.
	ModelSource string `json:"model_source,omitempty"`
	// Riptide is the forwarding state as of the last call (the startup ping,
	// then each emit), a fixed word (off, ok, failing, rejected), never
	// the URL. Absent for a disabled team.
	Riptide string `json:"riptide,omitempty"`
	// Almanach is the note feed's state, the same fixed words as Riptide:
	// off without an almanach block, else as of the last call (the startup
	// ping, then each note). Absent for a disabled team.
	Almanach string `json:"almanach,omitempty"`
	// AlmanachIgnored7d counts the team's notes Almanach answered 202
	// "ignored" in the last 7 days (repo not one of its source
	// repositories): taken, so the feed reads ok, yet kept by neither side.
	// A count, never a repo name. Absent when none, or the feed is off.
	AlmanachIgnored7d int `json:"almanach_ignored_7d,omitempty"`
	// Which Bitbucket and Jira accounts the team works with, as on its own
	// GET /teams/{slug}: source, the bot it is mentioned as, and the fixed
	// health status of an own account. Never a reason or a token: a reason
	// can name an env var, and this route is unauthenticated. Null for a
	// disabled team, which has no accounts running.
	BitbucketAccount *bitbucketAccountView `json:"bitbucket_account"`
	JiraAccount      *jiraAccountView      `json:"jira_account"`
	// SecurityScan is the daily security scan's state and figures. Counts
	// and repo names only, never a finding's text, an end reason or a file
	// name: this route is unauthenticated. Its cost is the scan's alone,
	// never part of any team total.
	SecurityScan securityScanBody `json:"security_scan"`
}

// Security scan states, fixed words.
const (
	scanOff          = "off"
	scanOn           = "on"
	scanNoPermission = "no_permission"
)

// scanWindow is how far back the scan counters and cost reach; scanRecent
// how many scan days the roster lists.
const (
	scanWindow = 30 * 24 * time.Hour
	scanRecent = 10
)

type securityScanBody struct {
	// Status: off (switch off or team disabled), on, or no_permission (the
	// last scan could not open its report PR).
	Status string `json:"status"`
	// LastDay is the latest scan day, YYYY-MM-DD; null before the first.
	LastDay *string        `json:"last_day"`
	Counts  scanCountsBody `json:"counts"`
	// Cost30d is the scan calls' cost over the window; null = no priced
	// call, never "0.000" for an unpriced one.
	Cost30d  *string `json:"cost_30d_usd"`
	Unpriced int     `json:"unpriced_calls"`
	// Recent is the latest scan days, newest first, at most scanRecent.
	Recent []scanDayBody `json:"recent"`
}

type scanCountsBody struct {
	Critical    int `json:"critical"`
	NotCritical int `json:"not_critical"`
	Dropped     int `json:"dropped"`
}

type scanDayBody struct {
	Day          string `json:"day"`
	Project      string `json:"project"`
	Repo         string `json:"repo"`
	FilesScanned int    `json:"files_scanned"`
	FilesTotal   int    `json:"files_total"`
	Critical     int    `json:"critical"`
	// PRURL links the scan PR; null without one.
	PRURL *string `json:"pr_url"`
}

// scanBody renders one team's scan block from its switch, its summary and
// its recent days.
func scanBody(on bool, sum store.ScanSummary, days []store.ScanDayRow, bitbucketURL string) securityScanBody {
	b := securityScanBody{
		Status:   scanOff,
		Counts:   scanCountsBody{Critical: sum.Critical, NotCritical: sum.NotCritical, Dropped: sum.Dropped},
		Cost30d:  usd(sum.CostNanoUSD),
		Unpriced: sum.Unpriced,
		Recent:   []scanDayBody{},
	}
	switch {
	case !on:
	case sum.NoPermission:
		b.Status = scanNoPermission
	default:
		b.Status = scanOn
	}
	if sum.LastDay != nil {
		s := sum.LastDay.UTC().Format(time.DateOnly)
		b.LastDay = &s
	}
	for _, d := range days {
		// A day without a scan has nothing to list.
		if d.Project == "" || len(b.Recent) == scanRecent {
			continue
		}
		row := scanDayBody{
			Day: d.Day.UTC().Format(time.DateOnly), Project: d.Project, Repo: d.Repo,
			FilesScanned: d.FilesScanned, FilesTotal: d.FilesTotal, Critical: d.Critical,
		}
		// No base, no link: a relative URL would point into the dashboard.
		if d.PRID != nil && bitbucketURL != "" {
			u := fmt.Sprintf("%s/projects/%s/repos/%s/pull-requests/%d",
				bitbucketURL, url.PathEscape(d.Project), url.PathEscape(d.Repo), *d.PRID)
			row.PRURL = &u
		}
		b.Recent = append(b.Recent, row)
	}
	return b
}

type teamsBody struct {
	Teams []teamBody `json:"teams"`
}

// teamsView is the roster: who is configured, what they own, how they are set
// up. Settings are already served per team to their own owner; here they are
// read across teams, which is the whole point of an operator view.
func (d Deps) teamsView(w http.ResponseWriter, r *http.Request) {
	enabled, disabled := d.Teams.Status()
	ctx := r.Context()

	activity := d.activityByTeam(ctx)
	// Read once, and only when a team's feed is on: most instances run
	// without Almanach, and their roster polls need not touch its table.
	var ignored map[string]int
	ignoredOf := func(slug string) int {
		if ignored == nil {
			ignored = d.almanachIgnored(ctx)
		}
		return ignored[slug]
	}
	// The scan summary: one read for every team, on the first enabled one.
	// A store error degrades like the neighbours: status from the switch,
	// zero counters, logged once. Recent days stop being read after the
	// first failure, so a down store costs one log line, not one per team.
	var scans map[string]store.ScanSummary
	scanOf := func(slug string) store.ScanSummary {
		if scans == nil {
			var err error
			if scans, err = d.DashboardStore.ScanSummaryByTeam(ctx, time.Now().Add(-scanWindow)); err != nil {
				d.Log.ErrorContext(ctx, "dashboard: ScanSummaryByTeam failed, reporting teams without scan figures: "+err.Error())
			}
			if scans == nil { // failed, or a store answering nil: read once all the same
				scans = map[string]store.ScanSummary{}
			}
		}
		return scans[slug]
	}
	recentFailed := false
	recentOf := func(slug string) []store.ScanDayRow {
		if recentFailed {
			return nil
		}
		days, err := d.DashboardStore.RecentScanDays(ctx, slug, scanRecent)
		if err != nil {
			recentFailed = true
			d.Log.ErrorContext(ctx, "dashboard: RecentScanDays failed, reporting teams without recent scans: "+err.Error())
			return nil
		}
		return days
	}

	body := teamsBody{Teams: make([]teamBody, 0, len(enabled)+len(disabled))}
	add := func(slug string, isEnabled bool) {
		t := teamBody{
			// Name comes from the registry for a disabled team, which has no
			// snapshot; the snapshot below overwrites it for an enabled one.
			Slug: slug, Name: d.Teams.Name(slug), Enabled: isEnabled,
			Claims:                []claimBody{},
			ExcludeRepos:          []string{},
			ExcludeSourceBranches: []string{},
			ExcludeTargetBranches: []string{},
			// A disabled team runs no scan: off, zero figures.
			SecurityScan: securityScanBody{Status: scanOff, Recent: []scanDayBody{}},
		}
		if a, ok := activity[slug]; ok {
			t.PRs, t.LastReviewed, t.LastRun = a.PRs, a.LastReviewed, a.LastRun
		}
		// ONE Runtime snapshot per team per request: Runtime is
		// copy-on-write behind an atomic.Pointer, so reading Team() twice
		// would let a concurrent settings write land between the two and
		// report a team that never existed in that combination.
		if rt, _, ok := d.Teams.Lookup(slug); ok && rt != nil {
			if team := rt.Team(); team != nil {
				if team.Name != "" {
					t.Name = team.Name
				}
				t.AutoReviewAuthors = len(team.Review.AutoReviewAuthors)
				t.IgnoreAuthors = len(team.Review.IgnoreAuthors)
				t.ExcludeRepos = append(t.ExcludeRepos, team.Review.ExcludeRepos...)
				t.ExcludeSourceBranches = append(t.ExcludeSourceBranches, team.Review.ExcludeSourceBranches...)
				t.ExcludeTargetBranches = append(t.ExcludeTargetBranches, team.Review.ExcludeTargetBranches...)
				t.AgentsMDName = cmp.Or(team.Review.AgentsMDName, config.DefaultAgentsMDName)
				if rt.LLM != nil {
					t.Model = rt.LLM.Label()
					t.ModelSource = "default"
					if team.OwnModel {
						t.ModelSource = "team"
					}
				}
				t.Riptide = rt.Riptide.Status()
				t.Almanach = rt.Almanach.Status()
				if t.Almanach != almanach.StatusOff {
					t.AlmanachIgnored7d = ignoredOf(slug)
				}
				bv, jv := accountViews(rt, d.BotUsername)
				t.BitbucketAccount, t.JiraAccount = &bv, &jv
				// The switch off the same snapshot; recent days only for a
				// team that scans or once did.
				sum := scanOf(slug)
				var days []store.ScanDayRow
				if team.Review.SecurityScan || sum.LastDay != nil {
					days = recentOf(slug)
				}
				t.SecurityScan = scanBody(team.Review.SecurityScan, sum, days, d.BitbucketURL)
				// A scope with no repo list is the whole project; one repo
				// per claim row otherwise, so the page can show what a team
				// actually owns rather than a project it half-owns.
				t.Repos = scopeSize(team.Projects)
				for _, sc := range team.Projects {
					if len(sc.Repos) == 0 {
						t.Claims = append(t.Claims, claimBody{Project: sc.Key})
						continue
					}
					for _, repo := range sc.Repos {
						t.Claims = append(t.Claims, claimBody{Project: sc.Key, Repo: repo})
					}
				}
			}
		}
		t.State = teamState(isEnabled, t.Repos)
		body.Teams = append(body.Teams, t)
	}
	for _, slug := range enabled {
		add(slug, true)
	}
	for _, slug := range disabled {
		add(slug, false)
	}
	httpx.WriteJSON(w, http.StatusOK, body)
}
