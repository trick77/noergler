package store

import (
	"context"
	"testing"
	"time"
)

func attempt(t *testing.T, s *Store, k PRKey, outcome, reason string, runID *int64) {
	t.Helper()
	ms := int64(1500)
	_, err := s.InsertAttempt(context.Background(), Attempt{
		Key: k, TeamSlug: "platform", Kind: RunAuto,
		Outcome: outcome, Reason: reason, ElapsedMS: &ms, RunID: runID,
	})
	if err != nil {
		t.Fatal(err)
	}
}

// The feed's whole reason for existing: a failure and a skip write no run
// row, so before this table they were invisible to everything but the log.
// Failed is "not ok and not skipped", so an outcome a newer binary writes is
// still a failure. ON DELETE SET NULL, not CASCADE: deleting a PR's runs
// must not erase the record that the attempt happened.
func TestRecentAttempts(t *testing.T) {
	t.Parallel()
	s := testStore(t)
	ctx := context.Background()
	if _, err := s.InsertAttempt(ctx, Attempt{Key: PRKey{Project: "PAY", Repo: "ledger", PRID: 1},
		TeamSlug: "payments", Kind: RunAuto, Outcome: "ok"}); err != nil {
		t.Fatal(err)
	}
	prID := upsert(t, s, key, "c1")
	runID := run(t, s, prID, "c1", nano(2_000_000_000), "gpt-5.5")
	attempt(t, s, key, "ok", "", &runID)
	attempt(t, s, key, "timed_out", "", nil)
	attempt(t, s, key, "unparseable", "", nil)
	attempt(t, s, key, "skipped", "head_unchanged", nil)

	rows, err := s.RecentAttempts(ctx, "platform", AttemptsAll, 50)
	if err != nil || len(rows) != 4 {
		t.Fatalf("rows = %+v, %v, want the 4 platform ones", rows, err)
	}
	// Newest first.
	if rows[0].Outcome != "skipped" || rows[0].Reason != "head_unchanged" {
		t.Errorf("newest row = %+v, want the skip", rows[0])
	}
	var ok AttemptRow
	for _, r := range rows {
		if r.Outcome == "ok" {
			ok = r
		}
	}
	// The join carries the run's figures onto the successful attempt.
	if ok.Findings == nil || *ok.Findings != 2 || ok.CostNanoUSD == nil || *ok.CostNanoUSD != 2_000_000_000 || ok.Key != key {
		t.Errorf("ok row = %+v, want the joined run's findings and cost", ok)
	}
	for filter, want := range map[AttemptFilter]int{AttemptsFailed: 2, AttemptsSkipped: 1} {
		if got, err := s.RecentAttempts(ctx, "platform", filter, 50); err != nil || len(got) != want {
			t.Errorf("%q returned %d rows, %v, want %d", filter, len(got), err, want)
		}
	}
	if all, _ := s.RecentAttempts(ctx, "", AttemptsAll, 50); len(all) != 5 {
		t.Errorf("unfiltered rows = %d, want 5", len(all))
	}

	if _, err := s.pool.Exec(ctx, `DELETE FROM review_runs WHERE id = $1`, runID); err != nil {
		t.Fatal(err)
	}
	rows, _ = s.RecentAttempts(ctx, "platform", AttemptsAll, 50)
	if len(rows) != 4 {
		t.Fatalf("rows = %d after the run's delete, want the attempts to survive", len(rows))
	}
	for _, r := range rows {
		if r.RunID != nil {
			t.Errorf("run id = %v, want nil once the run is gone", r.RunID)
		}
	}
}

// The limit is clamped, so a caller cannot ask for the whole table and a
// zero still means "a sensible page" rather than no rows at all.
// 100 is a ceiling, not a default a caller can raise: the rows are served
// unauthenticated and the page shows a window, not an archive.
func TestRecentAttemptsCapsTheLimitAtAHundred(t *testing.T) {
	t.Parallel()
	s := testStore(t)
	ctx := context.Background()
	upsert(t, s, key, "c1")
	for range maxAttempts + 1 {
		attempt(t, s, key, "ok", "", nil)
	}
	for _, limit := range []int{0, maxAttempts + 1} {
		if rows, err := s.RecentAttempts(ctx, "", AttemptsAll, limit); err != nil || len(rows) != maxAttempts {
			t.Errorf("limit %d returned %d rows, %v, want %d", limit, len(rows), err, maxAttempts)
		}
	}
	if rows, _ := s.RecentAttempts(ctx, "", AttemptsAll, 7); len(rows) != 7 {
		t.Errorf("limit 7 returned %d rows", len(rows))
	}
}

// Skips group by reason; every other outcome groups by itself. A breakdown
// that lumped every skip together would answer the question with the
// question.
func TestOutcomeBreakdownSplitsSkipsByReason(t *testing.T) {
	t.Parallel()
	s := testStore(t)
	upsert(t, s, key, "c1")
	attempt(t, s, key, "skipped", "head_unchanged", nil)
	attempt(t, s, key, "skipped", "head_unchanged", nil)
	attempt(t, s, key, "skipped", "empty_diff", nil)
	attempt(t, s, key, "error", "", nil)

	rows, err := s.OutcomeBreakdown(context.Background(), time.Now().Add(-time.Hour))
	if err != nil {
		t.Fatal(err)
	}
	got := map[string]int{}
	for _, r := range rows {
		got[r.Outcome+"/"+r.Reason] = r.Count
	}
	if got["skipped/head_unchanged"] != 2 || got["skipped/empty_diff"] != 1 || got["error/"] != 1 {
		t.Errorf("breakdown = %v", got)
	}
}

// An unpriced run is not a free run. SUM skips NULLs, so the count of
// unpriced runs is carried separately and never folded into the total as a
// zero; every run unpriced is nil, not zero: "$0.000 spent" and "nothing was
// priced" are different facts.
func TestTotalsKeepsUnpricedRunsOutOfTheCost(t *testing.T) {
	t.Parallel()
	s := testStore(t)
	ctx := context.Background()
	since := time.Now().Add(-time.Hour)
	prID := upsert(t, s, key, "c1")
	run(t, s, prID, "c2", nil, "gpt-5.5")
	if got, err := s.TotalsSince(ctx, since); err != nil || got.CostNanoUSD != nil || got.Unpriced != 1 {
		t.Fatalf("only unpriced = %+v, %v, want nil cost and 1 unpriced", got, err)
	}
	run(t, s, prID, "c1", nano(1_500_000_000), "gpt-5.5")
	run(t, s, prID, "c3", nano(500_000_000), "gpt-5.5")

	got, err := s.TotalsSince(ctx, since)
	if err != nil {
		t.Fatal(err)
	}
	if got.Runs != 3 || got.Unpriced != 1 || got.PromptTokens != 300 {
		t.Errorf("totals = %+v, want 3 runs, 1 unpriced, 300 prompt tokens", got)
	}
	if got.CostNanoUSD == nil || *got.CostNanoUSD != 2_000_000_000 {
		t.Errorf("cost = %v, want 2e9 (the two priced runs only)", got.CostNanoUSD)
	}
}

// A billed call with no run row (unparseable, or stopped by a removed claim)
// is real spend: read off runs alone, the month fell short of the key's
// bill. It adds cost, never a run or an unpriced count. By team groups on
// the authenticated slug, biggest spender first.
func TestSpendIncludesBilledRunlessAttempts(t *testing.T) {
	t.Parallel()
	s := testStore(t)
	ctx := context.Background()
	prID := upsert(t, s, key, "c1")
	run(t, s, prID, "c1", nano(600), "gpt-5.5")
	for _, a := range []Attempt{
		{Key: key, TeamSlug: "platform", Kind: RunAuto, Outcome: "unparseable", CostNanoUSD: nano(400)},
		{Key: key, TeamSlug: "payments", Kind: RunAuto, Outcome: "skipped", Reason: "repo_not_claimed", CostNanoUSD: nano(50)},
		{Key: key, TeamSlug: "platform", Kind: RunAuto, Outcome: "error"},
	} {
		if _, err := s.InsertAttempt(ctx, a); err != nil {
			t.Fatal(err)
		}
	}
	since := time.Now().Add(-time.Hour)

	got, err := s.TotalsSince(ctx, since)
	if err != nil {
		t.Fatal(err)
	}
	if got.Runs != 1 || got.Unpriced != 0 || got.CostNanoUSD == nil || *got.CostNanoUSD != 1050 {
		t.Errorf("totals = %+v, want 1 run, 0 unpriced, cost 1050", got)
	}
	teams, err := s.TotalsByTeam(ctx, since)
	if err != nil {
		t.Fatal(err)
	}
	if len(teams) != 2 || teams[0].TeamSlug != "platform" || *teams[0].CostNanoUSD != 1000 ||
		teams[1].TeamSlug != "payments" || teams[1].Runs != 0 || *teams[1].CostNanoUSD != 50 {
		t.Errorf("by team = %+v", teams)
	}
	daily, err := s.DailyByTeam(ctx, since)
	if err != nil {
		t.Fatal(err)
	}
	var sum int64
	for _, b := range daily {
		sum += *b.CostNanoUSD
	}
	if sum != 1050 {
		t.Errorf("daily cost = %d, want 1050", sum)
	}
}

// Reviewed is PRs with a run, not runs: two pushes on one PR are one PR. A
// skip and a failed LLM call make a PR seen, never reviewed. A run with no
// attempt row (the attempt write fails open) still counts as seen.
func TestPRCountsCountsPRsNotRuns(t *testing.T) {
	t.Parallel()
	s := testStore(t)
	ctx := context.Background()
	prID := upsert(t, s, key, "c1")
	r1 := run(t, s, prID, "c1", nano(1), "gpt-5.5")
	run(t, s, prID, "c2", nano(1), "gpt-5.5")
	attempt(t, s, key, "ok", "", &r1)

	attempt(t, s, PRKey{Project: "PLAT", Repo: "api", PRID: 8}, "skipped", "empty_diff", nil)
	attempt(t, s, PRKey{Project: "PLAT", Repo: "api", PRID: 9}, "timed_out", "", nil)

	unattempted := PRKey{Project: "PLAT", Repo: "web", PRID: 1}
	unattemptedID := upsert(t, s, unattempted, "m1")
	run(t, s, unattemptedID, "m1", nano(1), "gpt-5.5")

	reviewed, seen, err := s.PRCountsSince(ctx, time.Now().Add(-time.Hour))
	if err != nil || reviewed != 2 || seen != 4 {
		t.Errorf("reviewed/seen = %d/%d, %v, want 2/4", reviewed, seen, err)
	}
}

// An instance whose only rows are comment calls (a reply on a PR no review
// ran on) has a first activity: the call's. The Between reads stop at until:
// a run after it belongs to the next window, never to both.
func TestBetweenReadsStopAtUntil(t *testing.T) {
	t.Parallel()
	s := testStore(t)
	ctx := context.Background()
	if first, err := s.FirstActivity(ctx); err != nil || first != nil {
		t.Fatalf("first on an empty store = %v, %v, want nil", first, err)
	}
	prID := upsert(t, s, key, "c1")
	since := time.Now().Add(-time.Hour)
	if err := s.InsertCommentCall(ctx, "platform", key, CallReply, 1, LLMCall{Profile: "p", CostNanoUSD: nano(100)}); err != nil {
		t.Fatal(err)
	}
	if first, err := s.FirstActivity(ctx); err != nil || first == nil || first.Before(since) {
		t.Errorf("first = %v, %v, want the reply call just written", first, err)
	}
	r1 := run(t, s, prID, "c1", nano(5), "gpt-5.5")
	attempt(t, s, key, "ok", "", &r1)

	if tot, err := s.TotalsBetween(ctx, since, time.Now().Add(time.Hour)); err != nil || tot.Runs != 1 {
		t.Errorf("totals = %+v, %v, want 1 run inside the window", tot, err)
	}
	if tot, err := s.TotalsBetween(ctx, since, since.Add(time.Minute)); err != nil || tot.Runs != 0 || tot.CostNanoUSD != nil {
		t.Errorf("totals = %+v, %v, want nothing before the run", tot, err)
	}
	if reviewed, seen, err := s.PRCountsBetween(ctx, since, time.Now().Add(time.Hour)); err != nil || reviewed != 1 || seen != 1 {
		t.Errorf("reviewed/seen = %d/%d, %v, want 1/1", reviewed, seen, err)
	}
	if reviewed, seen, err := s.PRCountsBetween(ctx, since, since.Add(time.Minute)); err != nil || reviewed != 0 || seen != 0 {
		t.Errorf("reviewed/seen = %d/%d, %v, want 0/0 before the run", reviewed, seen, err)
	}
}

// Lines reviewed count once per PR: the first run and the incremental ones
// add lines, a full re-review (mention, rebase) re-reads them and adds
// nothing. A run from before the column (NULL) counts nothing, even as its
// PR's first run, and a later full run on that PR is still a re-review.
func TestLinesReviewedCountOncePerPR(t *testing.T) {
	t.Parallel()
	s := testStore(t)
	ctx := context.Background()
	reviewed := func(prID int64, to string, kind RunKind, incremental bool, added, removed int) int64 {
		t.Helper()
		id, err := s.InsertRun(ctx, Run{PullRequestID: prID, Kind: kind, Incremental: incremental,
			ToCommit: to, ModelLabel: "m", LinesAdded: 99, LinesRemoved: 99,
			ReviewedAdded: added, ReviewedRemoved: removed})
		if err != nil {
			t.Fatal(err)
		}
		return id
	}
	prID := upsert(t, s, key, "c1")
	reviewed(prID, "c1", RunAuto, false, 10, 3)    // first run: counts
	reviewed(prID, "c2", RunAuto, true, 5, 1)      // incremental: counts
	reviewed(prID, "c2", RunMention, false, 15, 4) // mention re-review: not
	reviewed(prID, "c3", RunAuto, false, 15, 4)    // rebase re-review: not

	other := PRKey{Project: "PAY", Repo: "ledger", PRID: 1}
	otherID, err := s.UpsertPullRequest(ctx, PRUpsert{Key: other, TeamSlug: "payments", LastReviewedCommit: str("d1")})
	if err != nil {
		t.Fatal(err)
	}
	old := reviewed(otherID, "d1", RunAuto, false, 7, 7)
	if _, err := s.pool.Exec(ctx, `UPDATE review_runs SET reviewed_lines_added = NULL, reviewed_lines_removed = NULL WHERE id = $1`, old); err != nil {
		t.Fatal(err)
	}
	reviewed(otherID, "d2", RunAuto, true, 2, 0)  // incremental: counts
	reviewed(otherID, "d3", RunAuto, false, 9, 9) // re-review: not

	since := time.Now().Add(-time.Hour)
	got, err := s.TotalsSince(ctx, since)
	if err != nil {
		t.Fatal(err)
	}
	if got.LinesAdded != 17 || got.LinesRemoved != 4 {
		t.Errorf("totals = +%d/-%d, want +17/-4", got.LinesAdded, got.LinesRemoved)
	}
	if got.LinesUncounted != 1 {
		t.Errorf("uncounted runs = %d, want 1 (the NULL row)", got.LinesUncounted)
	}

	teams, err := s.TotalsByTeam(ctx, since)
	if err != nil {
		t.Fatal(err)
	}
	byTeam := map[string]Totals{}
	for _, r := range teams {
		byTeam[r.TeamSlug] = r.Totals
	}
	if p := byTeam["platform"]; p.LinesAdded != 15 || p.LinesRemoved != 4 {
		t.Errorf("platform = +%d/-%d, want +15/-4", p.LinesAdded, p.LinesRemoved)
	}
	if p := byTeam["payments"]; p.LinesAdded != 2 || p.LinesRemoved != 0 {
		t.Errorf("payments = +%d/-%d, want +2/-0", p.LinesAdded, p.LinesRemoved)
	}

	days, err := s.DailyByTeam(ctx, since)
	if err != nil {
		t.Fatal(err)
	}
	var lines int64
	for _, d := range days {
		lines += d.Lines
	}
	if lines != 21 {
		t.Errorf("daily lines = %d, want 21 (the totals' +17/-4)", lines)
	}
}

// The Findings and Unpriced tiles draw from the day buckets. A billed
// run-less attempt or call adds cost to its day, never a finding or an
// unpriced run; an unbilled one is not spend at all. Attempts bucket per
// outcome.
func TestDailySeriesCarryFindingsAndUnpriced(t *testing.T) {
	t.Parallel()
	s := testStore(t)
	ctx := context.Background()
	day := time.Now().UTC().Truncate(24 * time.Hour)
	prID := upsert(t, s, key, "c1")
	run(t, s, prID, "c1", nano(1_000), "gpt-5.5")
	run(t, s, prID, "c2", nil, "gpt-5.5")
	run(t, s, prID, "c3", nil, "gpt-5.5")
	for _, a := range []Attempt{
		{Key: key, TeamSlug: "platform", Kind: RunAuto, Outcome: "unparseable", CostNanoUSD: nano(400)},
		{Key: key, TeamSlug: "platform", Kind: RunAuto, Outcome: "error"},
	} {
		if _, err := s.InsertAttempt(ctx, a); err != nil {
			t.Fatal(err)
		}
	}
	if err := s.InsertCommentCall(ctx, "platform", key, CallReply, 1, LLMCall{Profile: "p", CostNanoUSD: nano(100)}); err != nil {
		t.Fatal(err)
	}

	since := time.Now().Add(-24 * time.Hour)
	days, err := s.DailyByTeam(ctx, since)
	if err != nil {
		t.Fatal(err)
	}
	att, err := s.DailyAttempts(ctx, since)
	if err != nil {
		t.Fatal(err)
	}
	if !time.Now().UTC().Truncate(24 * time.Hour).Equal(day) {
		t.Skip("the inserts crossed midnight UTC")
	}
	if len(days) != 1 {
		t.Fatalf("day buckets = %+v, want 1", days)
	}
	d := days[0]
	if d.Runs != 3 || d.FindingsPosted != 6 || d.Unpriced != 2 {
		t.Errorf("bucket = %+v, want 3 runs, 6 findings, 2 unpriced", d)
	}
	if d.CostNanoUSD == nil || *d.CostNanoUSD != 1_500 {
		t.Errorf("cost = %v, want 1500", d.CostNanoUSD)
	}
	if len(att) != 2 {
		t.Errorf("attempt buckets = %+v, want one per outcome", att)
	}
}

// One row per team ever seen. A success with no attempt row (the write fails
// open, and runs predate the table) is still the team's last run, as an ok.
// A skip newer than the last success is the last run while the success
// stays the last reviewed: one time for both hid it. A team whose every run
// was skipped has no PR row and still a last run; a PR never reviewed still
// lists its team.
func TestActivityByTeam(t *testing.T) {
	t.Parallel()
	s := testStore(t)
	ctx := context.Background()
	infraKey := PRKey{Project: "INFRA", Repo: "tf", PRID: 1}
	infraID, err := s.UpsertPullRequest(ctx, PRUpsert{Key: infraKey, TeamSlug: "infra", LastReviewedCommit: str("c1")})
	if err != nil {
		t.Fatal(err)
	}
	run(t, s, infraID, "c1", nano(1), "gpt-5.5")
	if _, err := s.UpsertPullRequest(ctx, PRUpsert{Key: PRKey{Project: "OPS", Repo: "x", PRID: 1}, TeamSlug: "ops"}); err != nil {
		t.Fatal(err)
	}
	if _, err := s.InsertAttempt(ctx, Attempt{Key: PRKey{Project: "PAY", Repo: "ledger", PRID: 1}, TeamSlug: "payments",
		Kind: RunAuto, Outcome: "skipped", Reason: "not_auto_review_author"}); err != nil {
		t.Fatal(err)
	}
	prID := upsert(t, s, key, "c1")
	runID := run(t, s, prID, "c1", nano(1), "gpt-5.5")
	attempt(t, s, key, "ok", "", &runID)
	attempt(t, s, key, "skipped", "head_unchanged", nil)
	// Pinned apart: two inserts in a row can share a timestamp.
	if _, err := s.pool.Exec(ctx, `UPDATE review_attempts SET created_at = now() + interval '1 minute'
		WHERE outcome = 'skipped' AND team_slug = 'platform'`); err != nil {
		t.Fatal(err)
	}

	rows, err := s.ActivityByTeam(ctx)
	if err != nil {
		t.Fatal(err)
	}
	by := map[string]TeamActivity{}
	for _, r := range rows {
		by[r.TeamSlug] = r
	}
	if len(rows) != 4 {
		t.Fatalf("rows = %+v, want one per team", rows)
	}
	if a := by["infra"]; a.PRs != 1 || a.LastReviewed == nil || a.LastRun == nil || !a.LastRun.Equal(*a.LastReviewed) || a.LastOutcome != "ok" {
		t.Errorf("infra = %+v, want the success as both last reviewed and last run", a)
	}
	if a := by["platform"]; a.LastReviewed == nil || a.LastRun == nil || !a.LastRun.After(*a.LastReviewed) ||
		a.LastOutcome != "skipped" || a.LastReason != "head_unchanged" {
		t.Errorf("platform = %+v, want the skip as last run, newer than the last review", a)
	}
	if a := by["payments"]; a.PRs != 0 || a.LastReviewed != nil || a.LastRun == nil || a.LastOutcome != "skipped" {
		t.Errorf("payments = %+v, want 0 PRs, never reviewed, last run a skip", a)
	}
	if a := by["ops"]; a.PRs != 1 || a.LastRun != nil || a.LastReviewed != nil {
		t.Errorf("ops = %+v, want its PR, no last run and no last review", a)
	}
}

// Midnight of the window's first day in now's location, today included.
func TestDaysWindowStart(t *testing.T) {
	t.Parallel()
	zurich, err := time.LoadLocation("Europe/Zurich")
	if err != nil {
		t.Skip(err)
	}
	for _, c := range []struct {
		now  time.Time
		days int
		want time.Time
	}{
		{time.Date(2026, 12, 18, 15, 4, 0, 0, time.UTC), 1, time.Date(2026, 12, 18, 0, 0, 0, 0, time.UTC)},
		{time.Date(2026, 12, 18, 15, 4, 0, 0, time.UTC), 30, time.Date(2026, 11, 19, 0, 0, 0, 0, time.UTC)},
		{time.Date(2026, 3, 1, 0, 30, 0, 0, time.UTC), 7, time.Date(2026, 2, 23, 0, 0, 0, 0, time.UTC)},
		// Local midnight, not UTC's: Truncate(24h) would land at 01:00 here.
		{time.Date(2026, 12, 18, 0, 30, 0, 0, zurich), 1, time.Date(2026, 12, 18, 0, 0, 0, 0, zurich)},
	} {
		if got := DaysWindowStart(c.now, c.days); !got.Equal(c.want) || got.Location() != c.now.Location() {
			t.Errorf("DaysWindowStart(%s, %d) = %s, want %s", c.now, c.days, got, c.want)
		}
	}
}

// One team's totals are exactly its TotalsByTeam row: same spend, same
// window, nothing of another team. Reviewed PRs count only the team's own.
func TestTeamTotalsMatchByTeamRow(t *testing.T) {
	t.Parallel()
	s := testStore(t)
	ctx := context.Background()
	now := time.Now()
	nextPR := 0
	// teamRun puts one run, on a PR of its own, ageDays days back.
	teamRun := func(team string, cost *int64, ageDays int) {
		t.Helper()
		nextPR++
		k := PRKey{Project: "P", Repo: "r", PRID: nextPR}
		prID, err := s.UpsertPullRequest(ctx, PRUpsert{Key: k, TeamSlug: team, LastReviewedCommit: str("c")})
		if err != nil {
			t.Fatal(err)
		}
		id := run(t, s, prID, "c", cost, "gpt-5.5")
		if _, err := s.pool.Exec(ctx, `UPDATE review_runs SET created_at = $2 WHERE id = $1`,
			id, now.AddDate(0, 0, -ageDays)); err != nil {
			t.Fatal(err)
		}
	}
	// Ages sit well inside or outside the 7, 30 and 90 day windows.
	for _, age := range []int{2, 20, 60, 120} {
		teamRun("platform", nano(int64(1000+age)), age)
		teamRun("payments", nano(int64(5000+age)), age)
	}
	teamRun("platform", nil, 2)
	teamRun("ops", nil, 2)
	if _, err := s.InsertAttempt(ctx, Attempt{Key: key, TeamSlug: "platform", Kind: RunAuto,
		Outcome: "unparseable", CostNanoUSD: nano(7)}); err != nil {
		t.Fatal(err)
	}

	same := func(a, b Totals) bool {
		if (a.CostNanoUSD == nil) != (b.CostNanoUSD == nil) ||
			a.CostNanoUSD != nil && *a.CostNanoUSD != *b.CostNanoUSD {
			return false
		}
		a.CostNanoUSD, b.CostNanoUSD = nil, nil
		return a == b
	}
	wantReviewed := map[int]map[string]int{
		7:  {"platform": 2, "payments": 1, "ops": 1},
		30: {"platform": 3, "payments": 2, "ops": 1},
		90: {"platform": 4, "payments": 3, "ops": 1},
	}
	for _, days := range []int{7, 30, 90} {
		since := DaysWindowStart(now, days)
		rows, err := s.TotalsByTeam(ctx, since)
		if err != nil {
			t.Fatal(err)
		}
		if len(rows) != 3 {
			t.Fatalf("%dd: by team = %+v, want 3 teams", days, rows)
		}
		for _, row := range rows {
			got, err := s.TeamTotalsSince(ctx, row.TeamSlug, since)
			if err != nil {
				t.Fatal(err)
			}
			if !same(got, row.Totals) {
				t.Errorf("%dd %s: team totals = %+v, by-team row = %+v", days, row.TeamSlug, got, row.Totals)
			}
			reviewed, err := s.TeamReviewedPRsSince(ctx, row.TeamSlug, since)
			if err != nil {
				t.Fatal(err)
			}
			if want := wantReviewed[days][row.TeamSlug]; reviewed != want {
				t.Errorf("%dd %s: reviewed PRs = %d, want %d", days, row.TeamSlug, reviewed, want)
			}
		}
	}

	// Pinned figures, so a filter that leaked another team's rows into both
	// sides could not pass above.
	got, err := s.TeamTotalsSince(ctx, "platform", DaysWindowStart(now, 30))
	if err != nil {
		t.Fatal(err)
	}
	if got.Runs != 3 || got.Unpriced != 1 || got.CostNanoUSD == nil || *got.CostNanoUSD != 1002+1020+7 {
		t.Errorf("platform 30d = %+v, want 3 runs, 1 unpriced, cost 2029", got)
	}
	got, err = s.TeamTotalsSince(ctx, "payments", DaysWindowStart(now, 7))
	if err != nil {
		t.Fatal(err)
	}
	if got.Runs != 1 || got.Unpriced != 0 || got.CostNanoUSD == nil || *got.CostNanoUSD != 5002 {
		t.Errorf("payments 7d = %+v, want 1 run, cost 5002", got)
	}
	got, err = s.TeamTotalsSince(ctx, "ops", DaysWindowStart(now, 30))
	if err != nil {
		t.Fatal(err)
	}
	if got.CostNanoUSD != nil || got.Unpriced != 1 || got.Runs != 1 {
		t.Errorf("ops 30d = %+v, want unpriced only: nil cost, 1 unpriced run", got)
	}
	got, err = s.TeamTotalsSince(ctx, "nobody", DaysWindowStart(now, 90))
	if err != nil || got.Runs != 0 || got.CostNanoUSD != nil {
		t.Errorf("unknown team = %+v, %v, want zero totals", got, err)
	}
	if n, err := s.TeamReviewedPRsSince(ctx, "nobody", DaysWindowStart(now, 90)); err != nil || n != 0 {
		t.Errorf("unknown team reviewed = %d, %v, want 0", n, err)
	}
}
