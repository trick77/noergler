package store

import (
	"context"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"maps"
	"os"
	"reflect"
	"slices"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/jackc/pgx/v5/pgxpool"

	"github.com/trick77/noergler/internal/config"
)

// testStore opens a store on a fresh schema, migrates it and drops the
// schema at cleanup. SHIP_TEST_DSN comes from ship check, which starts the
// Postgres of ship.yaml; a plain go test without it skips.
func testStore(t *testing.T) *Store {
	t.Helper()
	s := emptyStore(t)
	if err := s.Migrate(context.Background()); err != nil {
		t.Fatalf("migrate: %v", err)
	}
	return s
}

// emptyStore is testStore before any migration ran.
func emptyStore(t *testing.T) *Store {
	t.Helper()
	dsn := os.Getenv("SHIP_TEST_DSN")
	if dsn == "" {
		t.Skip("SHIP_TEST_DSN not set")
	}
	ctx := context.Background()
	schema := fmt.Sprintf("t_%d_%d", time.Now().UnixNano(), os.Getpid())
	cfg, err := pgxpool.ParseConfig(dsn)
	if err != nil {
		t.Fatal(err)
	}
	admin, err := pgxpool.NewWithConfig(ctx, cfg)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := admin.Exec(ctx, "CREATE SCHEMA "+schema); err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		_, _ = admin.Exec(ctx, "DROP SCHEMA "+schema+" CASCADE")
		admin.Close()
	})
	cfg2, _ := pgxpool.ParseConfig(dsn)
	cfg2.ConnConfig.RuntimeParams["search_path"] = schema
	s, err := openConfig(ctx, cfg2, slog.New(slog.NewTextHandler(io.Discard, nil)))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(s.Close)
	return s
}

// The startup gate: an unmigrated schema names what is pending, a migrated
// one passes.
func TestSchemaCurrent_FailsUntilMigrated(t *testing.T) {
	s := emptyStore(t)
	ctx := context.Background()
	err := s.SchemaCurrent(ctx)
	if err == nil || !strings.Contains(err.Error(), "0001_initial.sql") {
		t.Fatalf("unmigrated: err = %v, want the pending files named", err)
	}
	if err := s.Migrate(ctx); err != nil {
		t.Fatal(err)
	}
	if err := s.SchemaCurrent(ctx); err != nil {
		t.Errorf("migrated: %v", err)
	}
}

func str(s string) *string { return &s }
func num(n int) *int       { return &n }
func nano(n int64) *int64  { return &n }

var key = PRKey{Project: "PLAT", Repo: "api", PRID: 7}

func upsert(t *testing.T, s *Store, k PRKey, commit string) int64 {
	t.Helper()
	id, err := s.UpsertPullRequest(context.Background(), PRUpsert{Key: k, TeamSlug: "platform", LastReviewedCommit: str(commit), Author: str("alice"), Title: str("t")})
	if err != nil {
		t.Fatal(err)
	}
	return id
}

func run(t *testing.T, s *Store, prID int64, to string, cost *int64, model string) int64 {
	t.Helper()
	id, err := s.InsertRun(context.Background(), Run{PullRequestID: prID, Kind: RunAuto, ToCommit: to, ModelLabel: model,
		PromptTokens: 100, CachedTokens: 10, CompletionTokens: 20, CostNanoUSD: cost, ElapsedMS: 1500, FindingsPosted: 2,
		LinesAdded: 10, LinesRemoved: 3, FilesChanged: 2})
	if err != nil {
		t.Fatal(err)
	}
	return id
}

func TestMigrate_IsIdempotent(t *testing.T) {
	s := testStore(t)
	var before int
	if err := s.pool.QueryRow(context.Background(), `SELECT COUNT(*) FROM schema_migrations`).Scan(&before); err != nil {
		t.Fatalf("count before: %v", err)
	}
	if before == 0 {
		t.Fatal("migrate recorded nothing")
	}

	if err := s.Migrate(context.Background()); err != nil {
		t.Fatalf("second migrate: %v", err)
	}

	// Compared against the first count, not a literal: the point is that a
	// second Migrate applies nothing, and a hardcoded number makes every
	// future migration fail a test about idempotency.
	var after int
	if err := s.pool.QueryRow(context.Background(), `SELECT COUNT(*) FROM schema_migrations`).Scan(&after); err != nil {
		t.Fatalf("count after: %v", err)
	}
	if after != before {
		t.Errorf("schema_migrations rows = %d after a second migrate, want %d", after, before)
	}
}

func TestMigrate_ConcurrentCallersSerialise(t *testing.T) {
	s := testStore(t)
	var wg sync.WaitGroup
	errs := make(chan error, 4)
	for i := 0; i < 4; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			errs <- s.Migrate(context.Background())
		}()
	}
	wg.Wait()
	close(errs)
	for err := range errs {
		if err != nil {
			t.Errorf("migrate: %v", err)
		}
	}
}

func TestPullRequest_UpsertStickyOpenedAtAndTeamFollows(t *testing.T) {
	s := testStore(t)
	ctx := context.Background()
	opened := time.Date(2026, 9, 1, 10, 0, 0, 0, time.UTC)
	id, err := s.UpsertPullRequest(ctx, PRUpsert{Key: key, TeamSlug: "platform", OpenedAt: &opened, LastReviewedCommit: str("aaa")})
	if err != nil {
		t.Fatal(err)
	}
	later := opened.Add(time.Hour)
	id2, err := s.UpsertPullRequest(ctx, PRUpsert{Key: key, TeamSlug: "payments", OpenedAt: &later, LastReviewedCommit: str("bbb")})
	if err != nil || id2 != id {
		t.Fatalf("second upsert id = %d, err = %v", id2, err)
	}
	var team, commit string
	var got time.Time
	if err := s.pool.QueryRow(ctx, `SELECT team_slug, last_reviewed_commit, opened_at FROM pull_requests WHERE id = $1`, id).Scan(&team, &commit, &got); err != nil {
		t.Fatal(err)
	}
	if team != "payments" || commit != "bbb" || !got.Equal(opened) {
		t.Errorf("team = %s commit = %s opened_at = %v", team, commit, got)
	}
}

func TestPullRequest_LastReviewedCommitExcludesClosedPRs(t *testing.T) {
	s := testStore(t)
	ctx := context.Background()
	if _, ok, _ := s.GetLastReviewedCommit(ctx, key); ok {
		t.Error("no row must be not-found")
	}
	upsert(t, s, key, "abc")
	if c, ok, err := s.GetLastReviewedCommit(ctx, key); err != nil || !ok || c != "abc" {
		t.Errorf("got %q %v %v", c, ok, err)
	}
	for name, mark := range map[string]func(context.Context, PRKey) error{"merged": s.MarkMerged, "declined": s.MarkDeclined, "deleted": s.MarkDeleted} {
		k := PRKey{Project: "P", Repo: name, PRID: 1}
		upsert(t, s, k, "abc")
		if err := mark(ctx, k); err != nil {
			t.Fatal(err)
		}
		if err := mark(ctx, k); err != nil {
			t.Fatalf("%s must be idempotent: %v", name, err)
		}
		if _, ok, _ := s.GetLastReviewedCommit(ctx, k); ok {
			t.Errorf("%s PR must not report a reviewed commit", name)
		}
	}
}

// The open merge-conflict offer: none, set, cleared.
func TestPullRequest_ConflictOffer(t *testing.T) {
	s := testStore(t)
	ctx := context.Background()
	id := upsert(t, s, key, "abc")
	if got, err := s.ConflictOffer(ctx, id); err != nil || got != 0 {
		t.Fatalf("fresh row: %d %v", got, err)
	}
	if err := s.SetConflictOffer(ctx, id, 77); err != nil {
		t.Fatal(err)
	}
	if got, _ := s.ConflictOffer(ctx, id); got != 77 {
		t.Fatalf("set: %d", got)
	}
	if err := s.SetConflictOffer(ctx, id, 0); err != nil {
		t.Fatal(err)
	}
	if got, _ := s.ConflictOffer(ctx, id); got != 0 {
		t.Fatalf("cleared: %d", got)
	}
	if got, err := s.ConflictOffer(ctx, id+1000); err != nil || got != 0 {
		t.Fatalf("no row: %d %v", got, err)
	}
}

// The open question to the author: none, set, read back whole, cleared.
func TestPullRequest_ConflictChoice(t *testing.T) {
	s := testStore(t)
	ctx := context.Background()
	if got, err := s.ConflictChoice(ctx, key); err != nil || got != nil {
		t.Fatalf("no row: %+v %v", got, err)
	}
	upsert(t, s, key, "abc")
	if got, err := s.ConflictChoice(ctx, key); err != nil || got != nil {
		t.Fatalf("fresh row: %+v %v", got, err)
	}
	want := &ConflictChoice{CommentID: 91, SourceHead: "s1", TargetHead: "t1", Conflicts: []ChoiceConflict{
		{Path: "build.gradle", Target: []string{"v 1.0.31"}, Source: []string{"v 1.0.29"}, How: ChoiceAsk},
		{Path: "list.txt", Target: []string{"t"}, Source: []string{"s"}, How: ChoiceRule, Refs: []string{"T1", "S1"}},
	}}
	if err := s.SetConflictChoice(ctx, key, want); err != nil {
		t.Fatal(err)
	}
	got, err := s.ConflictChoice(ctx, key)
	if err != nil || got == nil || got.CommentID != 91 || got.TargetHead != "t1" || len(got.Conflicts) != 2 ||
		got.Conflicts[1].Refs[1] != "S1" || got.Asked() != 1 {
		t.Fatalf("set: %+v %v", got, err)
	}
	if err := s.SetConflictChoice(ctx, key, nil); err != nil {
		t.Fatal(err)
	}
	if got, err := s.ConflictChoice(ctx, key); err != nil || got != nil {
		t.Fatalf("cleared: %+v %v", got, err)
	}
}

func TestPullRequest_SkipStateIgnoreReactivate(t *testing.T) {
	s := testStore(t)
	ctx := context.Background()
	if st, err := s.GetSkipState(ctx, key); err != nil || st != nil {
		t.Fatalf("first review: %v %v", st, err)
	}
	id := upsert(t, s, key, "abc")
	if err := s.SetSummaryComment(ctx, id, 42, 3); err != nil {
		t.Fatal(err)
	}
	st, err := s.GetSkipState(ctx, key)
	if err != nil || st == nil || st.ID != id || st.IgnoredAt != nil || st.Summary == nil || st.Summary.ID != 42 || st.Summary.Version != 3 {
		t.Fatalf("skip state = %+v, err = %v", st, err)
	}
	if sc, _ := s.GetSummaryComment(ctx, id); sc == nil || sc.ID != 42 {
		t.Errorf("summary comment = %+v", sc)
	}
	if err := s.MarkIgnored(ctx, key); err != nil {
		t.Fatal(err)
	}
	st, _ = s.GetSkipState(ctx, key)
	if st.IgnoredAt == nil {
		t.Fatal("ignored_at not set")
	}
	first := *st.IgnoredAt
	_ = s.MarkIgnored(ctx, key)
	st, _ = s.GetSkipState(ctx, key)
	if !st.IgnoredAt.Equal(first) {
		t.Error("MarkIgnored must not re-stamp")
	}
	if err := s.Reactivate(ctx, key); err != nil {
		t.Fatal(err)
	}
	st, _ = s.GetSkipState(ctx, key)
	if st.IgnoredAt != nil || st.Summary != nil {
		t.Errorf("reactivate must clear ignored_at and the summary: %+v", st)
	}
	if sc, _ := s.GetSummaryComment(ctx, id); sc != nil {
		t.Errorf("summary comment after reactivate = %+v", sc)
	}
}

// A stopped PR keeps its summary and overview on resume; a stop never
// downgrades a deleted summary, and a deleted summary upgrades a stop.
func TestPullRequest_RateLimitIgnore(t *testing.T) {
	s := testStore(t)
	ctx := context.Background()
	if n, err := s.IncRateLimitFailures(ctx, key); err != nil || n != 0 {
		t.Fatalf("no row: %d, %v", n, err)
	}
	id := upsert(t, s, key, "abc")
	if err := s.SetSummaryComment(ctx, id, 42, 3); err != nil {
		t.Fatal(err)
	}
	if err := s.ResetRateLimitFailures(ctx, key); err != nil {
		t.Fatalf("reset at 0: %v", err)
	}
	if n, _ := s.IncRateLimitFailures(ctx, key); n != 1 {
		t.Fatalf("first failure: %d", n)
	}
	// A successful review in between: only consecutive failures count.
	if err := s.ResetRateLimitFailures(ctx, key); err != nil {
		t.Fatal(err)
	}
	for want := 1; want <= 2; want++ {
		if n, err := s.IncRateLimitFailures(ctx, key); err != nil || n != want {
			t.Fatalf("failure %d after the reset: %d, %v", want, n, err)
		}
	}
	if err := s.MarkRateLimited(ctx, key); err != nil {
		t.Fatal(err)
	}
	st, _ := s.GetSkipState(ctx, key)
	if !st.RateLimitIgnored() || st.SummaryDeleted() || st.Stopped() || st.Summary == nil || st.Summary.ID != 42 {
		t.Fatalf("rate-limited state = %+v", st)
	}
	first := *st.IgnoredAt
	if err := s.MarkRateLimited(ctx, key); err != nil {
		t.Fatal(err)
	}
	// Nothing lifts it or turns it into another ignore.
	if err := s.Reactivate(ctx, key); err != nil {
		t.Fatal(err)
	}
	if got, err := s.MarkStopped(ctx, key, "bob"); err != nil || got != 0 {
		t.Errorf("stop on a rate-limited PR: %d, %v", got, err)
	}
	if err := s.MarkIgnored(ctx, key); err != nil {
		t.Fatal(err)
	}
	st, _ = s.GetSkipState(ctx, key)
	if !st.RateLimitIgnored() || st.StoppedBy != "" || st.Summary == nil || !st.IgnoredAt.Equal(first) {
		t.Errorf("state = %+v, want still rate_limited with its first stamp and summary", st)
	}

	// rate_limited is an attempt outcome of its own.
	if _, err := s.InsertAttempt(ctx, Attempt{Key: key, TeamSlug: "payments", Kind: RunAuto, Outcome: "rate_limited"}); err != nil {
		t.Errorf("rate_limited attempt: %v", err)
	}

	// A stopped PR becomes a rate-limited one.
	other := PRKey{Project: key.Project, Repo: key.Repo, PRID: key.PRID + 1}
	upsert(t, s, other, "def")
	if got, _ := s.MarkStopped(ctx, other, "bob"); got == 0 {
		t.Fatal("stop")
	}
	if err := s.MarkRateLimited(ctx, other); err != nil {
		t.Fatal(err)
	}
	if st, _ := s.GetSkipState(ctx, other); !st.RateLimitIgnored() || st.StoppedBy != "" {
		t.Errorf("state = %+v, want rate_limited", st)
	}
}

func TestPullRequest_StopResume(t *testing.T) {
	s := testStore(t)
	ctx := context.Background()
	if got, err := s.MarkStopped(ctx, key, "bob"); err != nil || got != 0 {
		t.Fatalf("no row: stopped %d, %v", got, err)
	}
	id := upsert(t, s, key, "abc")
	if err := s.SetSummaryComment(ctx, id, 42, 3); err != nil {
		t.Fatal(err)
	}
	if _, err := s.InsertRun(ctx, Run{PullRequestID: id, Kind: RunAuto, ToCommit: "abc", ModelLabel: "m",
		Summary: &PRSummary{Overview: "Adds retries."}}); err != nil {
		t.Fatal(err)
	}
	if got, err := s.MarkStopped(ctx, key, "bob"); err != nil || got != id {
		t.Fatalf("stop: %d, %v, want row %d", got, err, id)
	}
	st, _ := s.GetSkipState(ctx, key)
	if !st.Stopped() || st.StoppedBy != "bob" || st.Summary == nil {
		t.Fatalf("stopped state = %+v", st)
	}
	if got, _ := s.MarkStopped(ctx, key, "carol"); got != 0 {
		t.Error("a second stop must report it was stopped already")
	}
	status, err := s.PRStatus(ctx, key, "platform")
	if err != nil || status.IgnoreReason == nil || *status.IgnoreReason != IgnoreStopped ||
		status.StoppedBy == nil || *status.StoppedBy != "bob" {
		t.Errorf("status = %+v, %v", status, err)
	}
	if err := s.Reactivate(ctx, key); err != nil {
		t.Fatal(err)
	}
	st, _ = s.GetSkipState(ctx, key)
	if st.IgnoredAt != nil || st.IgnoreReason != "" || st.Summary == nil || st.Summary.ID != 42 {
		t.Errorf("resumed state = %+v, want active with summary 42", st)
	}
	if got, _ := s.LastSummary(ctx, key); got == nil || got.Overview != "Adds retries." {
		t.Errorf("overview after resume = %+v", got)
	}

	// Stopped, then the summary deleted: the deletion wins.
	if got, _ := s.MarkStopped(ctx, key, "bob"); got != id {
		t.Fatal("stop after resume")
	}
	if err := s.MarkIgnored(ctx, key); err != nil {
		t.Fatal(err)
	}
	st, _ = s.GetSkipState(ctx, key)
	if st.Stopped() || st.IgnoreReason != IgnoreSummaryDeleted || st.StoppedBy != "" {
		t.Errorf("state = %+v, want summary_deleted", st)
	}
	// A stop on the deleted summary's PR is stored, the dead summary
	// forgotten, so a resume posts a fresh one.
	if got, _ := s.MarkStopped(ctx, key, "carol"); got != id {
		t.Fatal("a stop on a deleted summary must be stored")
	}
	st, _ = s.GetSkipState(ctx, key)
	if !st.Stopped() || st.StoppedBy != "carol" || st.Summary != nil {
		t.Errorf("state = %+v, want stopped by carol without a summary", st)
	}
	if got, _ := s.LastSummary(ctx, key); got != nil {
		t.Errorf("overview kept after the summary was deleted: %+v", got)
	}
	if err := s.Reactivate(ctx, key); err != nil {
		t.Fatal(err)
	}
	if st, _ = s.GetSkipState(ctx, key); st.IgnoredAt != nil || st.Summary != nil {
		t.Errorf("resumed state = %+v", st)
	}
	// The reason and the flag move together.
	if _, err := s.pool.Exec(ctx, `UPDATE pull_requests SET ignored_at = now() WHERE id = $1`, id); err == nil {
		t.Error("ignored_at without a reason must be refused")
	}
}

func TestRuns_CostAggregationWithNulls(t *testing.T) {
	s := testStore(t)
	ctx := context.Background()
	if c, err := s.PRCost(ctx, key); err != nil || c != nil {
		t.Fatalf("no row: %v %v", c, err)
	}
	id := upsert(t, s, key, "a")
	if c, _ := s.PRCost(ctx, key); c != nil {
		t.Fatal("no runs: cost must be nil")
	}
	run(t, s, id, "a", nil, "gpt-5.5-high")
	if c, _ := s.PRCost(ctx, key); c != nil {
		t.Fatal("only unpriced runs: cost must be nil, never zero")
	}
	run(t, s, id, "b", nano(1_500_000_000), "gpt-5.5-high")
	run(t, s, id, "c", nano(500_000_000), "gpt-5.4-medium")
	if c, _ := s.PRCost(ctx, key); c == nil || *c != 2_000_000_000 {
		t.Errorf("cost = %v, want 2 USD", c)
	}
	frozen, err := s.FreezeFinalCost(ctx, key)
	if err != nil || frozen == nil || *frozen != 2_000_000_000 {
		t.Errorf("frozen = %v, err = %v", frozen, err)
	}
	if f, err := s.FreezeFinalCost(ctx, PRKey{Project: "none", Repo: "x", PRID: 1}); err != nil || f != nil {
		t.Errorf("freeze on a missing row = %v %v", f, err)
	}
	var final *int64
	_ = s.pool.QueryRow(ctx, `SELECT final_cost_nano_usd FROM pull_requests WHERE id = $1`, id).Scan(&final)
	if final == nil || *final != 2_000_000_000 {
		t.Errorf("final_cost_nano_usd = %v", final)
	}
	// The latest run's commit and diff size ride on the PR.
	var src string
	var added int
	_ = s.pool.QueryRow(ctx, `SELECT final_source_commit, final_lines_added FROM pull_requests WHERE id = $1`, id).Scan(&src, &added)
	if src != "c" || added != 10 {
		t.Errorf("final_source_commit = %s, lines = %d", src, added)
	}
}

func TestRollup_ClaimIsAtomicAndOnce(t *testing.T) {
	s := testStore(t)
	ctx := context.Background()
	if snap, err := s.ClaimRollup(ctx, key, RollupFinal{}); err != nil || snap != nil {
		t.Fatalf("no row: %v %v", snap, err)
	}
	id := upsert(t, s, key, "a")
	if snap, _ := s.ClaimRollup(ctx, key, RollupFinal{}); snap != nil {
		t.Fatal("no runs: nothing to forward")
	}
	var emitted *time.Time
	_ = s.pool.QueryRow(ctx, `SELECT riptide_emitted_at FROM pull_requests WHERE id = $1`, id).Scan(&emitted)
	if emitted != nil {
		t.Fatal("a PR without runs must not be claimed")
	}
	run(t, s, id, "a", nil, "gpt-5.5-high")
	run(t, s, id, "b", nano(700), "gpt-5.5-high")
	run(t, s, id, "c", nano(300), "gpt-5.4-medium")
	snap, err := s.ClaimRollup(ctx, key, RollupFinal{MergeCommit: str("m1"), LinesAdded: num(99), FilesChanged: num(5)})
	if err != nil || snap == nil {
		t.Fatalf("claim: %v %v", snap, err)
	}
	if snap.Runs != 3 || snap.PromptTokens != 300 || snap.CompletionTokens != 60 || snap.ElapsedMS != 4500 || snap.Findings != 6 {
		t.Errorf("aggregates: %+v", snap)
	}
	if snap.CostNanoUSD == nil || *snap.CostNanoUSD != 1000 {
		t.Errorf("cost = %v", snap.CostNanoUSD)
	}
	if !reflect.DeepEqual(snap.Models, []string{"gpt-5.4-medium", "gpt-5.5-high"}) {
		t.Errorf("models = %v", snap.Models)
	}
	if snap.SourceCommit == nil || *snap.SourceCommit != "c" || snap.MergeCommit == nil || *snap.MergeCommit != "m1" {
		t.Errorf("commits: %v %v", snap.SourceCommit, snap.MergeCommit)
	}
	// Final refresh overrides what the run recorded; nil keeps it.
	if *snap.LinesAdded != 99 || *snap.LinesRemoved != 3 || *snap.FilesChanged != 5 {
		t.Errorf("lines: %d %d %d", *snap.LinesAdded, *snap.LinesRemoved, *snap.FilesChanged)
	}
	if snap.FirstReviewAt.IsZero() {
		t.Error("first_review_at")
	}
	if again, _ := s.ClaimRollup(ctx, key, RollupFinal{}); again != nil {
		t.Error("a second claim must return nil")
	}
	// Unpriced PR: nil cost, still claimed.
	k2 := PRKey{Project: "PLAT", Repo: "api", PRID: 8}
	id2 := upsert(t, s, k2, "x")
	run(t, s, id2, "x", nil, "m")
	snap2, _ := s.ClaimRollup(ctx, k2, RollupFinal{})
	if snap2 == nil || snap2.CostNanoUSD != nil {
		t.Errorf("unpriced snapshot = %+v", snap2)
	}
}

func TestFindings_ExistingOnlyForOpenPR(t *testing.T) {
	s := testStore(t)
	ctx := context.Background()
	id := upsert(t, s, key, "a")
	runID := run(t, s, id, "a", nil, "m")
	for i, f := range []Finding{
		{FilePath: "b.go", LineNumber: 2, Severity: "major", CommentText: "second", Confidence: num(80), Headline: str("h")},
		{FilePath: "a.go", LineNumber: 1, Severity: "minor", CommentText: "first", Suggestion: str("fix"), BitbucketCommentID: num(5)},
	} {
		f.PullRequestID, f.RunID = id, runID
		if err := s.InsertFinding(ctx, f); err != nil {
			t.Fatalf("insert %d: %v", i, err)
		}
	}
	got, err := s.ExistingFindings(ctx, key)
	if err != nil || len(got) != 2 || got[0].CommentText != "second" || got[1].CommentText != "first" {
		t.Fatalf("findings = %+v, err = %v", got, err)
	}
	if *got[0].Confidence != 80 || *got[0].Headline != "h" || *got[1].Suggestion != "fix" || *got[1].BitbucketCommentID != 5 {
		t.Errorf("fields: %+v", got)
	}
	if err := s.MarkMerged(ctx, key); err != nil {
		t.Fatal(err)
	}
	if got, _ := s.ExistingFindings(ctx, key); len(got) != 0 {
		t.Error("a merged PR's findings are history")
	}
	// Purge cascades.
	if n, err := s.PurgeProject(ctx, "platform", "PLAT", nil); err != nil || n != 1 {
		t.Errorf("purge = %d %v", n, err)
	}
	var runs, findings int
	_ = s.pool.QueryRow(ctx, `SELECT (SELECT COUNT(*) FROM review_runs), (SELECT COUNT(*) FROM findings)`).Scan(&runs, &findings)
	if runs != 0 || findings != 0 {
		t.Errorf("cascade left %d runs, %d findings", runs, findings)
	}
}

// A blocking claim's rule text and outcome come back with the finding; the
// outcome is the closed vocabulary of inference.BlockingOutcome.
func TestFindings_BlockingRuleRoundTrips(t *testing.T) {
	s := testStore(t)
	ctx := context.Background()
	id := upsert(t, s, key, "a")
	runID := run(t, s, id, "a", nil, "m")
	f := Finding{PullRequestID: id, RunID: runID, FilePath: "a.go", LineNumber: 1, Severity: "issue", CommentText: "c",
		BitbucketCommentID: num(5), BlockingRule: str("No SQL in controllers."), BlockingOutcome: str("task")}
	if err := s.InsertFinding(ctx, f); err != nil {
		t.Fatal(err)
	}
	plain := Finding{PullRequestID: id, RunID: runID, FilePath: "a.go", LineNumber: 2, Severity: "issue", CommentText: "d"}
	if err := s.InsertFinding(ctx, plain); err != nil {
		t.Fatal(err)
	}
	got, err := s.ExistingFindings(ctx, key)
	if err != nil || len(got) != 2 {
		t.Fatalf("findings = %+v, err = %v", got, err)
	}
	if !got[0].IsTask() || *got[0].BlockingRule != "No SQL in controllers." || got[1].BlockingRule != nil || got[1].IsTask() {
		t.Errorf("blocking fields: %+v / %+v", got[0], got[1])
	}
	// A task whose rule left AGENTS.md: settled and marked, still listed.
	if err := s.MarkRuleRemoved(ctx, got[0].ID); err != nil {
		t.Fatal(err)
	}
	after, _ := s.ExistingFindings(ctx, key)
	if after[0].IsTask() || *after[0].BlockingOutcome != "rule_removed" || after[0].ClosedAt == nil {
		t.Errorf("after rule removed: %+v", after[0])
	}
	f.BlockingOutcome = str("blocked")
	if err := s.InsertFinding(ctx, f); err == nil {
		t.Error("an outcome outside the vocabulary must be refused")
	}
}

// A fixed finding leaves the previously-posted block and dedup, so the same
// bug coming back is posted again. The first stamp wins.
func TestFindings_FixedLeavesExisting(t *testing.T) {
	s := testStore(t)
	ctx := context.Background()
	id := upsert(t, s, key, "a")
	first := run(t, s, id, "a", nil, "m")
	for _, text := range []string{"fixed later", "still open"} {
		f := Finding{PullRequestID: id, RunID: first, FilePath: "a.go", LineNumber: 1, Severity: "issue", CommentText: text}
		if err := s.InsertFinding(ctx, f); err != nil {
			t.Fatal(err)
		}
	}
	got, err := s.ExistingFindings(ctx, key)
	if err != nil || len(got) != 2 {
		t.Fatalf("findings = %+v, err = %v", got, err)
	}
	second := run(t, s, id, "b", nil, "m")
	if err := s.MarkFindingFixed(ctx, got[0].ID, second); err != nil {
		t.Fatal(err)
	}
	third := run(t, s, id, "c", nil, "m")
	if err := s.MarkFindingFixed(ctx, got[0].ID, third); err != nil {
		t.Fatal(err)
	}
	after, err := s.ExistingFindings(ctx, key)
	if err != nil || len(after) != 1 || after[0].CommentText != "still open" {
		t.Fatalf("after fix = %+v, err = %v", after, err)
	}
	var fixedRun int64
	_ = s.pool.QueryRow(ctx, `SELECT fixed_run_id FROM findings WHERE id = $1`, got[0].ID).Scan(&fixedRun)
	if fixedRun != second {
		t.Errorf("fixed_run_id = %d, want the first fixing run %d", fixedRun, second)
	}
	// No run row: stamped all the same, with no run.
	if err := s.MarkFindingFixed(ctx, after[0].ID, 0); err != nil {
		t.Fatal(err)
	}
	var noRun *int64
	_ = s.pool.QueryRow(ctx, `SELECT fixed_run_id FROM findings WHERE id = $1`, after[0].ID).Scan(&noRun)
	if left, _ := s.ExistingFindings(ctx, key); len(left) != 0 || noRun != nil {
		t.Errorf("left = %+v, fixed_run_id = %v, want stamped with NULL", left, noRun)
	}
}

// An applied suggestion stamps applied and fixed: out of ExistingFindings.
// A fixed stamp already there is kept, the applied stamp lands once.
func TestFindings_AppliedStampsFixed(t *testing.T) {
	s := testStore(t)
	ctx := context.Background()
	id := upsert(t, s, key, "a")
	first := run(t, s, id, "a", nil, "m")
	for _, text := range []string{"applied", "fixed, then applied"} {
		f := Finding{PullRequestID: id, RunID: first, FilePath: "a.go", LineNumber: 1, Severity: "issue", CommentText: text}
		if err := s.InsertFinding(ctx, f); err != nil {
			t.Fatal(err)
		}
	}
	got, err := s.ExistingFindings(ctx, key)
	if err != nil || len(got) != 2 {
		t.Fatalf("findings = %+v, err = %v", got, err)
	}
	applied, fixedFirst := got[0].ID, got[1].ID
	second := run(t, s, id, "b", nil, "m")
	if err := s.MarkFindingFixed(ctx, fixedFirst, first); err != nil {
		t.Fatal(err)
	}
	type stamps struct {
		fixed, applied *time.Time
		run            *int64
	}
	read := func(fid int64) stamps {
		t.Helper()
		var st stamps
		if err := s.pool.QueryRow(ctx, `SELECT fixed_at, applied_at, fixed_run_id FROM findings WHERE id = $1`, fid).
			Scan(&st.fixed, &st.applied, &st.run); err != nil {
			t.Fatal(err)
		}
		return st
	}
	before := read(fixedFirst)
	for _, fid := range []int64{applied, fixedFirst} {
		if err := s.MarkFindingApplied(ctx, fid, second); err != nil {
			t.Fatal(err)
		}
	}
	if left, _ := s.ExistingFindings(ctx, key); len(left) != 0 {
		t.Errorf("left = %+v, want none: applied is fixed", left)
	}
	a := read(applied)
	if a.fixed == nil || a.applied == nil || a.run == nil || *a.run != second {
		t.Errorf("applied stamps = %+v, want fixed_at, applied_at, fixed_run_id %d", a, second)
	}
	b := read(fixedFirst)
	if b.applied == nil || b.fixed == nil || !b.fixed.Equal(*before.fixed) || b.run == nil || *b.run != first {
		t.Errorf("fixed-then-applied stamps = %+v, want the earlier fixed_at and run %d kept", b, first)
	}
	// Once: a second call keeps the first applied stamp.
	if err := s.MarkFindingApplied(ctx, applied, 0); err != nil {
		t.Fatal(err)
	}
	if again := read(applied); !again.applied.Equal(*a.applied) {
		t.Errorf("applied_at moved: %v -> %v", a.applied, again.applied)
	}
}

// A closed finding stays in ExistingFindings (prompt and dedup still need
// it), carrying its stamp; the first stamp wins.
func TestFindings_ClosedStaysWithItsStamp(t *testing.T) {
	s := testStore(t)
	ctx := context.Background()
	id := upsert(t, s, key, "a")
	r := run(t, s, id, "a", nil, "m")
	if err := s.InsertFinding(ctx, Finding{PullRequestID: id, RunID: r, FilePath: "a.go", LineNumber: 1,
		Severity: "issue", CommentText: "resolved"}); err != nil {
		t.Fatal(err)
	}
	got, err := s.ExistingFindings(ctx, key)
	if err != nil || len(got) != 1 || got[0].ClosedAt != nil {
		t.Fatalf("findings = %+v, err = %v", got, err)
	}
	if err := s.MarkFindingClosed(ctx, got[0].ID); err != nil {
		t.Fatal(err)
	}
	first, _ := s.ExistingFindings(ctx, key)
	if len(first) != 1 || first[0].ClosedAt == nil {
		t.Fatalf("after close = %+v", first)
	}
	if err := s.MarkFindingClosed(ctx, got[0].ID); err != nil {
		t.Fatal(err)
	}
	again, _ := s.ExistingFindings(ctx, key)
	if !again[0].ClosedAt.Equal(*first[0].ClosedAt) {
		t.Errorf("closed_at moved: %v -> %v", first[0].ClosedAt, again[0].ClosedAt)
	}
}

// A run's overview is kept for the next review, a run without one keeps it,
// and Reactivate forgets it with the summary comment.
func TestLastSummary_CarriedByTheRun(t *testing.T) {
	s := testStore(t)
	ctx := context.Background()
	if got, err := s.LastSummary(ctx, key); got != nil || err != nil {
		t.Fatalf("no PR: %+v, %v", got, err)
	}
	id := upsert(t, s, key, "a")
	run(t, s, id, "a", nil, "m")
	if got, err := s.LastSummary(ctx, key); got != nil || err != nil {
		t.Fatalf("no overview yet: %+v, %v", got, err)
	}
	if _, err := s.InsertRun(ctx, Run{PullRequestID: id, Kind: RunAuto, ToCommit: "b", ModelLabel: "m",
		Summary: &PRSummary{Overview: "Adds retries."}}); err != nil {
		t.Fatal(err)
	}
	run(t, s, id, "c", nil, "m")
	if got, err := s.LastSummary(ctx, key); err != nil || got == nil || got.Overview != "Adds retries." {
		t.Fatalf("after runs: %+v, %v", got, err)
	}
	if err := s.Reactivate(ctx, key); err != nil {
		t.Fatal(err)
	}
	if got, err := s.LastSummary(ctx, key); got != nil || err != nil {
		t.Errorf("after reactivate: %+v, %v", got, err)
	}
	// A deleted PR's prose never reaches a PR that reuses its id.
	if _, err := s.InsertRun(ctx, Run{PullRequestID: id, Kind: RunAuto, ToCommit: "d", ModelLabel: "m",
		Summary: &PRSummary{Overview: "Adds refunds."}}); err != nil {
		t.Fatal(err)
	}
	if err := s.MarkDeleted(ctx, key); err != nil {
		t.Fatal(err)
	}
	if got, err := s.LastSummary(ctx, key); got != nil || err != nil {
		t.Errorf("after delete: %+v, %v", got, err)
	}
}

// The reply job finds a finding by its comment on the authenticated PR only,
// answers it once, and a dispute rides along into the previously-posted
// block.
func TestFindings_ReplyIsFoundScopedAndRecordedOnce(t *testing.T) {
	s := testStore(t)
	ctx := context.Background()
	id := upsert(t, s, key, "a")
	runID := run(t, s, id, "a", nil, "m")
	if err := s.InsertFinding(ctx, Finding{PullRequestID: id, RunID: runID, FilePath: "a.go", LineNumber: 2,
		Severity: "issue", CommentText: "unchecked", BitbucketCommentID: num(501)}); err != nil {
		t.Fatal(err)
	}

	f, err := s.FindingByComment(ctx, key, 501)
	if err != nil || f == nil || f.CommentText != "unchecked" || f.RepliedAt != nil {
		t.Fatalf("finding = %+v, err = %v", f, err)
	}
	if f.RunCommit != "a" {
		t.Errorf("RunCommit = %q, want the posting run's to_commit", f.RunCommit)
	}
	other := key
	other.PRID++
	if f, err := s.FindingByComment(ctx, other, 501); err != nil || f != nil {
		t.Errorf("another PR's lookup = %+v, %v: the comment id is scoped to its PR", f, err)
	}
	if f, err := s.FindingByComment(ctx, key, 999); err != nil || f != nil {
		t.Errorf("unknown comment = %+v, %v", f, err)
	}

	dispute := "we do this in the UI"
	if err := s.MarkFindingReplied(ctx, f.ID, &dispute); err != nil {
		t.Fatal(err)
	}
	if err := s.MarkFindingReplied(ctx, f.ID, nil); err != nil {
		t.Fatal(err)
	}
	got, _ := s.FindingByComment(ctx, key, 501)
	if got.RepliedAt == nil || got.DisputeText == nil || *got.DisputeText != dispute {
		t.Errorf("after replies = %+v, want the first answer and its dispute kept", got)
	}
	existing, _ := s.ExistingFindings(ctx, key)
	if len(existing) != 1 || existing[0].DisputeText == nil || *existing[0].DisputeText != dispute {
		t.Errorf("existing = %+v, want the dispute for the prompt", existing)
	}

	// Fixed findings are not answered: the thread is resolved.
	if err := s.MarkFindingFixed(ctx, f.ID, runID); err != nil {
		t.Fatal(err)
	}
	if f, _ := s.FindingByComment(ctx, key, 501); f != nil {
		t.Errorf("a fixed finding is still found: %+v", f)
	}
}

func TestClaims_ListGroupsRepoClaimsAndKeepsWholeProjectsFirst(t *testing.T) {
	s := testStore(t)
	ctx := context.Background()
	for _, ins := range [][]any{{"platform", "INFRA", "a"}, {"platform", "PLAT", nil}, {"platform", "INFRA", "b"}, {"payments", "PAY", "billing"}} {
		if _, err := s.pool.Exec(ctx, `INSERT INTO team_claims (team_slug, project_key, repo_slug, claimed_by) VALUES ($1, $2, $3, 'seed')`, ins...); err != nil {
			t.Fatal(err)
		}
	}
	got, err := s.ListClaims(ctx, "platform")
	want := []config.ProjectScope{{Key: "PLAT"}, {Key: "INFRA", Repos: []string{"a", "b"}}}
	if err != nil || !reflect.DeepEqual(got, want) {
		t.Errorf("ListClaims = %+v, err = %v", got, err)
	}
	all, err := s.ListAllClaims(ctx)
	if err != nil || !reflect.DeepEqual(all["payments"], []config.ProjectScope{{Key: "PAY", Repos: []string{"billing"}}}) || len(all["platform"]) != 2 {
		t.Errorf("ListAllClaims = %+v, err = %v", all, err)
	}
	if empty, _ := s.ListClaims(ctx, "nobody"); len(empty) != 0 {
		t.Errorf("unknown team = %v", empty)
	}
}

func conflict(t *testing.T, err error, want string) {
	t.Helper()
	var c *ClaimConflict
	if !errors.As(err, &c) || c.Error() != want {
		t.Errorf("err = %v, want ClaimConflict %q", err, want)
	}
}

func TestClaims_AddRules(t *testing.T) {
	s := testStore(t)
	ctx := context.Background()

	// A whole-project claim conflicts with another team's repo claim.
	if _, err := s.AddClaims(ctx, "payments", []config.ProjectScope{{Key: "PAY", Repos: []string{"billing"}}}, "jan"); err != nil {
		t.Fatal(err)
	}
	_, err := s.AddClaims(ctx, "platform", []config.ProjectScope{{Key: "PAY"}}, "jan")
	conflict(t, err, "PAY/billing is claimed by team payments")
	if n, _ := s.CountProjectPRs(ctx, "platform", "PAY", nil); n != 0 {
		t.Error("count")
	}

	// A whole-project claim replaces the team's own repo claims.
	if _, err := s.AddClaims(ctx, "platform", []config.ProjectScope{{Key: "PLAT", Repos: []string{"a"}}}, "jan"); err != nil {
		t.Fatal(err)
	}
	added, err := s.AddClaims(ctx, "platform", []config.ProjectScope{{Key: "PLAT"}}, "jan")
	if err != nil || !reflect.DeepEqual(added, []string{"PLAT"}) {
		t.Fatalf("added = %v, err = %v", added, err)
	}
	if got, _ := s.ListClaims(ctx, "platform"); !reflect.DeepEqual(got, []config.ProjectScope{{Key: "PLAT"}}) {
		t.Errorf("claims after whole = %+v", got)
	}
	// Already ours as a whole: nothing added, repo claims under it neither.
	if added, _ := s.AddClaims(ctx, "platform", []config.ProjectScope{{Key: "PLAT"}}, "jan"); len(added) != 0 {
		t.Errorf("re-claim added %v", added)
	}
	if added, _ := s.AddClaims(ctx, "platform", []config.ProjectScope{{Key: "PLAT", Repos: []string{"x"}}}, "jan"); len(added) != 0 {
		t.Errorf("repo under own whole added %v", added)
	}
	// Another team holds the whole project.
	_, err = s.AddClaims(ctx, "payments", []config.ProjectScope{{Key: "PLAT", Repos: []string{"x"}}}, "jan")
	conflict(t, err, "PLAT is claimed by team platform")

	// One repo ours, one new, one foreign: all or nothing.
	if _, err := s.AddClaims(ctx, "platform", []config.ProjectScope{{Key: "SHARED", Repos: []string{"a"}}}, "jan"); err != nil {
		t.Fatal(err)
	}
	if _, err := s.AddClaims(ctx, "payments", []config.ProjectScope{{Key: "SHARED", Repos: []string{"c"}}}, "jan"); err != nil {
		t.Fatal(err)
	}
	_, err = s.AddClaims(ctx, "platform", []config.ProjectScope{{Key: "SHARED", Repos: []string{"a", "b", "c"}}}, "jan")
	conflict(t, err, "SHARED/c is claimed by team payments")
	if got, _ := s.ListClaims(ctx, "platform"); !reflect.DeepEqual(got, []config.ProjectScope{{Key: "PLAT"}, {Key: "SHARED", Repos: []string{"a"}}}) {
		t.Errorf("nothing must be written on conflict: %+v", got)
	}
	added, err = s.AddClaims(ctx, "platform", []config.ProjectScope{{Key: "SHARED", Repos: []string{"a", "b"}}}, "jan")
	if err != nil || !reflect.DeepEqual(added, []string{"SHARED/b"}) {
		t.Errorf("added = %v, err = %v", added, err)
	}
}

// A scope naming one repo twice (neither /onboard nor teams.yaml dedupes)
// claims it once, not a unique violation read as another team's claim.
func TestClaims_RepeatedRepoInOneScopeClaimsOnce(t *testing.T) {
	s := testStore(t)
	ctx := context.Background()
	added, err := s.AddClaims(ctx, "platform", []config.ProjectScope{{Key: "PLAT", Repos: []string{"x", "x"}}}, "jan")
	if err != nil || !reflect.DeepEqual(added, []string{"PLAT/x"}) {
		t.Fatalf("added = %v, err = %v", added, err)
	}
	var n int
	if err := s.pool.QueryRow(ctx, `SELECT COUNT(*) FROM team_claims WHERE project_key = 'PLAT' AND repo_slug = 'x'`).Scan(&n); err != nil || n != 1 {
		t.Errorf("rows = %d, err = %v", n, err)
	}
}

// A team that removed its last claim is still named, with no scopes, so a
// restart's reconcile does not seed teams.yaml's projects back. A team that
// never claimed anything is not named at all.
func TestClaims_RemovingTheLastClaimKeepsTheSlug(t *testing.T) {
	s := testStore(t)
	ctx := context.Background()
	if _, err := s.AddClaims(ctx, "platform", []config.ProjectScope{{Key: "PLAT"}}, "jan"); err != nil {
		t.Fatal(err)
	}
	if _, err := s.RemoveClaims(ctx, "platform", []config.ProjectScope{{Key: "PLAT"}}); err != nil {
		t.Fatal(err)
	}
	all, err := s.ListAllClaims(ctx)
	if err != nil {
		t.Fatal(err)
	}
	if scopes, known := all["platform"]; !known || len(scopes) != 0 {
		t.Errorf("platform = %v (named %v), want named with no scopes", scopes, known)
	}
	if _, known := all["payments"]; known {
		t.Error("a slug that never claimed must not be named")
	}
}

func TestClaims_RemoveReportsWhatWent(t *testing.T) {
	s := testStore(t)
	ctx := context.Background()
	for _, ins := range [][]any{{"platform", "PLAT", nil}, {"platform", "PLAT", "a"}, {"platform", "INFRA", "x"}} {
		if _, err := s.pool.Exec(ctx, `INSERT INTO team_claims (team_slug, project_key, repo_slug, claimed_by) VALUES ($1, $2, $3, 'seed')`, ins...); err != nil {
			t.Fatal(err)
		}
	}
	removed, err := s.RemoveClaims(ctx, "platform", []config.ProjectScope{{Key: "PLAT"}, {Key: "INFRA", Repos: []string{"x", "y"}}})
	if err != nil || !reflect.DeepEqual(removed, []string{"PLAT", "PLAT/a", "INFRA/x"}) {
		t.Errorf("removed = %v, err = %v", removed, err)
	}
	if got, _ := s.ListClaims(ctx, "platform"); len(got) != 0 {
		t.Errorf("left: %+v", got)
	}
}

func TestClaims_ConcurrentFirstClaimsSerialise(t *testing.T) {
	s := testStore(t)
	ctx := context.Background()
	// Two first claims on the same project: both FOR UPDATE reads would see
	// no rows. The advisory lock makes the second wait for the first to
	// commit and then see its row, so the loser gets the ordinary conflict.
	tx1, err := s.pool.Begin(ctx)
	if err != nil {
		t.Fatal(err)
	}
	added := []string{}
	if err := s.addClaims(ctx, tx1, "platform", []config.ProjectScope{{Key: "RACE"}}, "jan", &added); err != nil {
		t.Fatal(err)
	}
	result := make(chan error, 1)
	go func() {
		_, err := s.AddClaims(ctx, "payments", []config.ProjectScope{{Key: "RACE", Repos: []string{"x"}}}, "jan")
		result <- err
	}()
	select {
	case err := <-result:
		t.Fatalf("the second claim must block behind the first, got %v", err)
	case <-time.After(300 * time.Millisecond):
	}
	if err := tx1.Commit(ctx); err != nil {
		t.Fatal(err)
	}
	conflict(t, <-result, "RACE is claimed by team platform")
	if got, _ := s.ListClaims(ctx, "platform"); !reflect.DeepEqual(got, []config.ProjectScope{{Key: "RACE"}}) {
		t.Errorf("winner = %+v", got)
	}
	if got, _ := s.ListClaims(ctx, "payments"); len(got) != 0 {
		t.Errorf("loser wrote %+v", got)
	}
}

func TestPullRequest_ReopenedAfterDeclineStartsFreshButDedups(t *testing.T) {
	s := testStore(t)
	ctx := context.Background()
	id := upsert(t, s, key, "a")
	runID := run(t, s, id, "a", nil, "m")
	if err := s.InsertFinding(ctx, Finding{PullRequestID: id, RunID: runID, FilePath: "a.go", LineNumber: 1, Severity: "minor", CommentText: "x"}); err != nil {
		t.Fatal(err)
	}
	if err := s.MarkDeclined(ctx, key); err != nil {
		t.Fatal(err)
	}
	if _, ok, _ := s.GetLastReviewedCommit(ctx, key); ok {
		t.Error("a declined PR has no pointer: the next review is full")
	}
	if got, _ := s.ExistingFindings(ctx, key); len(got) != 1 {
		t.Error("its findings are still on Bitbucket, so they still count for dedup")
	}
	upsert(t, s, key, "b")
	if c, ok, _ := s.GetLastReviewedCommit(ctx, key); !ok || c != "b" {
		t.Errorf("reopened PR pointer = %q %v, want b", c, ok)
	}
}

// The decline's rollup stamps riptide_emitted_at. A reopened PR's later merge
// must emit again, cumulative, or its outcome and spend never reach riptide;
// the reopen need not write a PR row (its review may be skipped or fail).
func TestRollup_MergeAfterDeclineEmitsAgain(t *testing.T) {
	s := testStore(t)
	ctx := context.Background()
	id := upsert(t, s, key, "a")
	run(t, s, id, "a", nil, "m")
	if err := s.MarkDeclined(ctx, key); err != nil {
		t.Fatal(err)
	}
	if snap, _ := s.ClaimRollup(ctx, key, RollupFinal{}); snap == nil || snap.Runs != 1 {
		t.Fatalf("declined rollup = %+v, want 1 run", snap)
	}
	// Reopened: a billed mention run lands, but no review upserts the row.
	run(t, s, id, "b", nil, "m")
	merged := func() *RollupSnapshot {
		t.Helper()
		if err := s.MarkMerged(ctx, key); err != nil {
			t.Fatal(err)
		}
		snap, err := s.ClaimRollup(ctx, key, RollupFinal{})
		if err != nil {
			t.Fatal(err)
		}
		return snap
	}
	if snap := merged(); snap == nil || snap.Runs != 2 {
		t.Fatalf("merged rollup after reopen = %+v, want 2 runs (cumulative)", snap)
	}
	if again := merged(); again != nil {
		t.Error("a redelivered pr:merged emitted twice")
	}
}

// Bitbucket deletes a declined PR without reopening it: the decline stays
// the PR's only rollup.
func TestRollup_DeleteAfterDeclineEmitsNothing(t *testing.T) {
	s := testStore(t)
	ctx := context.Background()
	id := upsert(t, s, key, "a")
	run(t, s, id, "a", nil, "m")
	if err := s.MarkDeclined(ctx, key); err != nil {
		t.Fatal(err)
	}
	if snap, _ := s.ClaimRollup(ctx, key, RollupFinal{}); snap == nil {
		t.Fatal("declined rollup missing")
	}
	if err := s.MarkDeleted(ctx, key); err != nil {
		t.Fatal(err)
	}
	if snap, _ := s.ClaimRollup(ctx, key, RollupFinal{}); snap != nil {
		t.Errorf("deleted after decline emitted %+v", snap)
	}
}

// The daily queries bucket with date_trunc('day'), which uses the session
// TimeZone. The session is pinned to UTC, so a server configured for another
// zone cannot shift every bucket a day away from its label.
func TestSessionTimeZoneIsUTC(t *testing.T) {
	s := testStore(t)
	var tz string
	if err := s.pool.QueryRow(context.Background(), `SHOW timezone`).Scan(&tz); err != nil {
		t.Fatal(err)
	}
	if tz != "UTC" {
		t.Errorf("session timezone = %q, want UTC", tz)
	}
}

// PRCost is what the PR spent: priced runs plus the run-less attempts that
// were billed (an unparseable response). Nil only when neither is priced.
func TestPRCost_IncludesBilledAttempts(t *testing.T) {
	s := testStore(t)
	ctx := context.Background()
	id := upsert(t, s, key, "a")
	attempt := Attempt{Key: key, TeamSlug: "platform", Kind: RunAuto, Outcome: "unparseable", CostNanoUSD: nano(400)}
	if _, err := s.InsertAttempt(ctx, attempt); err != nil {
		t.Fatal(err)
	}
	if c, _ := s.PRCost(ctx, key); c == nil || *c != 400 {
		t.Errorf("attempt only: cost = %v, want 400", c)
	}
	run(t, s, id, "a", nano(600), "m")
	if c, _ := s.PRCost(ctx, key); c == nil || *c != 1000 {
		t.Errorf("run + attempt: cost = %v, want 1000", c)
	}
	// The frozen merge cost is the same figure the cap enforced.
	if c, _ := s.FreezeFinalCost(ctx, key); c == nil || *c != 1000 {
		t.Errorf("frozen = %v, want 1000", c)
	}
	other := PRKey{Project: key.Project, Repo: key.Repo, PRID: key.PRID + 1}
	if c, _ := s.PRCost(ctx, other); c != nil {
		t.Errorf("nothing priced: cost = %v, want nil", *c)
	}

	// Giving the repo up purges the row and its runs. Claimed again, the PR
	// starts from zero: the old row's attempts must not come back.
	if _, err := s.PurgeProject(ctx, "platform", key.Project, nil); err != nil {
		t.Fatal(err)
	}
	upsert(t, s, key, "b")
	if c, _ := s.PRCost(ctx, key); c != nil {
		t.Errorf("after purge and re-claim: cost = %v, want nil", *c)
	}
}

// A PR billed only for unparseable responses tripped the cap and froze a
// cost, yet its rollup needed a run row, so FinOps never saw the spend.
func TestRollup_AttemptOnlySpendIsClaimed(t *testing.T) {
	s := testStore(t)
	ctx := context.Background()
	upsert(t, s, key, "a")
	unpriced := Attempt{Key: key, TeamSlug: "platform", Kind: RunAuto, Outcome: "error"}
	if _, err := s.InsertAttempt(ctx, unpriced); err != nil {
		t.Fatal(err)
	}
	if snap, _ := s.ClaimRollup(ctx, key, RollupFinal{}); snap != nil {
		t.Fatalf("nothing billed: snapshot = %+v, want nil", snap)
	}
	billed := Attempt{Key: key, TeamSlug: "platform", Kind: RunAuto, Outcome: "unparseable", CostNanoUSD: nano(400)}
	if _, err := s.InsertAttempt(ctx, billed); err != nil {
		t.Fatal(err)
	}
	snap, err := s.ClaimRollup(ctx, key, RollupFinal{SourceCommit: str("head")})
	if err != nil || snap == nil {
		t.Fatalf("claim: %v %v", snap, err)
	}
	if snap.Runs != 0 || snap.CostNanoUSD == nil || *snap.CostNanoUSD != 400 || len(snap.Models) != 0 {
		t.Errorf("snapshot = %+v, want 0 runs, cost 400, no models", snap)
	}
	if snap.SourceCommit == nil || *snap.SourceCommit != "head" || snap.FirstReviewAt.IsZero() {
		t.Errorf("source = %v, first = %v", snap.SourceCommit, snap.FirstReviewAt)
	}
}

// 0004's backfill marks every slug that ever held a claim it can still see:
// claim rows, PR rows, attempt rows. Claim rows alone missed a team that had
// removed its last claim before the upgrade, and its first boot re-seeded it.
func TestMigrate0004_BackfillsEverySlugThatHeldAClaim(t *testing.T) {
	s := testStore(t)
	ctx := context.Background()
	if _, err := s.pool.Exec(ctx, `DROP TABLE team_claims_seeded;
		DELETE FROM schema_migrations WHERE name = '0004_claims_seeded.sql'`); err != nil {
		t.Fatal(err)
	}
	if _, err := s.pool.Exec(ctx, `INSERT INTO team_claims (team_slug, project_key, claimed_by) VALUES ('platform', 'PLAT', 'x')`); err != nil {
		t.Fatal(err)
	}
	if _, err := s.UpsertPullRequest(ctx, PRUpsert{Key: key, TeamSlug: "ops"}); err != nil {
		t.Fatal(err)
	}
	if _, err := s.InsertAttempt(ctx, Attempt{Key: key, TeamSlug: "payments", Kind: RunAuto, Outcome: "error"}); err != nil {
		t.Fatal(err)
	}
	if err := s.PutSettings(ctx, "idle", TeamSettings{ExcludeRepos: []string{"*-infra"}}, "x"); err != nil {
		t.Fatal(err)
	}
	if err := s.Migrate(ctx); err != nil {
		t.Fatal(err)
	}
	all, err := s.ListAllClaims(ctx)
	if err != nil {
		t.Fatal(err)
	}
	got := slices.Sorted(maps.Keys(all))
	if want := []string{"ops", "payments", "platform"}; !reflect.DeepEqual(got, want) {
		t.Errorf("known slugs = %v, want %v (a settings row alone is no claim)", got, want)
	}
}

// KeepPointer leaves the stored pointer alone; without it nil writes NULL.
func TestPullRequest_KeepPointer(t *testing.T) {
	s := testStore(t)
	ctx := context.Background()
	upsert(t, s, key, "a")
	if _, err := s.UpsertPullRequest(ctx, PRUpsert{Key: key, TeamSlug: "platform", KeepPointer: true}); err != nil {
		t.Fatal(err)
	}
	if c, ok, _ := s.GetLastReviewedCommit(ctx, key); !ok || c != "a" {
		t.Errorf("pointer = %q %v, want a kept", c, ok)
	}
	if _, err := s.UpsertPullRequest(ctx, PRUpsert{Key: key, TeamSlug: "platform"}); err != nil {
		t.Fatal(err)
	}
	if _, ok, _ := s.GetLastReviewedCommit(ctx, key); ok {
		t.Error("nil without KeepPointer must NULL the pointer")
	}
}

func TestSettings_RoundTrip(t *testing.T) {
	s := testStore(t)
	ctx := context.Background()
	if all, err := s.GetAllSettings(ctx); err != nil || len(all) != 0 {
		t.Fatalf("no rows = %v %v", all, err)
	}
	if err := s.PutSettings(ctx, "platform", TeamSettings{AutoReviewAuthors: []string{"a"}, IgnoreAuthors: nil, ExcludeRepos: []string{"*-infra"},
		ExcludeSourceBranches: []string{"dependabot/*"}}, "jan"); err != nil {
		t.Fatal(err)
	}
	all, _ := s.GetAllSettings(ctx)
	if !reflect.DeepEqual(all["platform"], TeamSettings{AutoReviewAuthors: []string{"a"}, IgnoreAuthors: []string{}, ExcludeRepos: []string{"*-infra"},
		ExcludeSourceBranches: []string{"dependabot/*"}, ExcludeTargetBranches: []string{}, AgentsMDName: "AGENTS.md"}) {
		t.Errorf("settings = %+v", all["platform"])
	}
	_ = s.PutSettings(ctx, "platform", TeamSettings{AgentsMDName: "REVIEW.md"}, "jan")
	if all, _ = s.GetAllSettings(ctx); all["platform"].AgentsMDName != "REVIEW.md" {
		t.Errorf("agents_md_name not stored: %+v", all["platform"])
	}
	_ = s.PutSettings(ctx, "platform", TeamSettings{AutoReviewAuthors: []string{"b"}, ExcludeRepos: []string{}}, "jan")
	all, _ = s.GetAllSettings(ctx)
	if !reflect.DeepEqual(all["platform"].AutoReviewAuthors, []string{"b"}) || len(all["platform"].ExcludeRepos) != 0 {
		t.Errorf("all = %+v", all)
	}
	_ = s.PutSettings(ctx, "platform", TeamSettings{UsePRDescription: true}, "jan")
	all, _ = s.GetAllSettings(ctx)
	if !all["platform"].UsePRDescription {
		t.Errorf("use_pr_description not stored: %+v", all["platform"])
	}
}

// A row written without the column, as every row before 0005 was, reads
// the PR description switch as on.
func TestSettings_PRDescriptionDefaultsOn(t *testing.T) {
	s := testStore(t)
	ctx := context.Background()
	if _, err := s.pool.Exec(ctx, `INSERT INTO team_settings (team_slug) VALUES ('old')`); err != nil {
		t.Fatal(err)
	}
	all, err := s.GetAllSettings(ctx)
	if err != nil {
		t.Fatal(err)
	}
	if !all["old"].UsePRDescription {
		t.Errorf("use_pr_description = false on a row that never set it")
	}
	if !all["old"].CreateTasks {
		t.Errorf("create_tasks = false on a row that never set it")
	}
	if all["old"].AgentsMDName != "AGENTS.md" {
		t.Errorf("agents_md_name = %q on a row that never set it", all["old"].AgentsMDName)
	}
	// A path is refused by the database too, not only by the API.
	if _, err := s.pool.Exec(ctx, `UPDATE team_settings SET agents_md_name = 'docs/REVIEW.md' WHERE team_slug = 'old'`); err == nil {
		t.Error("a path was stored as agents_md_name")
	}
	_ = s.PutSettings(ctx, "old", TeamSettings{UsePRDescription: true}, "jan")
	if all, _ = s.GetAllSettings(ctx); all["old"].CreateTasks {
		t.Errorf("create_tasks false not stored")
	}
}

// The SNAPSHOT tasks: none on a fresh row, written and read back by the
// PR's key, cleared; no row is 0 and none.
func TestSnapshotTasks_RoundTrip(t *testing.T) {
	s := testStore(t)
	ctx := context.Background()
	id := upsert(t, s, key, "a")
	row, got, err := s.SnapshotTasks(ctx, key)
	if err != nil || row != id || len(got) != 0 {
		t.Fatalf("fresh = %d %+v, %v", row, got, err)
	}
	want := []SnapshotTask{{ID: 77, Keys: []string{"pom.xml <version>1-SNAPSHOT</version> 1"}, Open: true}, {ID: 80, Keys: []string{"b 2"}}}
	if err := s.SetSnapshotTasks(ctx, id, want); err != nil {
		t.Fatal(err)
	}
	if _, got, _ = s.SnapshotTasks(ctx, key); !reflect.DeepEqual(got, want) {
		t.Fatalf("read = %+v", got)
	}
	if err := s.SetSnapshotTasks(ctx, id, nil); err != nil {
		t.Fatal(err)
	}
	if _, got, _ = s.SnapshotTasks(ctx, key); len(got) != 0 {
		t.Fatalf("cleared = %+v", got)
	}
	other := key
	other.PRID = 999999
	if row, got, err = s.SnapshotTasks(ctx, other); err != nil || row != 0 || got != nil {
		t.Fatalf("no row = %d %+v, %v", row, got, err)
	}
}

// A reply the bot posted is found by its comment id on its PR only, is
// gone with the PR, and is not found once the PR is merged.
func TestBotReplies_FoundScopedAndGoneWithThePR(t *testing.T) {
	s := testStore(t)
	ctx := context.Background()
	id := upsert(t, s, key, "a")

	if err := s.InsertBotReply(ctx, key, 600, BotReplyQuestion); err != nil {
		t.Fatal(err)
	}
	if err := s.InsertBotReply(ctx, key, 600, BotReplyQuestion); err != nil {
		t.Fatalf("a replayed id must be kept once, got %v", err)
	}
	b, err := s.BotReplyByComment(ctx, key, 600)
	if err != nil || b == nil || b.CommentID != 600 || b.Kind != BotReplyQuestion {
		t.Fatalf("bot reply = %+v, err = %v", b, err)
	}
	other := key
	other.PRID++
	if b, err := s.BotReplyByComment(ctx, other, 600); err != nil || b != nil {
		t.Errorf("another PR's lookup = %+v, %v: the comment id is scoped to its PR", b, err)
	}
	if b, err := s.BotReplyByComment(ctx, key, 999); err != nil || b != nil {
		t.Errorf("unknown comment = %+v, %v", b, err)
	}
	// A PR without a row records nothing and is no error: a language
	// confirmation on a PR never reviewed.
	if err := s.InsertBotReply(ctx, other, 601, BotReplyQuestion); err != nil {
		t.Errorf("insert for a PR without a row = %v, want none", err)
	}
	if err := s.InsertBotReply(ctx, key, 602, "banner"); err == nil {
		t.Error("an unknown kind must be refused by the schema")
	}

	if err := s.MarkMerged(ctx, key); err != nil {
		t.Fatal(err)
	}
	if b, _ := s.BotReplyByComment(ctx, key, 600); b != nil {
		t.Errorf("a merged PR's reply is still found: %+v", b)
	}

	if _, err := s.pool.Exec(ctx, `DELETE FROM pull_requests WHERE id = $1`, id); err != nil {
		t.Fatal(err)
	}
	var n int
	if err := s.pool.QueryRow(ctx, `SELECT count(*) FROM bot_replies`).Scan(&n); err != nil || n != 0 {
		t.Errorf("bot_replies after the PR's delete = %d, %v, want none", n, err)
	}
}
