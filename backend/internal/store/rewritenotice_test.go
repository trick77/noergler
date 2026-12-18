package store

import (
	"context"
	"errors"
	"sync"
	"testing"
	"time"

	"github.com/jackc/pgx/v5"
)

// t0 is microsecond-exact: Postgres keeps no nanoseconds.
var t0 = time.Date(2026, 12, 1, 9, 0, 0, 0, time.UTC)

func fingerprint(t *testing.T, s *Store, k PRKey) string {
	t.Helper()
	sum, err := s.ReviewedDiffSHA256(context.Background(), k)
	if err != nil {
		t.Fatal(err)
	}
	return sum
}

func prNoticeAt(t *testing.T, s *Store, prID int64) *time.Time {
	t.Helper()
	var at *time.Time
	if err := s.pool.QueryRow(context.Background(), `SELECT rewrite_notice_at FROM pull_requests WHERE id = $1`, prID).Scan(&at); err != nil {
		t.Fatal(err)
	}
	return at
}

// userNoticeAt is the pusher's row; nil when there is none.
func userNoticeAt(t *testing.T, s *Store, userID int) *time.Time {
	t.Helper()
	var at time.Time
	err := s.pool.QueryRow(context.Background(), `SELECT last_notice_at FROM rewrite_notices WHERE user_id = $1`, userID).Scan(&at)
	if errors.Is(err, pgx.ErrNoRows) {
		return nil
	}
	if err != nil {
		t.Fatal(err)
	}
	return &at
}

func reserve(t *testing.T, s *Store, prID int64, userID int, now time.Time) (RewriteReservation, bool) {
	t.Helper()
	res, ok, err := s.ReserveRewriteNotice(context.Background(), prID, userID, now)
	if err != nil {
		t.Fatal(err)
	}
	return res, ok
}

// The fingerprint goes with the pointer: KeepPointer and KeepFingerprint
// keep it, a plain upsert writes what it is given, nil included.
func TestPullRequest_ReviewedDiffFingerprint(t *testing.T) {
	t.Parallel()
	s := testStore(t)
	ctx := context.Background()
	if got := fingerprint(t, s, key); got != "" {
		t.Fatalf("no row: %q, want empty", got)
	}
	up := func(u PRUpsert) {
		t.Helper()
		u.Key, u.TeamSlug, u.Author, u.Title = key, "platform", str("alice"), str("t")
		if _, err := s.UpsertPullRequest(ctx, u); err != nil {
			t.Fatal(err)
		}
	}
	pointer := func() string {
		t.Helper()
		c, _, err := s.GetLastReviewedCommit(ctx, key)
		if err != nil {
			t.Fatal(err)
		}
		return c
	}
	up(PRUpsert{LastReviewedCommit: str("a1"), ReviewedDiffSHA256: str("fa")})
	if got := fingerprint(t, s, key); got != "fa" {
		t.Fatalf("insert: %q, want fa", got)
	}
	up(PRUpsert{LastReviewedCommit: str("a1"), ReviewedDiffSHA256: str("fb")})
	if got := fingerprint(t, s, key); got != "fb" {
		t.Fatalf("update: %q, want fb", got)
	}
	up(PRUpsert{LastReviewedCommit: str("zz"), KeepPointer: true})
	if got, p := fingerprint(t, s, key), pointer(); got != "fb" || p != "a1" {
		t.Fatalf("KeepPointer: %q at %q, want fb at a1", got, p)
	}
	up(PRUpsert{LastReviewedCommit: str("b2"), KeepFingerprint: true})
	if got, p := fingerprint(t, s, key), pointer(); got != "fb" || p != "b2" {
		t.Fatalf("KeepFingerprint: %q at %q, want fb at b2", got, p)
	}
	up(PRUpsert{LastReviewedCommit: str("c3")})
	if got, p := fingerprint(t, s, key), pointer(); got != "" || p != "c3" {
		t.Fatalf("plain upsert: %q at %q, want cleared at c3", got, p)
	}
	if got := fingerprint(t, s, PRKey{Project: "PLAT", Repo: "api", PRID: 8}); got != "" {
		t.Errorf("other PR: %q, want empty", got)
	}
}

func TestRewriteFullReviews_CountsAndReportsNotice(t *testing.T) {
	t.Parallel()
	s := testStore(t)
	ctx := context.Background()
	pr := upsert(t, s, key, "a1")
	for want := 1; want <= 2; want++ {
		n, noticed, err := s.IncrementRewriteFullReviews(ctx, pr)
		if err != nil || n != want || noticed {
			t.Fatalf("increment %d: %d, %v, %v", want, n, noticed, err)
		}
	}
	if _, ok := reserve(t, s, pr, 42, t0); !ok {
		t.Fatal("reserve: not ok")
	}
	n, noticed, err := s.IncrementRewriteFullReviews(ctx, pr)
	if err != nil || n != 3 || !noticed {
		t.Fatalf("after notice: %d, %v, %v, want 3, noticed", n, noticed, err)
	}
}

// AC-4: one notice per pusher per 7 days over all PRs; pushers are apart.
func TestReserveRewriteNotice_WeeklyPerPusher(t *testing.T) {
	t.Parallel()
	s := testStore(t)
	pr1 := upsert(t, s, PRKey{Project: "PLAT", Repo: "api", PRID: 1}, "a")
	pr2 := upsert(t, s, PRKey{Project: "OPS", Repo: "infra", PRID: 2}, "b")
	pr3 := upsert(t, s, PRKey{Project: "OPS", Repo: "infra", PRID: 3}, "c")
	if _, ok := reserve(t, s, pr1, 42, t0); !ok {
		t.Fatal("first: not ok")
	}
	if _, ok := reserve(t, s, pr2, 42, t0.Add(7*24*time.Hour-time.Hour)); ok {
		t.Fatal("6d23h later: ok, want blocked")
	}
	if at := prNoticeAt(t, s, pr2); at != nil {
		t.Fatalf("blocked PR's rewrite_notice_at = %v, want NULL", at)
	}
	if _, ok := reserve(t, s, pr3, 7, t0.Add(time.Hour)); !ok {
		t.Fatal("other pusher: not ok")
	}
	later := t0.Add(7 * 24 * time.Hour)
	res, ok := reserve(t, s, pr2, 42, later)
	if !ok {
		t.Fatal("7d later: not ok")
	}
	if res.PriorUserNoticeAt == nil || !res.PriorUserNoticeAt.Equal(t0) {
		t.Errorf("prior = %v, want %v", res.PriorUserNoticeAt, t0)
	}
	if at := userNoticeAt(t, s, 42); at == nil || !at.Equal(later) {
		t.Errorf("pusher row = %v, want %v", at, later)
	}
}

// One notice per PR: another pusher gets nothing there, and no row.
func TestReserveRewriteNotice_OncePerPR(t *testing.T) {
	t.Parallel()
	s := testStore(t)
	pr := upsert(t, s, key, "a1")
	if _, ok := reserve(t, s, pr, 42, t0); !ok {
		t.Fatal("first: not ok")
	}
	if _, ok := reserve(t, s, pr, 7, t0.Add(30*24*time.Hour)); ok {
		t.Fatal("second on the same PR: ok")
	}
	if at := userNoticeAt(t, s, 7); at != nil {
		t.Errorf("loser's row = %v, want none", at)
	}
	if at := prNoticeAt(t, s, pr); at == nil || !at.Equal(t0) {
		t.Errorf("PR notice = %v, want %v", at, t0)
	}
}

// A failed post gives both slots back: no prior row → gone, a prior row →
// its timestamp again.
func TestReleaseRewriteNotice_FreesBothSlots(t *testing.T) {
	t.Parallel()
	s := testStore(t)
	ctx := context.Background()
	pr1 := upsert(t, s, PRKey{Project: "PLAT", Repo: "api", PRID: 1}, "a")
	pr2 := upsert(t, s, PRKey{Project: "PLAT", Repo: "api", PRID: 2}, "b")

	res, ok := reserve(t, s, pr1, 42, t0)
	if !ok || res.PriorUserNoticeAt != nil {
		t.Fatalf("reserve: %v, prior %v", ok, res.PriorUserNoticeAt)
	}
	if err := s.ReleaseRewriteNotice(ctx, pr1, 42, res); err != nil {
		t.Fatal(err)
	}
	if at := prNoticeAt(t, s, pr1); at != nil {
		t.Errorf("PR slot after release = %v, want NULL", at)
	}
	if at := userNoticeAt(t, s, 42); at != nil {
		t.Errorf("pusher row after release = %v, want none", at)
	}
	if _, ok := reserve(t, s, pr2, 42, t0); !ok {
		t.Fatal("reserve after release (other PR): not ok")
	}

	later := t0.Add(8 * 24 * time.Hour)
	res, ok = reserve(t, s, pr1, 42, later)
	if !ok || res.PriorUserNoticeAt == nil || !res.PriorUserNoticeAt.Equal(t0) {
		t.Fatalf("reserve with prior row: %v, prior %v", ok, res.PriorUserNoticeAt)
	}
	if err := s.ReleaseRewriteNotice(ctx, pr1, 42, res); err != nil {
		t.Fatal(err)
	}
	if at := userNoticeAt(t, s, 42); at == nil || !at.Equal(t0) {
		t.Errorf("pusher row after release = %v, want %v restored", at, t0)
	}
	if at := prNoticeAt(t, s, pr1); at != nil {
		t.Errorf("PR slot after release = %v, want NULL", at)
	}
	if _, ok := reserve(t, s, pr1, 42, later); !ok {
		t.Fatal("reserve after second release: not ok")
	}
}

// Concurrent reservations for one pusher on different PRs: exactly one wins.
func TestReserveRewriteNotice_ConcurrentOneWins(t *testing.T) {
	t.Parallel()
	s := testStore(t)
	const n = 6
	prs := make([]int64, n)
	for i := range prs {
		prs[i] = upsert(t, s, PRKey{Project: "PLAT", Repo: "api", PRID: 100 + i}, "a")
	}
	var wg sync.WaitGroup
	oks := make(chan bool, n)
	errs := make(chan error, n)
	for _, pr := range prs {
		wg.Go(func() {
			_, ok, err := s.ReserveRewriteNotice(context.Background(), pr, 42, t0)
			oks <- ok
			errs <- err
		})
	}
	wg.Wait()
	close(oks)
	close(errs)
	for err := range errs {
		if err != nil {
			t.Fatal(err)
		}
	}
	won := 0
	for ok := range oks {
		if ok {
			won++
		}
	}
	if won != 1 {
		t.Fatalf("winners = %d, want 1", won)
	}
	noticed := 0
	for _, pr := range prs {
		if prNoticeAt(t, s, pr) != nil {
			noticed++
		}
	}
	if noticed != 1 {
		t.Errorf("PRs with a notice = %d, want 1", noticed)
	}
}
