package scan

import (
	"context"
	"io"
	"log/slog"
	"maps"
	"slices"
	"sync"
	"sync/atomic"
	"testing"
	"testing/synctest"
	"time"
	_ "time/tzdata" // Europe/Zurich on a host without zoneinfo

	"github.com/trick77/noergler/internal/config"
	"github.com/trick77/noergler/internal/queue"
	"github.com/trick77/noergler/internal/store"
)

func date(y int, m time.Month, d int) time.Time { return time.Date(y, m, d, 0, 0, 0, 0, time.UTC) }

func TestDayOf(t *testing.T) {
	zurich, err := time.LoadLocation("Europe/Zurich")
	if err != nil {
		t.Fatal(err)
	}
	utc := func(y int, m time.Month, d, h, mi, s int) time.Time { return time.Date(y, m, d, h, mi, s, 0, time.UTC) }
	zh := func(y int, m time.Month, d, h, mi int) time.Time { return time.Date(y, m, d, h, mi, 0, 0, zurich) }
	cases := []struct {
		name   string
		now    time.Time
		hh, mm int
		want   time.Time
	}{
		{"just before 02:00", utc(2026, 12, 14, 1, 59, 59), 2, 0, date(2026, 12, 13)},
		{"at 02:00", utc(2026, 12, 14, 2, 0, 0), 2, 0, date(2026, 12, 14)},
		{"after 02:00", utc(2026, 12, 14, 2, 0, 1), 2, 0, date(2026, 12, 14)},
		{"late evening", utc(2026, 12, 14, 23, 59, 59), 2, 0, date(2026, 12, 14)},
		{"year boundary", utc(2027, 1, 1, 1, 0, 0), 2, 0, date(2026, 12, 31)},
		{"start 00:00 at midnight", utc(2026, 12, 14, 0, 0, 0), 0, 0, date(2026, 12, 14)},
		{"start 00:00 before midnight", utc(2026, 12, 13, 23, 59, 59), 0, 0, date(2026, 12, 13)},
		{"start 23:30 before", utc(2026, 12, 14, 23, 29, 0), 23, 30, date(2026, 12, 13)},
		{"start 23:30 at", utc(2026, 12, 14, 23, 30, 0), 23, 30, date(2026, 12, 14)},
		{"start 23:30 next morning", utc(2026, 12, 15, 10, 0, 0), 23, 30, date(2026, 12, 14)},
		{"now's location: Zurich 02:30", zh(2026, 12, 14, 2, 30), 2, 0, date(2026, 12, 14)},
		{"now's location: same instant in UTC", zh(2026, 12, 14, 2, 30).UTC(), 2, 0, date(2026, 12, 13)},
		{"spring forward, before the gap", zh(2026, 3, 29, 1, 59), 2, 30, date(2026, 3, 28)},
		{"spring forward, after the gap", zh(2026, 3, 29, 4, 0), 2, 30, date(2026, 3, 29)},
		{"fall back, before the repeat", zh(2026, 10, 25, 1, 0), 2, 30, date(2026, 10, 24)},
		{"fall back, after the repeat", zh(2026, 10, 25, 3, 0), 2, 30, date(2026, 10, 25)},
	}
	for _, c := range cases {
		if got := DayOf(c.now, c.hh, c.mm); !got.Equal(c.want) || got.Location() != time.UTC {
			t.Errorf("%s: DayOf(%s, %02d:%02d) = %s, want %s", c.name, c.now, c.hh, c.mm, got, c.want.Format(time.DateOnly))
		}
	}
}

// TestDayOf_dst walks the DST weekends minute by minute: the scan day only
// moves forward, one date at a time, and every date is a scan day once.
func TestDayOf_dst(t *testing.T) {
	zurich, err := time.LoadLocation("Europe/Zurich")
	if err != nil {
		t.Fatal(err)
	}
	// Noon to noon: 5 days later every start time below has passed again,
	// with or without the DST hour.
	for _, from := range []time.Time{time.Date(2026, 3, 27, 12, 0, 0, 0, zurich), time.Date(2026, 10, 23, 12, 0, 0, 0, zurich)} {
		for _, start := range [][2]int{{2, 30}, {2, 0}, {3, 0}, {0, 0}} {
			first := DayOf(from.In(zurich), start[0], start[1])
			prev, changedAt := first, time.Time{}
			for now := from; now.Before(from.Add(5 * 24 * time.Hour)); now = now.Add(time.Minute) {
				got := DayOf(now.In(zurich), start[0], start[1])
				if got.Equal(prev) {
					continue
				}
				if !got.Equal(prev.AddDate(0, 0, 1)) {
					t.Fatalf("from %s start %v: at %s day %s follows %s", from.Format(time.DateOnly), start, now.In(zurich), got, prev)
				}
				if !changedAt.IsZero() {
					if d := now.Sub(changedAt); d < 23*time.Hour || d > 25*time.Hour {
						t.Errorf("from %s start %v: scan day %s lasted %s", from.Format(time.DateOnly), start, prev.Format(time.DateOnly), d)
					}
				}
				prev, changedAt = got, now
			}
			if days := int(prev.Sub(first).Hours() / 24); days != 5 {
				t.Errorf("from %s start %v: %d scan days begun in 5 days, want 5", from.Format(time.DateOnly), start, days)
			}
		}
	}
}

// ---- scheduler world ----

// schedTeam is a team as both the runner and the scheduler see it.
type schedTeam struct {
	*fakeTeam
	blocked atomic.Bool
}

func (t *schedTeam) BitbucketBlocked(context.Context) bool { return t.blocked.Load() }

// pickRec is the scheduler's queue: it records each pick's team and puts
// the job on the harness's queue. mu is the world's: the fakes are not
// safe for concurrent use, so whatever the scheduler goroutine touches of
// them and whatever the test runs of the jobs holds it.
type pickRec struct {
	mu    *sync.Mutex
	q     *fakeQueue
	picks []string
}

func (p *pickRec) SubmitJob(key store.PRKey, team, name string, fn queue.JobFunc) string {
	p.mu.Lock()
	defer p.mu.Unlock()
	if name != "scan-pick" || key != store.ScanKey(team) {
		panic("scheduler queued " + name + " " + key.Tag())
	}
	p.picks = append(p.picks, team)
	return p.q.SubmitJob(key, team, name, fn)
}

func (p *pickRec) got() []string {
	p.mu.Lock()
	defer p.mu.Unlock()
	return slices.Clone(p.picks)
}

const schedInterval = 5 * time.Minute

// lockedDays is the store as the scheduler reads it, under the world's lock.
type lockedDays struct {
	mu *sync.Mutex
	st DayStore
}

func (l lockedDays) GetScanDay(ctx context.Context, team string, day time.Time) (store.ScanDay, bool, error) {
	l.mu.Lock()
	defer l.mu.Unlock()
	return l.st.GetScanDay(ctx, team, day)
}

type schedWorld struct {
	mu     sync.Mutex
	t      *testing.T
	h      *harness
	teams  map[string]*schedTeam
	rec    *pickRec
	s      *Scheduler
	cancel context.CancelFunc
	ticks  atomic.Int64
	// The clock: base at the bubble's epoch.
	base, epoch time.Time
}

// newSchedWorld is teams with repo "app" of files a.go and b.go (one chunk
// each), scan switched on, start of scan day 02:00 UTC, the clock at base.
// Call inside a synctest bubble.
func newSchedWorld(t *testing.T, base time.Time, slugs ...string) *schedWorld {
	h := newHarness(t, nil)
	w := &schedWorld{t: t, h: h, teams: map[string]*schedTeam{}, base: base, epoch: time.Now()}
	w.rec = &pickRec{mu: &w.mu, q: h.q}
	for _, slug := range slugs {
		cfg := &config.Team{Slug: slug, Projects: []config.ProjectScope{{Key: "P"}}}
		cfg.Review.SecurityScan = true
		bb := &fakeBB{h: h, project: "P", repos: oneRepo("a.go", "b.go")}
		w.teams[slug] = &schedTeam{fakeTeam: &fakeTeam{cfg: cfg, bb: bb, llm: &fakeLLM{h: h, ceiling: 100_000}}}
	}
	w.newRunner()
	return w
}

func (w *schedWorld) cfg() config.SecurityScan {
	return config.SecurityScan{StartHour: 2, MaxCallsPerDay: w.h.max, ChunkTokens: w.h.chunk}
}

// newRunner builds a fresh Runner on the same store: a restart.
func (w *schedWorld) newRunner() {
	w.h.r = New(Options{
		Store: w.h.st, Queue: w.h.q,
		Teams: func(slug string) (Team, bool) {
			t, ok := w.teams[slug]
			if !ok {
				return nil, false
			}
			return t, true
		},
		Count:         func(s string) int { return len(s) },
		Config:        w.cfg(),
		Log:           slog.New(slog.NewTextHandler(io.Discard, nil)),
		ScanTemplate:  "{scan_repo}\n{scan_files}",
		JudgeTemplate: "{judge_candidates}\n{judge_files}",
		Stopping:      func() bool { return w.s != nil && w.s.Stopping() },
	})
}

func (w *schedWorld) now() time.Time {
	w.ticks.Add(1)
	return w.base.Add(time.Since(w.epoch))
}

// start starts a scheduler over the current runner and waits for its
// first tick.
func (w *schedWorld) start() {
	w.t.Helper()
	ctx, cancel := context.WithCancel(context.Background())
	w.cancel = cancel
	w.s = NewScheduler(SchedulerOptions{
		Runner: w.h.r,
		Queue:  w.rec,
		Store:  lockedDays{&w.mu, w.h.st},
		// Map order: the scheduler sorts.
		Teams: func() []string { return slices.Collect(maps.Keys(w.teams)) },
		Runtime: func(slug string) (SchedTeam, bool) {
			t, ok := w.teams[slug]
			if !ok {
				return nil, false
			}
			return t, true
		},
		Config:   w.cfg(),
		Now:      w.now,
		Interval: schedInterval,
		Log:      slog.New(slog.NewTextHandler(io.Discard, nil)),
	})
	before := w.ticks.Load()
	w.s.Start(ctx)
	synctest.Wait()
	if w.ticks.Load() <= before {
		w.t.Fatal("no tick at start")
	}
}

func (w *schedWorld) stop() {
	w.cancel()
	w.s.Wait()
}

// tick lets the next check run and waits until it has.
func (w *schedWorld) tick() {
	w.t.Helper()
	before := w.ticks.Load()
	time.Sleep(schedInterval)
	synctest.Wait()
	if w.ticks.Load() <= before {
		w.t.Fatal("no tick")
	}
}

func (w *schedWorld) drain() {
	w.t.Helper()
	w.mu.Lock()
	defer w.mu.Unlock()
	w.h.drain()
}

func (w *schedWorld) runOne() {
	w.t.Helper()
	w.mu.Lock()
	defer w.mu.Unlock()
	w.h.runOne()
}

func (w *schedWorld) jobs() int {
	w.mu.Lock()
	defer w.mu.Unlock()
	return len(w.h.q.jobs)
}

func (w *schedWorld) scanCalls() int {
	w.mu.Lock()
	defer w.mu.Unlock()
	n := 0
	for _, t := range w.teams {
		n += len(t.llm.scanned)
	}
	return n
}

func (w *schedWorld) outcome(team string, day time.Time) string {
	d, ok, _ := lockedDays{&w.mu, w.h.st}.GetScanDay(context.Background(), team, day)
	if !ok {
		return "<no row>"
	}
	if d.FinishedAt == nil {
		return "<open>"
	}
	return *d.Outcome
}

func wantPicks(t *testing.T, got []string, want ...string) {
	t.Helper()
	if !slices.Equal(got, want) {
		t.Fatalf("picks = %v, want %v", got, want)
	}
}

// ---- scheduler tests ----

func TestScheduler_oncePerDay(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		w := newSchedWorld(t, time.Date(2026, 12, 14, 3, 0, 0, 0, time.UTC), "a")
		w.start()
		defer w.stop()
		wantPicks(t, w.rec.got(), "a")
		for range 3 {
			w.tick() // the pick is queued, not run: nothing more
		}
		wantPicks(t, w.rec.got(), "a")

		w.drain()
		if got := w.outcome("a", date(2026, 12, 14)); got != DayCompleted {
			t.Fatalf("day = %s", got)
		}
		for range 10 {
			w.tick()
		}
		wantPicks(t, w.rec.got(), "a")
		if w.jobs() != 0 {
			t.Fatalf("jobs queued after the day finished: %v", w.h.q.submitted)
		}

		// Next morning, past 02:00.
		time.Sleep(24 * time.Hour)
		synctest.Wait()
		wantPicks(t, w.rec.got(), "a", "a")
		w.drain()
		if got := w.outcome("a", date(2026, 12, 15)); got != DayCompleted {
			t.Fatalf("next day = %s", got)
		}
		if w.scanCalls() != 4 {
			t.Errorf("scan calls = %d, want 2 a day", w.scanCalls())
		}
	})
}

func TestScheduler_restartResumesWithinBudget(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		w := newSchedWorld(t, time.Date(2026, 12, 14, 3, 0, 0, 0, time.UTC), "a")
		w.h.max = 2
		w.teams["a"].bb.repos = oneRepo("a.go", "b.go", "c.go", "d.go")
		w.newRunner()
		w.start()
		w.runOne() // the pick
		w.runOne() // the first chunk: 1 call, the next chunk queued
		if w.scanCalls() != 1 || w.jobs() != 1 {
			t.Fatalf("calls %d, jobs %v", w.scanCalls(), w.h.q.submitted)
		}
		// Crash: the queued chunk is lost with the process.
		w.stop()
		w.h.q.jobs = nil

		w.newRunner()
		w.start()
		wantPicks(t, w.rec.got(), "a", "a")
		w.drain()
		if got := w.outcome("a", date(2026, 12, 14)); got != DayBudgetSpent {
			t.Fatalf("day = %s", got)
		}
		if len(w.h.st.scans) != 1 {
			t.Errorf("scans = %d, want the one resumed", len(w.h.st.scans))
		}
		for range 3 {
			w.tick()
		}
		w.stop()
		w.drain()
		wantPicks(t, w.rec.got(), "a", "a")
		if w.scanCalls() != 2 {
			t.Errorf("scan calls = %d, want the day's 2", w.scanCalls())
		}
		if sc := w.h.st.scans[0]; sc.FilesScanned != 2 {
			t.Errorf("files scanned = %d, want 2 (resumed, not restarted)", sc.FilesScanned)
		}
	})
}

func TestScheduler_noCatchUp(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		w := newSchedWorld(t, time.Date(2026, 12, 14, 3, 0, 0, 0, time.UTC), "a")
		w.start()
		w.drain()
		w.stop()

		time.Sleep(3 * 24 * time.Hour) // down
		w.newRunner()
		w.start()
		w.drain()
		for range 3 {
			w.tick()
		}
		w.stop()
		wantPicks(t, w.rec.got(), "a", "a")
		for d, want := range map[time.Time]string{
			date(2026, 12, 14): DayCompleted,
			date(2026, 12, 15): "<no row>",
			date(2026, 12, 16): "<no row>",
			date(2026, 12, 17): DayCompleted,
		} {
			if got := w.outcome("a", d); got != want {
				t.Errorf("%s: %s, want %s", d.Format(time.DateOnly), got, want)
			}
		}
	})
}

// The scheduler never asks whether an account is blocked (that may call
// Bitbucket): it queues the pick, and the pick, on the worker, claims
// nothing for a blocked team. The turn moves on, so b is not starved; a
// runs once unblocked the same day.
func TestScheduler_blockedTeamPickClaimsNothing(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		w := newSchedWorld(t, time.Date(2026, 12, 14, 3, 0, 0, 0, time.UTC), "a", "b")
		w.teams["a"].blocked.Store(true)
		w.start()
		defer w.stop()
		wantPicks(t, w.rec.got(), "a")
		w.mu.Lock()
		bb := w.h.bbCalls
		w.mu.Unlock()
		w.drain()
		w.mu.Lock()
		if w.h.bbCalls != bb {
			t.Errorf("blocked team's pick made %d Bitbucket calls", w.h.bbCalls-bb)
		}
		w.mu.Unlock()
		if got := w.outcome("a", date(2026, 12, 14)); got != "<no row>" {
			t.Fatalf("blocked team's day = %s, want unclaimed", got)
		}
		w.tick()
		wantPicks(t, w.rec.got(), "a", "b")
		w.drain()
		if got := w.outcome("b", date(2026, 12, 14)); got != DayCompleted {
			t.Fatalf("b's day = %s", got)
		}
		w.tick()
		w.drain()
		wantPicks(t, w.rec.got(), "a", "b", "a")
		if got := w.outcome("a", date(2026, 12, 14)); got != "<no row>" {
			t.Fatalf("blocked team's day = %s, want unclaimed", got)
		}

		w.teams["a"].blocked.Store(false)
		w.tick()
		wantPicks(t, w.rec.got(), "a", "b", "a", "a")
		w.drain()
		if got := w.outcome("a", date(2026, 12, 14)); got != DayCompleted {
			t.Errorf("a's day = %s", got)
		}
	})
}

func TestScheduler_oneChainProcessWide(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		w := newSchedWorld(t, time.Date(2026, 12, 14, 3, 0, 0, 0, time.UTC), "a", "b")
		w.start()
		defer w.stop()
		wantPicks(t, w.rec.got(), "a")
		w.tick() // a's pick queued, not run
		wantPicks(t, w.rec.got(), "a")
		w.runOne() // pick: a's chain runs, its chunk queued
		w.tick()
		w.runOne() // first chunk, the next queued
		w.tick()
		wantPicks(t, w.rec.got(), "a")
		w.drain()
		if got := w.outcome("a", date(2026, 12, 14)); got != DayCompleted {
			t.Fatalf("a's day = %s", got)
		}
		w.tick()
		wantPicks(t, w.rec.got(), "a", "b")
		w.drain()
		if got := w.outcome("b", date(2026, 12, 14)); got != DayCompleted {
			t.Fatalf("b's day = %s", got)
		}
	})
}

func TestScheduler_roundRobin(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		w := newSchedWorld(t, time.Date(2026, 12, 14, 3, 0, 0, 0, time.UTC), "a", "b", "c")
		// a cannot progress: its own account is blocked, the day stays
		// unclaimed.
		w.teams["a"].blocked.Store(true)
		w.start()
		defer w.stop()
		wantPicks(t, w.rec.got(), "a")
		w.drain()
		if got := w.outcome("a", date(2026, 12, 14)); got != "<no row>" {
			t.Fatalf("a's day = %s", got)
		}
		w.tick()
		wantPicks(t, w.rec.got(), "a", "b")
		w.drain()
		w.tick()
		wantPicks(t, w.rec.got(), "a", "b", "c")
		w.drain()
		w.tick()
		w.drain()
		w.tick()
		w.drain()
		// Only a is left: it is tried on every tick, nothing else starves.
		wantPicks(t, w.rec.got(), "a", "b", "c", "a", "a")
		for _, slug := range []string{"b", "c"} {
			if got := w.outcome(slug, date(2026, 12, 14)); got != DayCompleted {
				t.Errorf("%s's day = %s", slug, got)
			}
		}
	})
}

func TestScheduler_shutdown(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		w := newSchedWorld(t, time.Date(2026, 12, 14, 3, 0, 0, 0, time.UTC), "a", "b")
		w.s = NewScheduler(SchedulerOptions{})
		w.s.Wait() // before Start: returns
		if w.s.Stopping() {
			t.Fatal("Stopping before Start")
		}
		w.start()
		wantPicks(t, w.rec.got(), "a")
		w.runOne() // pick: a's first chunk queued
		if w.s.Stopping() {
			t.Fatal("Stopping while running")
		}

		w.stop()
		if !w.s.Stopping() {
			t.Fatal("Stopping false after the ctx ended")
		}
		w.runOne() // the queued chunk makes no call and queues nothing
		if w.scanCalls() != 0 {
			t.Fatalf("scan calls = %d", w.scanCalls())
		}
		if w.jobs() != 0 {
			t.Fatalf("queued while stopping: %v", w.h.q.submitted)
		}
		before := w.ticks.Load()
		time.Sleep(time.Hour)
		synctest.Wait()
		if w.ticks.Load() != before {
			t.Error("ticked after Wait returned")
		}
		wantPicks(t, w.rec.got(), "a")
	})
}

func TestScheduler_switchedOff(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		w := newSchedWorld(t, time.Date(2026, 12, 14, 3, 0, 0, 0, time.UTC), "a")
		w.teams["a"].cfg.Review.SecurityScan = false
		w.start()
		defer w.stop()
		w.tick()
		wantPicks(t, w.rec.got())
		if got := w.outcome("a", date(2026, 12, 14)); got != "<no row>" {
			t.Errorf("day = %s", got)
		}
	})
}

func TestScheduler_storeErrorNextTick(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		w := newSchedWorld(t, time.Date(2026, 12, 14, 3, 0, 0, 0, time.UTC), "a")
		fail := &failingDays{fakeStore: w.h.st}
		fail.fail.Store(true)
		ctx, cancel := context.WithCancel(context.Background())
		w.cancel = cancel
		w.s = NewScheduler(SchedulerOptions{
			Runner: w.h.r, Queue: w.rec, Store: lockedDays{&w.mu, fail},
			Teams:   func() []string { return []string{"a"} },
			Runtime: func(string) (SchedTeam, bool) { return w.teams["a"], true },
			Config:  w.cfg(), Now: w.now, Interval: schedInterval,
			Log: slog.New(slog.NewTextHandler(io.Discard, nil)),
		})
		w.s.Start(ctx)
		defer w.stop()
		synctest.Wait()
		w.tick()
		wantPicks(t, w.rec.got())
		fail.fail.Store(false)
		w.tick()
		wantPicks(t, w.rec.got(), "a")
	})
}

type failingDays struct {
	*fakeStore
	fail atomic.Bool
}

func (f *failingDays) GetScanDay(ctx context.Context, team string, day time.Time) (store.ScanDay, bool, error) {
	if f.fail.Load() {
		return store.ScanDay{}, false, context.DeadlineExceeded
	}
	return f.fakeStore.GetScanDay(ctx, team, day)
}

func TestRunner_pickJobSlot(t *testing.T) {
	h := newHarness(t, oneRepo("a.go"))
	job, ok := h.r.PickJob(testTeamSlug, day1)
	if !ok || !h.r.Busy(day1) {
		t.Fatal("slot not taken")
	}
	if _, ok := h.r.PickJob(testTeamSlug, day1); ok {
		t.Fatal("second pick for the same day while one is queued")
	}
	// A pick of an earlier day whose job never ran does not block the next.
	if h.r.Busy(day2) {
		t.Fatal("a lost pick of day1 blocks day2")
	}
	job2, ok := h.r.PickJob(testTeamSlug, day2)
	if !ok {
		t.Fatal("day2 pick refused")
	}
	job(context.Background(), h.sched) // the late day1 job leaves day2's slot alone
	if !h.r.Busy(day2) {
		t.Fatal("day1's job freed day2's slot")
	}
	h.drain()
	job2(context.Background(), h.sched)
	h.drain()
	if h.r.Busy(day2) {
		t.Error("slot kept after the chain ended")
	}

	// A panicking pick frees the slot too: a nil *fakeTeam in the
	// interface panics on Config().
	day3 := date(2026, 12, 3)
	job3, ok := h.r.PickJob(testTeamSlug, day3)
	if !ok {
		t.Fatal("pick refused")
	}
	var nilTeam *fakeTeam
	h.r.teams = func(string) (Team, bool) { return nilTeam, true }
	panicked := func() (p any) {
		defer func() { p = recover() }()
		job3(context.Background(), h.sched)
		return nil
	}()
	if panicked == nil {
		t.Fatal("pick did not panic")
	}
	if h.r.Busy(day3) {
		t.Error("slot kept after a panicking pick")
	}
}
