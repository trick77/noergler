package scan

import (
	"context"
	"fmt"
	"log/slog"
	"runtime/debug"
	"slices"
	"sync"
	"time"

	"github.com/trick77/noergler/internal/config"
	"github.com/trick77/noergler/internal/store"
	"github.com/trick77/ship/kit/logging"
)

// defaultInterval is how often the scheduler checks for a pick to queue.
const defaultInterval = 5 * time.Minute

// DayOf is the scan day now belongs to: the calendar date (in now's
// location) whose start of scan day (startHour:startMinute) passed last.
// Before the start time it is still yesterday's scan day. Returned as
// midnight UTC of that date, what the store's DATE column takes.
//
// A start time that does not exist on a date (spring forward) or exists
// twice (fall back) is resolved by time.Date to one instant on that date,
// so every date is exactly one scan day and the day only moves forward.
func DayOf(now time.Time, startHour, startMinute int) time.Time {
	y, m, d := now.Date()
	if now.Before(time.Date(y, m, d, startHour, startMinute, 0, 0, now.Location())) {
		y, m, d = time.Date(y, m, d-1, 12, 0, 0, 0, time.UTC).Date()
	}
	return time.Date(y, m, d, 0, 0, 0, 0, time.UTC)
}

// SchedTeam is an enabled team as the scheduler reads it: its settings
// only. Whether its own Bitbucket account is blocked is the pick's to ask,
// on the worker: the check may call Bitbucket.
type SchedTeam interface {
	Config() *config.Team
}

// DayStore is the part of the store the scheduler reads.
type DayStore interface {
	GetScanDay(ctx context.Context, team string, day time.Time) (store.ScanDay, bool, error)
}

// SchedulerOptions wire a Scheduler.
type SchedulerOptions struct {
	Runner *Runner
	Queue  Submitter
	Store  DayStore
	// Teams is the enabled team slugs.
	Teams func() []string
	// Runtime looks an enabled team up; false: unknown or disabled.
	Runtime func(slug string) (SchedTeam, bool)
	Config  config.SecurityScan
	// Now is the clock; nil = time.Now (the process's local time).
	Now func() time.Time
	// Interval between checks; 0 = 5 minutes.
	Interval time.Duration
	Log      *slog.Logger
}

// Scheduler queues the daily security scan: every Interval it queues one
// team's scan-pick job for the current scan day, while no scan chain runs
// and no pick waits in the queue. It never calls Bitbucket or the model
// itself: it reads the day rows and queues. Only today is ever claimed; a
// day missed while down is not caught up.
type Scheduler struct {
	o SchedulerOptions

	mu      sync.Mutex
	ctx     context.Context
	started bool
	// last is the team whose pick was queued last: the next walk starts
	// after it, so a team that cannot progress never starves the rest.
	last string

	wg sync.WaitGroup
}

// NewScheduler builds a Scheduler; nothing runs until Start.
func NewScheduler(o SchedulerOptions) *Scheduler {
	if o.Now == nil {
		o.Now = time.Now
	}
	if o.Interval <= 0 {
		o.Interval = defaultInterval
	}
	return &Scheduler{o: o}
}

// Start runs the checks on one goroutine: one right away, then every
// Interval, until ctx is done. A second call is a no-op.
func (s *Scheduler) Start(ctx context.Context) {
	s.mu.Lock()
	if s.started {
		s.mu.Unlock()
		return
	}
	s.started = true
	s.ctx = ctx
	s.mu.Unlock()

	s.wg.Add(1)
	go func() {
		defer s.wg.Done()
		t := time.NewTicker(s.o.Interval)
		defer t.Stop()
		for {
			s.tick(ctx)
			select {
			case <-ctx.Done():
				return
			case <-t.C:
			}
		}
	}()
}

// Wait returns once the goroutine has ended; at once before Start.
func (s *Scheduler) Wait() { s.wg.Wait() }

// Stopping is true once Start's ctx is done: the runner then queues no
// further chunk or pick.
func (s *Scheduler) Stopping() bool {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.ctx != nil && s.ctx.Err() != nil
}

// tick is one check. A panic is logged and the next tick runs.
func (s *Scheduler) tick(ctx context.Context) {
	defer func() {
		if p := recover(); p != nil {
			s.o.Log.ErrorContext(ctx, fmt.Sprintf("security scan scheduler panicked: %v", p),
				slog.String("stack", string(debug.Stack())))
		}
	}()
	if ctx.Err() != nil {
		return
	}
	day := DayOf(s.o.Now(), s.o.Config.StartHour, s.o.Config.StartMinute)
	if s.o.Runner.Busy(day) {
		return
	}
	slugs := slices.Clone(s.o.Teams())
	slices.Sort(slugs)
	s.mu.Lock()
	last := s.last
	s.mu.Unlock()
	start, _ := slices.BinarySearch(slugs, last)
	if start < len(slugs) && slugs[start] == last {
		start++
	}
	for i := range slugs {
		slug := slugs[(start+i)%len(slugs)]
		ok, err := s.eligible(ctx, slug, day)
		if err != nil {
			s.o.Log.WarnContext(logging.With(ctx, "team", slug), teamTag(slug)+": read scan day failed", logging.Err(err))
			return
		}
		if !ok {
			continue
		}
		if ctx.Err() != nil {
			return
		}
		job, ok := s.o.Runner.PickJob(slug, day)
		if !ok {
			return
		}
		s.mu.Lock()
		s.last = slug
		s.mu.Unlock()
		s.o.Queue.SubmitJob(store.ScanKey(slug), slug, "scan-pick", job)
		s.o.Log.InfoContext(logging.With(ctx, "team", slug),
			fmt.Sprintf("%s: pick queued for %s", teamTag(slug), day.Format(time.DateOnly)))
		return
	}
}

// eligible: the team's scan is on and its day is not finished. A blocked
// own account is the pick's to find: it leaves the day unclaimed, the
// walk's turn moves on to the next team, and a later tick the same day
// tries again.
func (s *Scheduler) eligible(ctx context.Context, slug string, day time.Time) (bool, error) {
	t, ok := s.o.Runtime(slug)
	if !ok || t == nil {
		return false, nil
	}
	cfg := t.Config()
	if cfg == nil || !cfg.Review.SecurityScan {
		return false, nil
	}
	sctx, cancel := context.WithTimeout(ctx, stageTimeout)
	d, found, err := s.o.Store.GetScanDay(sctx, slug, day)
	cancel()
	if err != nil {
		return false, err
	}
	return !found || d.FinishedAt == nil, nil
}
