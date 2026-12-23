package queue

import (
	"context"
	"log/slog"
	"sync"
	"testing"

	"github.com/trick77/noergler/internal/store"
	"github.com/trick77/noergler/internal/webhook"
	"github.com/trick77/ship/kit/waittest"
)

func discardLog() *slog.Logger {
	return slog.New(slog.DiscardHandler)
}

// A slot names the call that holds it. Work still waiting for a slot is in
// Staged and in no slot, and a call that ends, by return or by panic, leaves
// its slot free without moving the others.
func TestSnapshotNamesTheSlotHolders(t *testing.T) {
	q := New(nil, 2, 2, discardLog())
	pr := func(i int) store.PRKey { return store.PRKey{Project: "PAY", Repo: "ledger", PRID: i} }
	entered := make(chan int, 3)
	// Sent true, the call panics.
	end := map[int]chan bool{1: make(chan bool, 1), 2: make(chan bool, 1), 3: make(chan bool, 1)}
	spawn := func(i int) {
		q.Spawn(context.Background(), pr(i), "payments", "note", func(context.Context) {
			entered <- i
			if <-end[i] {
				panic("note exploded")
			}
		})
	}

	spawn(1)
	waittest.Recv(t, "call 1", entered)
	spawn(2)
	waittest.Recv(t, "call 2", entered)
	spawn(3) // no slot left

	s := q.Snapshot()
	if s.Staged != 3 || len(s.Slots) != 2 {
		t.Fatalf("staged %d, slots %+v; want 3 staged, 2 in a slot", s.Staged, s.Slots)
	}
	for i, it := range s.Slots {
		if it.Slot != i || it.Key != pr(i+1) || it.Team != "payments" || it.Kind != "note" || it.Since.IsZero() {
			t.Errorf("slot %d = %+v", i, it)
		}
	}

	end[1] <- true // 3 takes its slot, 2 stays where it is
	waittest.Recv(t, "call 3", entered)
	s = q.Snapshot()
	if len(s.Slots) != 2 || s.Slots[0].Key != pr(3) || s.Slots[1].Key != pr(2) {
		t.Errorf("after the panic: slots %+v, want 3 then 2", s.Slots)
	}

	end[2] <- false
	end[3] <- false
	q.infWG.Wait()
	if s = q.Snapshot(); len(s.Slots) != 0 || s.Staged != 0 {
		t.Errorf("idle pool: staged %d, slots %+v", s.Staged, s.Slots)
	}
}

// Depth deliberately excludes the in-flight item, so a snapshot that reported
// only a depth could not tell "nothing queued" from "nothing running". The
// two lists are separate for that reason.
func TestSnapshotSeparatesRunningFromWaiting(t *testing.T) {
	q := New(func(context.Context, string, *webhook.Payload, Scheduler) bool { return false }, 6, 2, discardLog())

	running := store.PRKey{Project: "PAY", Repo: "ledger", PRID: 1}
	hold(q, running)
	q.Submit(store.PRKey{Project: "PAY", Repo: "ledger", PRID: 2}, &webhook.Payload{}, "payments")

	s := q.Snapshot()

	if s.Capacity != 6 || s.PerTeam != 2 {
		t.Errorf("pool = %d/%d, want 6/2", s.Capacity, s.PerTeam)
	}
	if len(s.Running) != 1 || s.Running[0].Key != running {
		t.Fatalf("running = %+v, want just %v", s.Running, running)
	}
	if s.Running[0].Team != "payments" {
		t.Errorf("a running item must name its team, got %q", s.Running[0].Team)
	}
	if len(s.Waiting) != 1 {
		t.Fatalf("waiting = %d, want 1", len(s.Waiting))
	}
	if s.Waiting[0].Team != "payments" {
		t.Errorf("a waiting item must name its team, got %q", s.Waiting[0].Team)
	}
	if s.Depth != q.Depth() {
		t.Errorf("snapshot depth %d disagrees with Depth() %d", s.Depth, q.Depth())
	}
}

// The snapshot must not hand out the queue's own storage: a caller that
// ranged over it while the worker dequeued would race.
func TestSnapshotDoesNotAliasQueueState(t *testing.T) {
	q := New(func(context.Context, string, *webhook.Payload, Scheduler) bool { return false }, 2, 1, discardLog())
	key := store.PRKey{Project: "PAY", Repo: "ledger", PRID: 7}
	q.Submit(key, &webhook.Payload{}, "payments")

	s := q.Snapshot()
	s.Waiting[0].Team = "mutated"

	if got := q.Snapshot(); got.Waiting[0].Team != "payments" {
		t.Errorf("mutating a snapshot changed the queue: team = %q", got.Waiting[0].Team)
	}
}

// The dashboard polls Snapshot while the worker dequeues, holds and releases
// keys. It takes q.mu like every other reader, but the copy it makes is the
// part worth proving: a snapshot that handed out the queue's own slice or
// map would race here rather than at the lock.
func TestSnapshotRacesNothingWhileTheWorkerRuns(t *testing.T) {
	started := make(chan struct{}, 64)
	q := New(func(_ context.Context, _ string, _ *webhook.Payload, _ Scheduler) bool {
		select {
		case started <- struct{}{}:
		default:
		}
		return false
	}, 4, 2, discardLog())

	q.Start(context.Background())
	t.Cleanup(q.Stop)

	var wg sync.WaitGroup
	wg.Add(1)
	go func() {
		defer wg.Done()
		for i := range 200 {
			q.Submit(
				store.PRKey{Project: "PAY", Repo: "ledger", PRID: i % 17},
				&webhook.Payload{}, "payments",
			)
		}
	}()

	wg.Add(1)
	go func() {
		defer wg.Done()
		for range 400 {
			s := q.Snapshot()
			// Read every field the handler reads, so the race detector sees
			// the same accesses a real request makes.
			_ = s.Capacity + s.PerTeam + s.Staged + s.Depth
			for _, it := range s.Running {
				_ = it.Key.Tag() + it.Team + it.Kind
			}
			for _, it := range s.Waiting {
				_ = it.Key.Tag() + it.Team
			}
		}
	}()

	wg.Wait()
}
