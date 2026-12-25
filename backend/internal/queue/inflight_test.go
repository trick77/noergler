package queue

import (
	"context"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/trick77/noergler/internal/store"
	"github.com/trick77/noergler/internal/webhook"
	"github.com/trick77/ship/kit/waittest"
)

// hold marks a key in flight the way the staged pipeline will: the review
// returns while the work is still outstanding, and the hold is released
// later. Until the staged pipeline exists this is the only way to observe
// the set, because a synchronous review always releases before run loops.
func hold(q *Queue, k store.PRKey) {
	q.mu.Lock()
	q.inflight[k] = heldEntry{team: "payments", kind: "review", since: time.Now()}
	q.mu.Unlock()
}

func held(q *Queue, k store.PRKey) bool {
	q.mu.Lock()
	defer q.mu.Unlock()
	_, ok := q.inflight[k]
	return ok
}

// Supersede still reaches a held item: its pending payload is replaced and
// no second slot is enqueued, so a burst during an outstanding inference
// still collapses. Depth counts the held item: it is genuinely waiting.
func TestSupersedeReplacesHeldPayload(t *testing.T) {
	var mu sync.Mutex
	var titles []string

	q := New(syncReview(func(_ context.Context, _ string, p *webhook.Payload) {
		mu.Lock()
		titles = append(titles, p.PullRequest.Title)
		mu.Unlock()
	}), 1, 1, quietLogger())

	hold(q, key(1))
	if got := q.Submit(key(1), payload("first"), "t"); got != StatusQueued {
		t.Fatalf("first submit: %s", got)
	}
	for _, title := range []string{"second", "third"} {
		if got := q.Submit(key(1), payload(title), "t"); got != StatusSuperseded {
			t.Fatalf("%s submit: expected superseded, got %s", title, got)
		}
	}
	if d := q.Depth(); d != 1 {
		t.Fatalf("supersede must not enqueue a second slot, depth=%d", d)
	}

	q.Start(context.Background())
	defer stopQueue(t, q)
	q.done1(key(1))

	waitFor(t, func() bool {
		mu.Lock()
		defer mu.Unlock()
		return len(titles) == 1
	})
	mu.Lock()
	defer mu.Unlock()
	if titles[0] != "third" {
		t.Fatalf("expected the newest payload, got %q", titles[0])
	}
}

// A panicking review must not leave its key held: the worker recovers, and
// the next submit for that PR has to run.
func TestPanicReleasesTheHold(t *testing.T) {
	var calls int
	done := make(chan struct{}, 2)

	q := New(syncReview(func(context.Context, string, *webhook.Payload) {
		calls++
		done <- struct{}{}
		if calls == 1 {
			panic("boom")
		}
	}), 1, 1, quietLogger())

	q.Start(context.Background())
	defer stopQueue(t, q)

	q.Submit(key(1), payload("one"), "t")
	waittest.Done(t, "the panicking review", done)
	waitFor(t, func() bool { return !held(q, key(1)) })

	q.Submit(key(1), payload("two"), "t")
	waittest.Done(t, "the review after the panic", done)
}

// A review that hands off keeps its PR held after it returns. This is the
// case the whole set exists for: the staged pipeline returns from the
// worker while the inference call is still outstanding, and a second run of
// the same PR would race on the prior-commit pointer, the summary and the
// inline comments.
func TestHandoffKeepsTheHold(t *testing.T) {
	var runs atomic.Int32
	ran := make(chan struct{}, 4)

	q := New(func(context.Context, string, *webhook.Payload, Scheduler) bool {
		runs.Add(1)
		ran <- struct{}{}
		return true // work outlives this call
	}, 1, 1, quietLogger())

	q.Start(context.Background())
	defer stopQueue(t, q)

	q.Submit(key(1), payload("one"), "t")
	waittest.Done(t, "the review to run", ran)

	// Still held: the review returned but its work is outstanding.
	if !held(q, key(1)) {
		t.Fatal("a handed-off review must keep its PR held")
	}

	// A fresh submit for the same PR must not start a second run.
	q.Submit(key(1), payload("two"), "t")
	waitFor(t, func() bool { return q.Depth() == 1 })
	select {
	case <-ran:
		t.Fatal("a second run started while the first was outstanding")
	case <-time.After(50 * time.Millisecond):
	}

	// Whatever finishes the work releases the key, and the queued newer
	// payload then runs.
	q.done1(key(1))
	waittest.Done(t, "the review after the release", ran)
	if got := runs.Load(); got != 2 {
		t.Fatalf("runs = %d, want 2", got)
	}
}

// A lifecycle job for a held PR waits for that PR's review. Order matters
// per PR: ClaimRollup stamps the snapshot it reads and is never retried, so
// a merge rollup that overtook its review would miss that run's cost.
func TestJobForHeldPRWaitsForTheReview(t *testing.T) {
	var mu sync.Mutex
	var order []string

	q := New(syncReview(func(context.Context, string, *webhook.Payload) {
		mu.Lock()
		order = append(order, "review")
		mu.Unlock()
	}), 1, 1, quietLogger())

	record := func(what string) JobFunc {
		return func(context.Context, Scheduler) bool {
			mu.Lock()
			order = append(order, what)
			mu.Unlock()
			return false
		}
	}

	hold(q, key(1))
	q.Submit(key(1), payload("one"), "t")
	q.SubmitJob(key(1), "t", "job", record("merge-1"))
	// A job for an unheld PR behind them both. It must overtake, which is
	// what proves the worker really skipped the held pair instead of just
	// running everything in order.
	q.SubmitJob(key(2), "t", "job", record("merge-2"))

	q.Start(context.Background())
	defer stopQueue(t, q)

	waitFor(t, func() bool {
		mu.Lock()
		defer mu.Unlock()
		return len(order) == 1
	})

	mu.Lock()
	got := append([]string(nil), order...)
	mu.Unlock()
	if got[0] != "merge-2" {
		t.Fatalf("the unheld PR's job must run first, got %v", got)
	}
	if d := q.Depth(); d != 2 {
		t.Fatalf("both held items must still be queued, depth=%d", d)
	}

	q.done1(key(1))
	waitFor(t, func() bool {
		mu.Lock()
		defer mu.Unlock()
		return len(order) == 3
	})

	mu.Lock()
	defer mu.Unlock()
	if order[1] != "review" || order[2] != "merge-1" {
		t.Fatalf("merge must not overtake its own review, got %v", order)
	}
}
