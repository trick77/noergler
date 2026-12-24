package queue

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"slices"
	"strings"
	"sync"
	"testing"

	"github.com/trick77/noergler/internal/webhook"
	"github.com/trick77/ship/kit/logging"
	"github.com/trick77/ship/kit/waittest"
)

// syncBuf is a log sink the test may read while the worker still writes it.
type syncBuf struct {
	mu  sync.Mutex
	buf bytes.Buffer
}

func (b *syncBuf) Write(p []byte) (int, error) {
	b.mu.Lock()
	defer b.mu.Unlock()
	return b.buf.Write(p)
}

func (b *syncBuf) String() string {
	b.mu.Lock()
	defer b.mu.Unlock()
	return b.buf.String()
}

// await fails the test instead of hanging the package when ch never closes.
func await(t *testing.T, ch <-chan struct{}, what string) {
	t.Helper()
	waittest.Done(t, what, ch)
}

// The worker's end-of-turn line says what the turn did. A staged review has
// only been prepared when the worker moves on, and its inference and posting
// follow under the same tag, so the queue never says "completed": that word
// was read as "review finished, no inference" in prod. The review's own
// completion line (review.post) is the one completion per run. A review
// that did not hand off exited in prepare and says so; a recovered panic
// says failed, not done. Every queue line on a PR carries team.
func TestQueueLogSaysWhatEachTurnDid(t *testing.T) {
	var buf syncBuf
	log, err := logging.Setup(logging.Options{Level: "info", Format: logging.ECS, Service: "noergler", Writer: &buf})
	if err != nil {
		t.Fatal(err)
	}

	posted := make(chan struct{})
	q := New(func(ctx context.Context, team string, p *webhook.Payload, sched Scheduler) bool {
		if p.PullRequest.ID == 3 {
			return false // a prepare exit: skipped, nothing staged
		}
		sched.Stage(ctx, key(p.PullRequest.ID), team,
			func(context.Context) {},
			func(context.Context) { close(posted) },
		)
		return true
	}, 1, 1, log)
	q.Start(context.Background())
	defer q.Stop()

	q.Submit(key(1), prFor(1), "t")
	await(t, posted, "post of PR 1")

	jobRan := make(chan struct{})
	q.SubmitJob(key(2), "t", "merge-rollup", func(context.Context, Scheduler) bool { close(jobRan); return false })
	await(t, jobRan, "merge-rollup job")

	q.Submit(key(3), prFor(3), "t")
	behind := make(chan struct{})
	q.SubmitJob(key(3), "t", "decline", func(context.Context, Scheduler) bool { close(behind); return false })
	await(t, behind, "job behind the skipped review")

	q.SubmitJob(key(4), "t", "purge", func(context.Context, Scheduler) bool { panic(errors.New("boom")) })
	waitFor(t, func() bool { return strings.Contains(buf.String(), `"job failed (panic above)"`) })
	q.Stop()

	got := buf.String()
	type queueLine struct {
		Message string `json:"message"`
		Area    string `json:"log.logger"`
		Error   string `json:"error.message"`
		Labels  struct {
			PRTag string   `json:"pr_tag"`
			Job   string   `json:"job"`
			Team  string   `json:"team"`
			Depth *int     `json:"depth"`
			Took  *float64 `json:"took_ms"`
		} `json:"labels"`
	}
	var lines []queueLine
	for _, raw := range strings.Split(strings.TrimSpace(got), "\n") {
		var l queueLine
		if err := json.Unmarshal([]byte(raw), &l); err != nil {
			t.Fatalf("not a JSON line: %v: %s", err, raw)
		}
		if l.Area != "queue" {
			t.Errorf("queue line without its area: %s", raw)
		}
		if l.Labels.PRTag != "" && l.Labels.Team != "t" {
			t.Errorf("queue line without team: %s", raw)
		}
		lines = append(lines, l)
	}
	for _, want := range []struct {
		pr, job, message string
		depth, took      bool
	}{
		{"P/r#1", "review", "enqueued", true, false},
		{"P/r#1", "review", "job starting", true, false},
		{"P/r#1", "review", "job prepared, inference running", false, true},
		{"P/r#1", "post", "inference done, post enqueued", true, true},
		{"P/r#1", "post", "job starting", true, false},
		{"P/r#1", "post", "job done", false, true},
		{"P/r#2", "merge-rollup", "enqueued", true, false},
		{"P/r#2", "merge-rollup", "job starting", true, false},
		{"P/r#2", "merge-rollup", "job done", false, true},
		{"P/r#3", "review", "review ended, no inference", false, true},
		{"P/r#4", "purge", "job panicked", false, false},
		{"P/r#4", "purge", "job failed (panic above)", false, true},
	} {
		if !slices.ContainsFunc(lines, func(l queueLine) bool {
			return l.Labels.PRTag == want.pr && l.Labels.Job == want.job && l.Message == want.message &&
				(!want.depth || l.Labels.Depth != nil) && (!want.took || l.Labels.Took != nil) &&
				(want.message != "job panicked" || l.Error == "boom")
		}) {
			t.Errorf("log lacks %+v:\n%s", want, got)
		}
	}
	if strings.Contains(got, "completed") {
		t.Errorf("queue log says completed; that line belongs to the review:\n%s", got)
	}
}
