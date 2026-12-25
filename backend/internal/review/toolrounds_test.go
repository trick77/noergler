package review

import (
	"bytes"
	"context"
	"log/slog"
	"slices"
	"strings"
	"testing"

	"github.com/trick77/noergler/internal/inference"
	"github.com/trick77/noergler/internal/store"
)

// sideKey marks the ctx of a tool-round test, to prove it reaches every stage.
type sideKey struct{}

// queueScheduler runs staged work one stage at a time, as the queue does: a
// stage started from inside a post runs after that post returned.
type queueScheduler struct {
	side    string // "pool" or "worker" while a stage runs
	waiting []func()
	// handedOff is what each worker side returned, in order.
	handedOff []bool
}

func (s *queueScheduler) Stage(ctx context.Context, key store.PRKey, team string, infer, post func(context.Context)) {
	s.StageThen(ctx, key, team, infer, func(ctx context.Context, _ Scheduler) bool {
		post(ctx)
		return false
	})
}

func (s *queueScheduler) StageThen(ctx context.Context, _ store.PRKey, _ string, infer func(context.Context),
	post func(context.Context, Scheduler) bool) {
	s.waiting = append(s.waiting, func() {
		s.side = "pool"
		infer(ctx)
		s.side = "worker"
		s.handedOff = append(s.handedOff, post(ctx, s))
		s.side = ""
	})
}

func (s *queueScheduler) Spawn(ctx context.Context, _ store.PRKey, _, _ string, fn func(context.Context)) {
	fn(ctx)
}

func (s *queueScheduler) drain() {
	for len(s.waiting) > 0 {
		next := s.waiting[0]
		s.waiting = s.waiting[1:]
		next()
	}
}

// loopRun is one staged loop and what happened in it.
type loopRun struct {
	h      *harness
	sched  *queueScheduler
	events []string // "<side>:<what>"
	laps   []string
	logs   bytes.Buffer
	result inference.ReviewResult
	tr     toolRounds
}

// steppedLoop records each Step beside the other events.
type steppedLoop struct {
	inference.Loop
	step func()
}

func (l steppedLoop) Step(ctx context.Context) bool {
	l.step()
	return l.Loop.Step(ctx)
}

// newLoopRun scripts a review loop of the given rounds; post reports
// postHandedOff.
func newLoopRun(t *testing.T, rounds [][]fakeToolCall, postHandedOff bool) *loopRun {
	t.Helper()
	run := &loopRun{h: newHarness(t, nil), sched: &queueScheduler{}}
	run.h.r.log = slog.New(slog.NewTextHandler(&run.logs, nil))
	run.h.llm.toolRounds = rounds
	note := func(ctx context.Context, what string) {
		if ctx.Value(sideKey{}) == nil {
			t.Errorf("%s did not run under the review's ctx", what)
		}
		run.events = append(run.events, run.sched.side+":"+what)
	}
	loop, off := run.h.llm.StartReview(inference.ReviewRequest{Tools: []inference.MentionTool{{Name: "read_file", Worker: true,
		Run: func(ctx context.Context, args string) string {
			note(ctx, "tools")
			return "content of " + args
		}}}})
	if loop == nil {
		t.Fatalf("no loop: %q", off)
	}
	key := store.PRKey{Project: "PROJ", Repo: "repo", PRID: 1}
	run.tr = toolRounds{
		key: key, team: "payments", prTag: key.Tag(),
		loop: steppedLoop{loop, func() { run.events = append(run.events, run.sched.side+":step") }},
		lap:  func(name string) { run.laps = append(run.laps, name) },
		finish: func(ctx context.Context) {
			note(ctx, "finish")
			run.result = loop.ReviewResult()
		},
		post: func(ctx context.Context, _ Scheduler) bool {
			note(ctx, "post")
			return postHandedOff
		},
		abandoned: func(ctx context.Context, _ Scheduler) bool {
			note(ctx, "abandoned")
			return false
		},
	}
	return run
}

func (run *loopRun) start() {
	ctx := context.WithValue(context.Background(), sideKey{}, true)
	run.h.r.stageToolRounds(ctx, run.sched, run.tr)
	run.sched.drain()
}

func (run *loopRun) wantEvents(t *testing.T, want ...string) {
	t.Helper()
	if !slices.Equal(run.events, want) {
		t.Errorf("events = %v\nwant     %v", run.events, want)
	}
}

func readRounds(paths ...string) [][]fakeToolCall {
	out := [][]fakeToolCall{}
	for _, p := range paths {
		out = append(out, []fakeToolCall{{Name: "read_file", Args: p}})
	}
	return out
}

// Every gateway step on the pool, every tool on the worker, and the PR's hold
// kept until post decides.
func TestToolRoundsAlternatePoolAndWorker(t *testing.T) {
	for _, postHandedOff := range []bool{false, true} {
		run := newLoopRun(t, readRounds("a.go", "b.go"), postHandedOff)
		run.start()

		run.wantEvents(t, "pool:step", "worker:tools", "pool:step", "worker:tools", "pool:step", "pool:finish", "worker:post")
		if want := []bool{true, true, postHandedOff}; !slices.Equal(run.sched.handedOff, want) {
			t.Errorf("handed off = %v, want %v", run.sched.handedOff, want)
		}
		if want := []string{stageQueued, stageGateway, stageTools, stageQueued, stageGateway, stageTools,
			stageQueued, stageGateway}; !slices.Equal(run.laps, want) {
			t.Errorf("laps = %v, want %v", run.laps, want)
		}
		if want := []string{"content of a.go", "content of b.go"}; !slices.Equal(run.h.llm.ToolResults, want) {
			t.Errorf("tool results = %v, want %v", run.h.llm.ToolResults, want)
		}
		if len(run.result.Rounds) != 3 || !run.result.Cost.Answered {
			t.Errorf("result = %+v, want three billed rounds", run.result)
		}
	}
}

// The scheduler most review tests use runs a stage inside the one before.
func TestToolRoundsInline(t *testing.T) {
	run := newLoopRun(t, readRounds("a.go", "b.go"), false)
	sched := &inlineScheduler{}
	run.h.r.stageToolRounds(context.WithValue(context.Background(), sideKey{}, true), sched, run.tr)
	run.wantEvents(t, ":step", ":tools", ":step", ":tools", ":step", ":finish", ":post")
	if sched.staged != 3 {
		t.Errorf("staged = %d, want one per gateway step", sched.staged)
	}
}

func TestToolRoundsDoneOnTheFirstStep(t *testing.T) {
	run := newLoopRun(t, readRounds(), false)
	run.tr.lap = nil // optional
	run.start()
	run.wantEvents(t, "pool:step", "pool:finish", "worker:post")
	if !slices.Equal(run.sched.handedOff, []bool{false}) {
		t.Errorf("handed off = %v, want post's false", run.sched.handedOff)
	}
}

// The cap is $5 and the PR has cost $4 before the loop, whose rounds cost
// $0.60 each: over after the second one, which only the running total shows.
func TestToolRoundsStopAtTheCostCap(t *testing.T) {
	run := newLoopRun(t, readRounds("a.go", "b.go", "c.go"), false)
	run.h.st.prCost = ptri(4_000_000_000)
	run.h.llm.roundCost = inference.CallCost{NanoUSD: ptri(600_000_000)}
	run.start()

	run.wantEvents(t, "pool:step", "worker:tools", "pool:step", "pool:step", "pool:finish", "worker:post")
	if !slices.Equal(run.h.llm.Refusals, []string{capRefusal}) {
		t.Errorf("refusals = %v, want the cap text once", run.h.llm.Refusals)
	}
	if want := []string{stageQueued, stageGateway, stageTools, stageQueued, stageGateway,
		stageQueued, stageGateway}; !slices.Equal(run.laps, want) {
		t.Errorf("laps = %v, want %v", run.laps, want)
	}
	if !strings.Contains(run.logs.String(), "PROJ/repo#1: cost cap reached, no further tool round") {
		t.Errorf("no cap line in the log:\n%s", run.logs.String())
	}
}

// Unpriced rounds never stop a loop.
func TestToolRoundsUnpricedFailOpen(t *testing.T) {
	run := newLoopRun(t, readRounds("a.go"), false)
	run.h.st.prCost = ptri(4_900_000_000)
	run.start()
	run.wantEvents(t, "pool:step", "worker:tools", "pool:step", "pool:finish", "worker:post")
}

func TestToolRoundsAbandonedWhenTheRepoIsGivenUp(t *testing.T) {
	run := newLoopRun(t, readRounds("a.go", "b.go"), false)
	run.h.r.owns = func(project, repo string) bool {
		if project != "PROJ" || repo != "repo" {
			t.Errorf("owns asked for %s/%s", project, repo)
		}
		return false
	}
	run.start()

	run.wantEvents(t, "pool:step", "worker:abandoned")
	if !slices.Equal(run.sched.handedOff, []bool{false}) {
		t.Errorf("handed off = %v, want abandoned's false", run.sched.handedOff)
	}
	if n := len(run.tr.loop.RoundCosts()); n != 1 {
		t.Errorf("round costs = %d, want the paid round", n)
	}
	if !strings.Contains(run.logs.String(), "PROJ/repo#1: repo no longer claimed by the team, tools not run") {
		t.Errorf("no line in the log:\n%s", run.logs.String())
	}
}
