package evals

import (
	"context"
	"errors"
	"io"
	"strings"
	"testing"
	"time"

	"github.com/trick77/noergler/internal/inference"
)

// silent answers every review with no finding: clean on a control, a miss
// on a seeded case.
type silent struct{ then func() }

func (s silent) Review(ctx context.Context, _ inference.ReviewRequest) inference.ReviewResult {
	if err := ctx.Err(); err != nil {
		return inference.ReviewResult{Outcome: inference.OutcomeError, Err: err}
	}
	if s.then != nil {
		s.then()
	}
	return inference.ReviewResult{Outcome: inference.OutcomeOK, Rounds: make([]inference.CallCost, 1)}
}

// shelf keeps runs in memory.
type shelf struct {
	kept map[string][]byte
	// lost are names another run takes between Taken and Keep.
	lost map[string]bool
}

func (s *shelf) run(client Reviewer, only string) InstanceRun {
	return InstanceRun{
		Client: client, Model: "team-model", Effort: "high", Version: "1.2.3", Only: only,
		Vision: true, Count: func(string) int { return 1 }, Out: io.Discard,
		Taken: func(context.Context) ([]string, error) {
			var names []string
			for n := range s.kept {
				names = append(names, n)
			}
			return names, nil
		},
		Keep: func(ctx context.Context, name string, report []byte) (bool, error) {
			if err := ctx.Err(); err != nil {
				return false, err
			}
			if s.lost[name] || s.kept[name] != nil {
				return false, nil
			}
			s.kept[name] = report
			return true, nil
		},
	}
}

func TestInstanceRun_KeepsGreenAndRedRunsThatLoadAgain(t *testing.T) {
	t.Parallel()
	s := &shelf{kept: map[string][]byte{}}
	for _, tc := range []struct {
		only string
		red  bool
	}{{"clean-refactor", false}, {"nil-deref", true}} {
		if red, err := s.run(silent{}, tc.only).Do(context.Background()); red != tc.red || (err != nil) != tc.red {
			t.Fatalf("%s: red %v, %v", tc.only, red, err)
		}
	}
	if len(s.kept) != 2 {
		t.Fatalf("%d runs kept, want 2", len(s.kept))
	}
	for name, raw := range s.kept {
		run, err := ParseRun(name, raw)
		if err != nil {
			t.Fatalf("%s: %v", name, err)
		}
		if run.Model != "team-model" || run.Version != "1.2.3" || run.Corpus != CorpusVersion() || run.Prompt == "" ||
			!run.Partial || run.Route != "gateway" {
			t.Errorf("%s records %+v via %s", name, run.RunInfo, run.Route)
		}
	}
}

// A model without vision is never shown a screenshot in production, so the
// cases with one are left out instead of scored as misses.
func TestInstanceRun_LeavesOutScreenshotsWithoutVision(t *testing.T) {
	t.Parallel()
	s := &shelf{kept: map[string][]byte{}}
	run := s.run(silent{}, "")
	run.Vision = false
	_, _ = run.Do(context.Background())
	if len(s.kept) != 1 {
		t.Fatalf("%d runs kept", len(s.kept))
	}
	for name, raw := range s.kept {
		got, err := ParseRun(name, raw)
		if err != nil {
			t.Fatal(err)
		}
		for _, r := range got.Results {
			if len(r.VisualMatches) > 0 {
				t.Errorf("%s was scored", r.Case)
			}
		}
		corpus, err := LoadCorpus()
		if err != nil {
			t.Fatal(err)
		}
		if got.Blind == 0 || got.Blind+len(got.Results) != len(corpus) {
			t.Errorf("the report says %d left out, %d of %d cases ran", got.Blind, len(got.Results), len(corpus))
		}
	}
}

// goneWriter is the stdout of a session that dropped.
type goneWriter struct{}

func (goneWriter) Write([]byte) (int, error) { return 0, errors.New("broken pipe") }

func TestInstanceRun_KeepsTheRunWithoutAReader(t *testing.T) {
	t.Parallel()
	s := &shelf{kept: map[string][]byte{}}
	run := s.run(silent{}, "clean-refactor")
	run.Out = goneWriter{}
	if _, err := run.Do(context.Background()); err != nil || len(s.kept) != 1 {
		t.Errorf("%v, %d runs kept", err, len(s.kept))
	}
}

// A deadline after the last answer stopped nothing.
func TestInstanceRun_KeepsARunThatGotThrough(t *testing.T) {
	t.Parallel()
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	s := &shelf{kept: map[string][]byte{}}
	if _, err := s.run(silent{then: cancel}, "clean-refactor").Do(ctx); err != nil || len(s.kept) != 1 {
		t.Errorf("%v, %d runs kept", err, len(s.kept))
	}
}

// resolved is a client that sent another level than the configured one.
type resolved struct{ silent }

func (resolved) Effort() string { return "medium" }

func TestInstanceRun_RecordsTheLevelSent(t *testing.T) {
	t.Parallel()
	s := &shelf{kept: map[string][]byte{}}
	run := s.run(resolved{}, "clean-refactor")
	run.Effort = ""
	if _, err := run.Do(context.Background()); err != nil {
		t.Fatal(err)
	}
	for name := range s.kept {
		if !strings.HasSuffix(name, "-team-model-medium.json") {
			t.Errorf("kept as %s", name)
		}
	}
}

func TestInstanceRun_KeepsNothingWhenStopped(t *testing.T) {
	t.Parallel()
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	late, done := context.WithDeadline(context.Background(), time.Unix(0, 0))
	defer done()
	for name, tc := range map[string]struct {
		ctx    context.Context
		client Reviewer
		calls  int
		want   string
	}{
		"limit":     {context.Background(), silent{}, 1, "stopped at 1 gateway calls"},
		"signal":    {ctx, silent{then: cancel}, 0, "interrupted"},
		"timeout":   {late, silent{}, 0, "-timeout is over"},
		"no answer": {context.Background(), failing{errors.New("401")}, 0, "no case got an answer"},
	} {
		s := &shelf{kept: map[string][]byte{}}
		run := s.run(tc.client, "clean-refactor,clean-rename")
		run.MaxCalls = tc.calls
		red, err := run.Do(tc.ctx)
		if red || err == nil || !strings.Contains(err.Error(), tc.want) || len(s.kept) != 0 {
			t.Errorf("%s: red %v, %v, %d kept", name, red, err, len(s.kept))
		}
	}
}

// A run is paid for: losing its name to a run that finished first costs the
// name, never the run.
func TestInstanceRun_TakesTheNextNameWhenOneIsLost(t *testing.T) {
	t.Parallel()
	s := &shelf{kept: map[string][]byte{}}
	if _, err := s.run(silent{}, "clean-refactor").Do(context.Background()); err != nil {
		t.Fatal(err)
	}
	for n := range s.kept {
		s.lost = map[string]bool{strings.Replace(n, ".json", "-run2.json", 1): true}
	}
	if _, err := s.run(silent{}, "clean-refactor").Do(context.Background()); err != nil {
		t.Fatal(err)
	}
	third := false
	for n := range s.kept {
		third = third || strings.HasSuffix(n, "-run3.json")
	}
	if len(s.kept) != 2 || !third {
		t.Errorf("kept %d runs, run3 among them: %v", len(s.kept), third)
	}
}
