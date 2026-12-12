package main

import (
	"context"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/trick77/noergler/internal/inference"
)

// conflictStub declines every conflict, or answers T1 when answer is set:
// valid on every case, so a control answered that way is wrong.
type conflictStub struct {
	stubClient
	answer bool
}

func (s conflictStub) ResolveConflict(context.Context, inference.ConflictRequest) inference.ConflictResult {
	if !s.answer {
		return inference.ConflictResult{Resolution: inference.ConflictResolution{Feasible: false, Reason: "author's call"}}
	}
	return inference.ConflictResult{Resolution: inference.ConflictResolution{Feasible: true,
		Lines: map[int][]string{1: {"T1"}}}}
}

func TestRunConflicts(t *testing.T) {
	t.Parallel()
	// A control with one conflict for the model, so T1 is a valid answer.
	const control = "inv-config-timeout-values"
	opt := baseOptions(t, conflictStub{})
	opt.conflicts, opt.samples, opt.parallel = true, 2, 2
	opt.jsonOut = filepath.Join(t.TempDir(), "run.json")
	missed, err := run(context.Background(), opt)
	if err != nil || missed {
		t.Fatalf("declining everything: missed %v, err %v", missed, err)
	}
	out := opt.stdout.(*strings.Builder).String()
	if !strings.Contains(out, "declined") || !strings.Contains(out, "wrote "+opt.jsonOut) {
		t.Errorf("report:\n%s", out)
	}
	if _, err := os.Stat(opt.jsonOut); err != nil {
		t.Fatal(err)
	}

	opt = baseOptions(t, conflictStub{answer: true})
	opt.conflicts, opt.only = true, control
	if missed, err := run(context.Background(), opt); !missed || err == nil {
		t.Errorf("an answered control: missed %v, err %v", missed, err)
	}
}
