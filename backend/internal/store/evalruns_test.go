package store

import (
	"bytes"
	"context"
	"testing"
)

// The bytes come back as they went in (no JSON normalisation), and a taken
// name keeps its first run.
func TestEvalRuns_KeepsBytesAndNeverOverwrites(t *testing.T) {
	t.Parallel()
	s, ctx := testStore(t), context.Background()
	first := []byte("{\n \"b\": 1,\n \"a\": 2, \"a\": 3\n}\n")
	for _, tc := range []struct {
		name   string
		report []byte
		want   bool
	}{{"b.json", first, true}, {"b.json", []byte("{}"), false}, {"a.json", []byte("{}"), true}} {
		if ok, err := s.InsertEvalRun(ctx, tc.name, tc.report); err != nil || ok != tc.want {
			t.Fatalf("insert %s: %v, %v; want %v", tc.name, ok, err, tc.want)
		}
	}
	runs, err := s.EvalRuns(ctx)
	if err != nil || len(runs) != 2 || runs[0].Name != "a.json" {
		t.Fatalf("runs %+v, %v", runs, err)
	}
	if !bytes.Equal(runs[1].Report, first) {
		t.Errorf("report came back as %q", runs[1].Report)
	}
	// a.json was kept after b.json: the page orders by this, not by name.
	if !runs[0].CreatedAt.After(runs[1].CreatedAt) {
		t.Errorf("a.json kept at %v, b.json at %v", runs[0].CreatedAt, runs[1].CreatedAt)
	}
}
