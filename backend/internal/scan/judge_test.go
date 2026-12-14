package scan

import (
	"fmt"
	"slices"
	"strings"
	"testing"

	"github.com/trick77/noergler/internal/inference"
)

func TestJudgePaths(t *testing.T) {
	c := func(id int, file string) inference.ScanCandidate {
		return inference.ScanCandidate{ID: id, Finding: inference.ScanFinding{File: file}}
	}
	paths, in, left := judgePaths([]inference.ScanCandidate{c(1, "a"), c(2, "b"), c(3, "a"), c(4, "c"), c(5, "b")}, 2)
	if !slices.Equal(paths, []string{"a", "b"}) || left != 1 {
		t.Errorf("paths %v left %d", paths, left)
	}
	var ids []int
	for _, x := range in {
		ids = append(ids, x.ID)
	}
	if !slices.Equal(ids, []int{1, 2, 3, 5}) {
		t.Errorf("in = %v", ids)
	}
}

func TestJudgeWindows(t *testing.T) {
	content := lines("x", 100) // "x-001\n".."x-100\n"
	type win struct{ start, end int }
	tests := []struct {
		name  string
		spans [][2]int
		n     int
		want  []win
	}{
		{"one span", [][2]int{{50, 52}}, 10, []win{{40, 62}}},
		{"clamped at both ends", [][2]int{{3, 98}}, 10, []win{{1, 100}}},
		{"overlapping merge", [][2]int{{30, 30}, {45, 45}}, 10, []win{{20, 55}}},
		{"touching merge", [][2]int{{10, 10}, {31, 31}}, 10, []win{{1, 41}}},
		{"apart, file order", [][2]int{{80, 80}, {20, 20}}, 5, []win{{15, 25}, {75, 85}}},
		{"end before line counts as the line", [][2]int{{50, 0}}, 2, []win{{48, 52}}},
		{"past the end shows nothing", [][2]int{{200, 200}}, 5, nil},
		{"nested", [][2]int{{10, 90}, {50, 50}}, 5, []win{{5, 95}}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got := judgeWindows("x.go", content, tt.spans, tt.n)
			var ws []win
			for _, f := range got {
				ls := splitLines(f.Content)
				if f.Path != "x.go" {
					t.Errorf("path = %q", f.Path)
				}
				if first := fmt.Sprintf("x-%03d\n", f.StartLine); ls[0] != first {
					t.Errorf("window at %d starts with %q", f.StartLine, ls[0])
				}
				ws = append(ws, win{f.StartLine, f.StartLine + len(ls) - 1})
			}
			if !slices.Equal(ws, tt.want) {
				t.Errorf("windows = %v, want %v", ws, tt.want)
			}
		})
	}
	// A bogus end_line shows ScanMaxSpan lines past the line, not the file.
	big := lines("x", 999) // "x-001\n".."x-999\n"
	got := judgeWindows("x.go", big, [][2]int{{10, 999_999}}, 5)
	if len(got) != 1 {
		t.Fatalf("capped span = %d windows", len(got))
	}
	// Lines 5 .. 10+ScanMaxSpan+5.
	if n := len(splitLines(got[0].Content)); got[0].StartLine != 5 || n != inference.ScanMaxSpan+11 {
		t.Errorf("capped span window at %d, %d lines", got[0].StartLine, n)
	}
	if got := judgeWindows("e.go", "", [][2]int{{1, 1}}, 5); got != nil {
		t.Errorf("empty file = %v", got)
	}
	if got := judgeWindows("n.go", "a\nb", [][2]int{{2, 2}}, 0); len(got) != 1 || got[0].Content != "b" || !strings.HasPrefix(got[0].Content, "b") {
		t.Errorf("no final newline = %+v", got)
	}
}
