package review

import (
	"fmt"
	"strings"
	"testing"
)

// fileDiff builds a per-file diff big enough to be measured.
func fileDiff(path string, bodyBytes int) string {
	return fmt.Sprintf("diff --git a/%s b/%s\n--- a/%s\n+++ b/%s\n@@ -0,0 +1 @@\n+%s\n",
		path, path, path, path, strings.Repeat("x", bodyBytes))
}

// The point of the line: name every file and say whether it would have been
// reviewed. A fixture-heavy PR must not bury the one source file.
func TestTooLargeReportNamesEveryFileWithStatus(t *testing.T) {
	head := fileDiff("fixtures/huge.json", 5000) + fileDiff("diagrams/flow.puml", 800) +
		fileDiff("src/app.ts", 300)

	got := tooLargeReport([]byte(head), 1000, nil)

	for _, want := range []string{"fixtures/huge.json", "diagrams/flow.puml", "src/app.ts"} {
		if !strings.Contains(got, want) {
			t.Errorf("got %q, want %s named", got, want)
		}
	}
	// Last file in the head, so its size is a lower bound.
	if !strings.Contains(got, "src/app.ts  >=") || !strings.Contains(got, "REVIEWED") {
		t.Errorf("got %q, want src/app.ts marked REVIEWED", got)
	}
	// .json and .puml are both in the skip lists.
	if !strings.Contains(got, "FILTERED") || strings.Count(got, "FILTERED") != 2 {
		t.Errorf("got %q, want exactly the two skip-listed files FILTERED", got)
	}
	if !strings.Contains(got, "1 reviewable") || !strings.Contains(got, "2 filtered") {
		t.Errorf("got %q, want the totals split by status", got)
	}
}

// The full list reaches past the cap. Files the head never saw are named with
// an unknown size rather than omitted, which is the whole reason for /changes.
func TestTooLargeReportCoversFilesPastTheCap(t *testing.T) {
	head := fileDiff("src/seen.go", 100)
	paths := []string{"src/seen.go", "src/past-the-cap.go", "fixtures/past.json"}

	got := tooLargeReport([]byte(head), 1000, paths)

	if !strings.Contains(got, "src/past-the-cap.go  ?  REVIEWED") {
		t.Errorf("got %q, want the unseen source file named with an unknown size", got)
	}
	if !strings.Contains(got, "fixtures/past.json  ?  FILTERED") {
		t.Errorf("got %q, want the unseen fixture filtered", got)
	}
	// seen.go appears in both sources and must not be listed twice.
	if n := strings.Count(got, "src/seen.go"); n != 1 {
		t.Errorf("got %q, listed src/seen.go %d times, want 1", got, n)
	}
	if !strings.Contains(got, "3 file(s) in the PR") {
		t.Errorf("got %q, want the count to describe the PR, not the head", got)
	}
}
