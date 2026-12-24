package review

import (
	"fmt"
	"slices"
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

	got := recordLines(tooLargeReport([]byte(head), 1000, nil))

	app := len(fileDiff("src/app.ts", 300))
	fixture, diagram := len(fileDiff("fixtures/huge.json", 5000)), len(fileDiff("diagrams/flow.puml", 800))
	want := []string{
		// Last file in the head, so its size is a lower bound.
		fmt.Sprintf("file of the too large diff file=src/app.ts reviewable=true size_bytes=%d size_cut=true", app),
		// .json and .puml are both in the skip lists.
		fmt.Sprintf("file of the too large diff file=fixtures/huge.json reviewable=false size_bytes=%d", fixture),
		fmt.Sprintf("file of the too large diff file=diagrams/flow.puml reviewable=false size_bytes=%d", diagram),
		fmt.Sprintf("files counted in the head of the too large diff files=3 reviewable_files=1 filtered_files=2 limit_bytes=1000 reviewable_bytes=%d filtered_bytes=%d",
			app, fixture+diagram),
	}
	if !slices.Equal(got, want) {
		t.Errorf("got\n%s\nwant\n%s", strings.Join(got, "\n"), strings.Join(want, "\n"))
	}
}

// recordLines renders records as message and key=value pairs.
func recordLines(recs []logRecord) []string {
	var out []string
	for _, rec := range recs {
		line := rec.msg
		for i := 0; i+1 < len(rec.args); i += 2 {
			line += fmt.Sprintf(" %v=%v", rec.args[i], rec.args[i+1])
		}
		out = append(out, line)
	}
	return out
}

// With nothing sized there are no byte totals, and a PR without a single
// reviewable file says so in a line of its own; nothing known is no line.
func TestTooLargeReportWithoutSizesOrReviewableFiles(t *testing.T) {
	got := recordLines(tooLargeReport(nil, 1000, []string{"fixtures/a.json"}))
	want := []string{
		"file of the too large diff file=fixtures/a.json reviewable=false",
		"files counted in the PR of the too large diff files=1 reviewable_files=0 filtered_files=1 limit_bytes=1000",
		"no reviewable files: every file would have been filtered",
	}
	if !slices.Equal(got, want) {
		t.Errorf("got\n%s\nwant\n%s", strings.Join(got, "\n"), strings.Join(want, "\n"))
	}
	if got := tooLargeReport(nil, 1000, nil); got != nil {
		t.Errorf("nothing known: got %v, want none", got)
	}
}

// The full list reaches past the cap. Files the head never saw are named with
// an unknown size rather than omitted, which is the whole reason for /changes.
func TestTooLargeReportCoversFilesPastTheCap(t *testing.T) {
	head := fileDiff("src/seen.go", 100)
	paths := []string{"src/seen.go", "src/past-the-cap.go", "fixtures/past.json"}

	lines := recordLines(tooLargeReport([]byte(head), 1000, paths))
	got := strings.Join(lines, "\n")

	if !slices.Contains(lines, "file of the too large diff file=src/past-the-cap.go reviewable=true") {
		t.Errorf("got\n%s\nwant the unseen source file named without a size", got)
	}
	if !slices.Contains(lines, "file of the too large diff file=fixtures/past.json reviewable=false") {
		t.Errorf("got\n%s\nwant the unseen fixture filtered", got)
	}
	// seen.go appears in both sources and must not be listed twice.
	if n := strings.Count(got, "src/seen.go"); n != 1 {
		t.Errorf("got\n%s\nlisted src/seen.go %d times, want 1", got, n)
	}
	if !strings.Contains(got, "files counted in the PR of the too large diff files=3 ") {
		t.Errorf("got\n%s\nwant the count to describe the PR, not the head", got)
	}
}
