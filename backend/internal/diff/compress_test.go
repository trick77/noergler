package diff

import (
	"reflect"
	"strings"
	"testing"
)

// charCount stands in for a tokenizer so the budget arithmetic is exact.
func charCount(s string) int { return len(s) }

func pathEntry(f FileReviewData) string { return f.Path }

func TestRemoveDeletionOnlyHunks(t *testing.T) {
	cases := []struct{ name, input, want string }{
		{
			"deletion-only hunk dropped, other kept",
			"hdr\n@@ -1,1 +1,0 @@\n-gone\n@@ -5,1 +5,1 @@\n-old\n+new\n",
			"hdr\n@@ -5,1 +5,1 @@\n-old\n+new\n",
		},
		{
			// A hunk starts at @@, so the +++ header is never in one: an
			// added `++i;` reads `+++i;` and is an addition like any other.
			"an added ++i; is an addition",
			"hdr\n@@ -1,1 +1,1 @@\n+++i;\n-gone\n",
			"hdr\n@@ -1,1 +1,1 @@\n+++i;\n-gone\n",
		},
		{
			// The real header stays the header: its +++ line never makes a
			// deletion-only file look like it adds something.
			"a real +++ header is no addition",
			"diff --git a/f b/f\n--- a/f\n+++ b/f\n@@ -1,1 +1,0 @@\n-gone\n",
			"",
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			if got := RemoveDeletionOnlyHunks(tc.input); got != tc.want {
				t.Errorf("got %q, want %q", got, tc.want)
			}
		})
	}
}

func TestIsRenameOnly(t *testing.T) {
	cases := []struct {
		name string
		diff string
		want bool
	}{
		{"rename only", "diff --git a/old.py b/new.py\nsimilarity index 100%\nrename from old.py\nrename to new.py\n", true},
		{"rename with changes", "diff --git a/old.py b/new.py\nsimilarity index 95%\nrename from old.py\nrename to new.py\n@@ -1 +1 @@\n+x\n", false},
		// Only the header says what became of the file: a hunk may quote a
		// rename's header lines (a test of this very function) and is still
		// a change to be reviewed.
		{"rename text inside a hunk", "diff --git a/t.go b/t.go\n@@ -1 +1,3 @@\n+similarity index 100%\n+rename from a.go\n+rename to b.go\n", false},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			if got := IsRenameOnly(tc.diff); got != tc.want {
				t.Errorf("IsRenameOnly() = %v, want %v", got, tc.want)
			}
		})
	}
}

func TestCompressClassifies(t *testing.T) {
	files := []FileReviewData{
		{Path: "kept.py", Diff: "@@ -1,1 +1,1 @@\n-a\n+b\n"},
		{Path: "gone.py", Diff: "diff --git a/gone.py b/gone.py\n+++ /dev/null\n"},
		{Path: "moved.py", Diff: "similarity index 100%\nrename from old.py\n"},
		// All hunks deletion-only: filed under deleted, mislabelling it.
		{Path: "emptied.py", Diff: "@@ -1,1 +1,0 @@\n-gone\n"},
		// A deleted empty file's diff has no ---/+++ lines, only its mode.
		{Path: "pkg/__init__.py", Diff: "diff --git a/pkg/__init__.py b/pkg/__init__.py\ndeleted file mode 100644\nindex e69de29..0000000\n"},
	}
	got := Compress(files, 100000, "tpl {files}", charCount, pathEntry)

	if !reflect.DeepEqual(got.DeletedFilePaths, []string{"gone.py", "pkg/__init__.py", "emptied.py"}) {
		t.Errorf("deleted = %q", got.DeletedFilePaths)
	}
	if !reflect.DeepEqual(got.RenamedFilePaths, []string{"moved.py"}) {
		t.Errorf("renamed = %q", got.RenamedFilePaths)
	}
	if len(got.IncludedFiles) != 1 || got.IncludedFiles[0].Path != "kept.py" {
		t.Errorf("included = %+v", got.IncludedFiles)
	}
}

// A diff with no hunks at all (a mode change) deleted nothing: it is never
// filed under deleted, it goes on as the uncompressed path sends it.
func TestCompressKeepsAModeChange(t *testing.T) {
	mode := "diff --git a/run.sh b/run.sh\nold mode 100644\nnew mode 100755\n"
	files := []FileReviewData{{Path: "run.sh", Diff: mode, Content: "#!/bin/sh\necho unchanged\n", ContentFetched: true}}
	got := Compress(files, 100000, "tpl {files}", charCount, pathEntry)
	if len(got.DeletedFilePaths) != 0 {
		t.Errorf("deleted = %q, want none", got.DeletedFilePaths)
	}
	// Header only: the unchanged body takes no budget.
	if len(got.IncludedFiles) != 1 || got.IncludedFiles[0].Diff != mode ||
		got.IncludedFiles[0].Content != "" || got.IncludedFiles[0].ContentFetched {
		t.Errorf("included = %+v, want the mode change without its body", got.IncludedFiles)
	}
}

// First-fit does not stop at the first miss: a later, smaller file still fits.
func TestCompressFirstFitContinuesPastAMiss(t *testing.T) {
	files := []FileReviewData{
		{Path: "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaa.py", Diff: "@@ -1,1 +1,1 @@\n-a\n+b\n"},
		{Path: "b.py", Diff: "@@ -1,1 +1,1 @@\n-a\n+b\n"},
	}
	// Budget fits the short path but not the long one.
	got := Compress(files, 20, "", charCount, pathEntry)

	var included []string
	for _, f := range got.IncludedFiles {
		included = append(included, f.Path)
	}
	if !reflect.DeepEqual(included, []string{"b.py"}) {
		t.Errorf("included = %q, want [b.py]", included)
	}
	if !reflect.DeepEqual(got.OtherModifiedPaths, []string{"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaa.py"}) {
		t.Errorf("other = %q", got.OtherModifiedPaths)
	}
}

// Fits without margin, not with the 1.5x expansion ratio: entry = 90,
// available = 98, 90 <= 98 but 135 > 98.
func TestIsSmallKeepsTheExpansionMargin(t *testing.T) {
	entry := func(f FileReviewData) string { return "## " + f.Path + "\n" + f.Diff + "\n" + f.Content }
	files := []FileReviewData{{Path: "a.py", Diff: strings.Repeat("x", 80)}}
	if IsSmall(files, 100, "t {files}", charCount, entry, 1.5) {
		t.Error("want false at ratio 1.5")
	}
	if !IsSmall(files, 100, "t {files}", charCount, entry, 1.0) {
		t.Error("want true at ratio 1.0")
	}
}
