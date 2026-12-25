package diff

import (
	"strings"
	"testing"
)

// The excerpt is model-facing text: pinned byte for byte.
func TestHunkExcerptIsPinned(t *testing.T) {
	head := "diff --git a/package.json b/package.json\nindex 1..2 100644\n--- a/package.json\n+++ b/package.json\n"
	cases := []struct {
		name         string
		in           string
		line, radius int
		want         string
	}{
		{
			"line inside a hunk keeps the file header",
			head + "@@ -40,3 +40,3 @@\n a\n-b\n+B\n c",
			41, 10,
			"diff --git a/package.json b/package.json\n--- a/package.json\n+++ b/package.json\n@@ -40,3 +40,3 @@\n a\n-b\n+B\n c",
		},
		{
			"window cut from a larger hunk gets its own header",
			"@@ -1,6 +1,6 @@\n a\n b\n-c\n+C\n d\n e\n f",
			3, 1,
			"@@ -3,2 +3,2 @@\n-c\n+C\n d",
		},
		{
			"second hunk",
			"@@ -1 +1 @@\n-x\n+y\n@@ -50,2 +50,3 @@\n p\n+q\n r",
			51, 10,
			"@@ -50,2 +50,3 @@\n p\n+q\n r",
		},
		{"line outside every hunk", "@@ -1,2 +1,2 @@\n a\n+b", 9, 10, ""},
		{"no hunks (binary)", "diff --git a/x.png b/x.png\nBinary files differ\n", 1, 10, ""},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			if got := HunkExcerpt(c.in, c.line, c.radius, 200); got != c.want {
				t.Errorf("got\n%q\nwant\n%q", got, c.want)
			}
		})
	}
}

// A minified file is one huge line: cut and marked, never whole.
func TestHunkExcerptCutsALongLine(t *testing.T) {
	long := "+" + strings.Repeat("x", 10_000)
	got := HunkExcerpt("@@ -0,0 +1 @@\n"+long, 1, 10, 50)
	want := "@@ -0,0 +1,1 @@\n+" + strings.Repeat("x", 49) + " [... cut]"
	if got != want {
		t.Errorf("got %q, want %q", got, want)
	}
}
