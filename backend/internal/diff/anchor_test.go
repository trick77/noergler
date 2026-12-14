package diff

import (
	"strings"
	"testing"
)

// The gutter is model-facing text: pinned byte for byte.
func TestNumberDiffIsPinned(t *testing.T) {
	cases := []struct{ name, in, want string }{
		{
			"added, context and removed lines",
			"@@ -8,3 +9,4 @@\n ctx\n-old\n+new\n+more\n tail",
			"@@ -8,3 +9,4 @@\n 9  ctx\n   -old\n10 +new\n11 +more\n12  tail",
		},
		{
			// A header before the first hunk passes through; so does the
			// trailing newline, which must not grow a gutter.
			"file header and trailing newline",
			"--- a/x.go\n+++ b/x.go\n@@ -1 +1 @@\n+x\n",
			"--- a/x.go\n+++ b/x.go\n@@ -1 +1 @@\n1 +x\n",
		},
		{
			// Not a new-file line: blank gutter, no advance.
			"no-newline marker",
			"@@ -1 +1,2 @@\n+a\n\\ No newline at end of file\n+b",
			"@@ -1 +1,2 @@\n1 +a\n  \\ No newline at end of file\n2 +b",
		},
		{
			// Width comes from the widest line any hunk reaches, so a
			// later hunk's numbers line up with an earlier one's.
			"two hunks share one width",
			"@@ -1 +1 @@\n+a\n@@ -99,1 +99,2 @@\n x\n+y",
			"@@ -1 +1 @@\n  1 +a\n@@ -99,1 +99,2 @@\n 99  x\n100 +y",
		},
		{
			// A context line whose single leading space was stripped.
			"empty context line",
			"@@ -1,3 +1,3 @@\n+a\n\n+b",
			"@@ -1,3 +1,3 @@\n1 +a\n2 \n3 +b",
		},
		{
			// The body holds more new-side lines than the header claims (a
			// space-stripped blank line the header did not count), and the
			// real count crosses into two digits. A width sized from the
			// header panicked here with a negative Repeat count.
			"body longer than its header",
			"@@ -1,8 +1,8 @@\n+a\n\n+b\n+c\n+d\n+e\n+f\n+g\n+h\n+i",
			"@@ -1,8 +1,8 @@\n 1 +a\n 2 \n 3 +b\n 4 +c\n 5 +d\n 6 +e\n 7 +f\n 8 +g\n 9 +h\n10 +i",
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			if got := NumberDiff(tc.in); got != tc.want {
				t.Errorf("NumberDiff() =\n%q\nwant\n%q", got, tc.want)
			}
		})
	}
}

func TestBuildAnchorIndex(t *testing.T) {
	idx := BuildAnchorIndex([]FileReviewData{{
		Path: "a.go",
		Diff: "@@ -8,3 +9,3 @@\n ctx\n-old line\n+new   line\n tail\n",
	}})
	fa, ok := idx["a.go"]
	if !ok {
		t.Fatal("a.go not indexed")
	}
	want := map[int]ShownLine{
		9:  {Hash: HashLine("ctx"), Exact: HashExact("ctx")},
		10: {Hash: HashLine("new line"), Exact: HashExact("new   line"), Added: true},
		11: {Hash: HashLine("tail"), Exact: HashExact("tail")},
	}
	if len(fa.Shown) != len(want) {
		t.Fatalf("shown = %v, want %v", fa.Shown, want)
	}
	for n, w := range want {
		if fa.Shown[n] != w {
			t.Errorf("line %d = %+v, want %+v", n, fa.Shown[n], w)
		}
	}
	if !fa.Removed[HashLine("old line")] || len(fa.Removed) != 1 {
		t.Errorf("removed = %v, want only %q", fa.Removed, "old line")
	}
}

// Whitespace runs and the ends do not matter, NBSP included; everything else
// does.
func TestHashLine(t *testing.T) {
	if HashLine("  a\t b ") != HashLine("a b") {
		t.Error("whitespace runs must collapse")
	}
	if HashLine("a b") != HashLine("a b") {
		t.Error("NBSP is whitespace")
	}
	if HashLine("a b") == HashLine("ab") {
		t.Error("a word break is not whitespace to drop")
	}
	// Exact keeps the indent and drops only trailing space and a CR.
	if HashExact("  x") == HashExact("x") {
		t.Error("HashExact must keep the indent")
	}
	if HashExact("x \t\r") != HashExact("x") {
		t.Error("HashExact must drop trailing whitespace")
	}
}

// A whole file is indexed as an all-context diff of it would be: the same
// numbers, hashes and Added flags, so the validator treats both alike.
func TestIndexFilesMatchesContextDiff(t *testing.T) {
	lines := []string{"package a", "", "func f()  {", "\treturn", "}"}
	content := strings.Join(lines, "\n") + "\n"
	var d strings.Builder
	d.WriteString("@@ -1,5 +1,5 @@\n")
	for _, l := range lines {
		d.WriteString(" " + l + "\n")
	}
	want := BuildAnchorIndex([]FileReviewData{{Path: "a.go", Diff: d.String()}})["a.go"].Shown
	fa := IndexFiles([]WholeFile{{Path: "a.go", Content: content}})["a.go"]
	if len(fa.Shown) != len(lines) || len(want) != len(lines) {
		t.Fatalf("shown = %d lines, diff path %d, want %d", len(fa.Shown), len(want), len(lines))
	}
	for n, l := range lines {
		got := fa.Shown[n+1]
		if got != want[n+1] {
			t.Errorf("line %d = %+v, diff path %+v", n+1, got, want[n+1])
		}
		if got.Hash != HashLine(l) || got.Added {
			t.Errorf("line %d = %+v, want hash of %q, not added", n+1, got, l)
		}
		if !fa.InContent(HashLine(l)) {
			t.Errorf("line %d %q not in content", n+1, l)
		}
	}
	if len(fa.Removed) != 0 || fa.Removed == nil {
		t.Errorf("removed = %v, want empty and non-nil", fa.Removed)
	}
}

func TestIndexFilesWindowsMerge(t *testing.T) {
	idx := IndexFiles([]WholeFile{
		{Path: "a.go", Content: "first\nsecond", StartLine: 0},
		{Path: "a.go", Content: "four hundred\nfour hundred one\n", StartLine: 400},
		{Path: "b.go", Content: "other\n", StartLine: 1},
	})
	if len(idx) != 2 {
		t.Fatalf("paths = %d, want 2", len(idx))
	}
	fa := idx["a.go"]
	want := map[int]string{1: "first", 2: "second", 400: "four hundred", 401: "four hundred one"}
	if len(fa.Shown) != len(want) {
		t.Fatalf("shown = %v, want lines %v", fa.Shown, want)
	}
	for n, l := range want {
		if fa.Shown[n].Hash != HashLine(l) {
			t.Errorf("line %d not %q", n, l)
		}
		if !fa.InContent(HashLine(l)) {
			t.Errorf("%q not in content", l)
		}
	}
	if fa.InContent(HashLine("other")) {
		t.Error("b.go's line leaked into a.go")
	}
	if idx["b.go"].Shown[1].Hash != HashLine("other") {
		t.Error("b.go line 1 missing")
	}
}

// CRLF reads as LF for both hashes, as on the diff path.
func TestIndexFilesCRLF(t *testing.T) {
	crlf := IndexFiles([]WholeFile{{Path: "a", Content: "x := 1\r\n\r\ny()\r\n"}})["a"]
	lf := IndexFiles([]WholeFile{{Path: "a", Content: "x := 1\n\ny()\n"}})["a"]
	if len(crlf.Shown) != 3 {
		t.Fatalf("shown = %v, want 3 lines", crlf.Shown)
	}
	for n := 1; n <= 3; n++ {
		if crlf.Shown[n] != lf.Shown[n] {
			t.Errorf("line %d: CRLF %+v, LF %+v", n, crlf.Shown[n], lf.Shown[n])
		}
	}
}

func TestIndexFilesEmpty(t *testing.T) {
	fa, ok := IndexFiles([]WholeFile{{Path: "empty"}})["empty"]
	if !ok {
		t.Fatal("an empty file is still indexed")
	}
	if len(fa.Shown) != 0 || len(fa.Content) != 0 {
		t.Errorf("empty file = %+v, want no lines", fa)
	}
	if got := IndexFiles([]WholeFile{{Path: "nl", Content: "\n"}})["nl"].Shown; len(got) != 1 || got[1].Hash != HashLine("") {
		t.Errorf("a lone newline = %v, want one blank line 1", got)
	}
}
