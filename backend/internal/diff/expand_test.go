package diff

import (
	"strconv"
	"strings"
	"testing"
)

// numberedLines builds "line 1\nline 2\n..." with plain decimal numbering.
func numberedLines(n int) string {
	parts := make([]string, 0, n)
	for i := 1; i <= n; i++ {
		parts = append(parts, "line "+strconv.Itoa(i))
	}
	return strings.Join(parts, "\n")
}

func bodyOf(out string) []string {
	var body []string
	for _, l := range strings.Split(out, "\n") {
		if !strings.HasPrefix(l, "@@") {
			body = append(body, l)
		}
	}
	return body
}

func headersOf(out string) []string {
	var hs []string
	for _, l := range strings.Split(out, "\n") {
		if strings.HasPrefix(l, "@@") {
			hs = append(hs, l)
		}
	}
	return hs
}

// D0: adjacent hunks merge into one header AND keep every diff line. Trimming
// hunk 2's body by the whole overlap would drop -line 7 and show line 7 twice,
// once as context and once as an addition. D2: no phantom blank line.
func TestAdjacentHunksMergeWithoutLosingLines(t *testing.T) {
	diff := "@@ -5,1 +5,1 @@\n-line 5\n+new1\n@@ -7,1 +7,1 @@\n-line 7\n+new2\n"
	out := ExpandContext(diff, numberedLines(20), "f.py", 2, 2, 10, false)

	if hs := headersOf(out); len(hs) != 1 {
		t.Errorf("got %d headers, want 1: %q", len(hs), hs)
	}
	body := bodyOf(out)
	want := []string{" line 3", " line 4", "-line 5", "+new1", " line 6", "-line 7", "+new2", " line 8", " line 9"}
	if strings.Join(body, "\n") != strings.Join(want, "\n") {
		t.Errorf("body =\n%q\nwant\n%q", body, want)
	}
}

// Hunks far apart must not merge.
func TestDistantHunksDoNotMerge(t *testing.T) {
	diff := "@@ -3,1 +3,1 @@\n-line 3\n+new3\n@@ -15,1 +15,1 @@\n-line 15\n+new15\n"
	out := ExpandContext(diff, numberedLines(20), "f.py", 2, 2, 10, false)
	if hs := headersOf(out); len(hs) != 2 {
		t.Errorf("got %d headers, want 2: %q", len(hs), hs)
	}
}

func TestExpandContextClamping(t *testing.T) {
	t.Run("start of file clamps ctx_start to 1", func(t *testing.T) {
		out := ExpandContext("@@ -1,1 +1,1 @@\n-line 1\n+new1\n", numberedLines(20), "f.py", 3, 2, 10, false)
		if hs := headersOf(out); len(hs) != 1 || !strings.HasPrefix(hs[0], "@@ -1,") {
			t.Errorf("header = %q, want old start 1", hs)
		}
	})

	t.Run("EOF clamps ctx_end", func(t *testing.T) {
		out := ExpandContext("@@ -20,1 +20,1 @@\n-line 20\n+new20\n", numberedLines(20), "f.py", 2, 3, 10, false)
		if strings.Contains(out, "line 21") {
			t.Error("read past end of file")
		}
	})
}

func TestExpandContextWithoutContentPassesThrough(t *testing.T) {
	diff := "@@ -5,1 +5,1 @@\n-line 5\n+new1\n"
	if got := ExpandContext(diff, "", "f.py", 2, 2, 10, false); got != diff {
		t.Errorf("got %q, want the input unchanged", got)
	}
}

// The rebuilt header always emits both counts and discards function context;
// old and new stay aligned when the two sides diverge.
func TestRebuiltHeader(t *testing.T) {
	out := ExpandContext("@@ -12,1 +5,1 @@ def alpha():\n-line 5\n+new1\n", numberedLines(20), "f.py", 2, 2, 10, false)
	hs := headersOf(out)
	if len(hs) != 1 {
		t.Fatalf("got %d headers", len(hs))
	}
	if strings.Contains(hs[0], "def alpha") || strings.Count(hs[0], ",") != 2 {
		t.Errorf("header %q: want both counts, no function context", hs[0])
	}
	// new start is 5-2=3; old start is 3 + (12-5) = 10.
	if !strings.HasPrefix(hs[0], "@@ -10,") || !strings.Contains(hs[0], "+3,") {
		t.Errorf("header = %q, want -10,... +3,...", hs[0])
	}
}

func TestFileHeaderLinesPreserved(t *testing.T) {
	diff := "diff --git a/f.py b/f.py\n--- a/f.py\n+++ b/f.py\n@@ -5,1 +5,1 @@\n-line 5\n+new1\n"
	out := ExpandContext(diff, numberedLines(20), "f.py", 2, 2, 10, false)
	for _, want := range []string{"diff --git a/f.py b/f.py", "--- a/f.py", "+++ b/f.py"} {
		if !strings.Contains(out, want) {
			t.Errorf("missing header line %q", want)
		}
	}
}

func TestDynamicContext(t *testing.T) {
	pySrc := strings.Join([]string{
		"import os", "", "", "def alpha():", "    a = 1", "    b = 2",
		"    c = 3", "    d = 4", "    return a",
	}, "\n")

	t.Run("pulls back to the enclosing def", func(t *testing.T) {
		out := ExpandContext("@@ -8,1 +8,1 @@\n-    d = 4\n+    d = 44\n", pySrc, "mod.py", 2, 2, 10, true)
		if !strings.Contains(out, "def alpha():") {
			t.Errorf("dynamic search did not reach the def:\n%s", out)
		}
	})

	t.Run("skipped for no-dynamic languages", func(t *testing.T) {
		out := ExpandContext("@@ -8,1 +8,1 @@\n-    d = 4\n+    d = 44\n", pySrc, "notes.md", 2, 2, 10, true)
		if strings.Contains(out, "def alpha():") {
			t.Errorf("docs should skip the dynamic search:\n%s", out)
		}
	})

	t.Run("disabled by flag", func(t *testing.T) {
		out := ExpandContext("@@ -8,1 +8,1 @@\n-    d = 4\n+    d = 44\n", pySrc, "mod.py", 2, 2, 10, false)
		if strings.Contains(out, "def alpha():") {
			t.Errorf("dynamic disabled but scope still pulled in:\n%s", out)
		}
	})
}

// RE2's \w is ASCII-only, so the scope patterns spell it [\pL\pN_]. A
// non-ASCII identifier must still match.
func TestScopePatternUnicodeIdentifier(t *testing.T) {
	if !scopePatterns["typescript"].MatchString("const café = (x) => x") {
		t.Error("typescript scope pattern must match a non-ASCII identifier")
	}
}

// `\ No newline at end of file` is counted as a real new-file line, pushing the
// after-window one line further.
func TestNoNewlineMarkerCountedAsLine(t *testing.T) {
	withMarker := ExpandContext("@@ -5,1 +5,1 @@\n-line 5\n+new1\n\\ No newline at end of file\n",
		numberedLines(20), "f.py", 2, 2, 10, false)
	without := ExpandContext("@@ -5,1 +5,1 @@\n-line 5\n+new1\n",
		numberedLines(20), "f.py", 2, 2, 10, false)
	if withMarker == without {
		t.Error("the marker should shift the after-window")
	}
}

func TestExpandAllFiles(t *testing.T) {
	in := []FileReviewData{
		{Path: "a.py", Diff: "@@ -5,1 +5,1 @@\n-line 5\n+new1\n", Content: numberedLines(20)},
		{Path: "b.py", Diff: "@@ -1,1 +1,1 @@\n-x\n+y\n", Content: ""},
	}
	out := ExpandAllFiles(in, 2, 2, 10, false)
	if len(out) != 2 {
		t.Fatalf("got %d files, want 2", len(out))
	}
	if out[0].Diff == in[0].Diff {
		t.Error("a.py should have been expanded")
	}
	if out[1].Diff != in[1].Diff {
		t.Error("b.py has no content and should pass through unchanged")
	}
	if out[0].Content != in[0].Content {
		t.Error("content must be carried through")
	}
}
