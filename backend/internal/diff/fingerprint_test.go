package diff

import (
	"strings"
	"testing"
)

const fpBase = `diff --git a/app/foo.go b/app/foo.go
index 1111111..2222222 100644
--- a/app/foo.go
+++ b/app/foo.go
@@ -10,7 +10,8 @@ func foo() {
 	a := 1
 	b := 2
 	c := 3
+	d := 4
 	e := 5
 	f := 6
 	g := 7
@@ -40,6 +41,6 @@ func bar() {
 	x := 1
 	y := 2
 	z := 3
-	old()
+	updated()
 	p := 1
 	q := 2
 	r := 3
`

func TestFingerprint(t *testing.T) {
	t.Parallel()
	base := Fingerprint(fpBase)
	cases := []struct {
		name string
		diff string
		same bool
	}{
		{
			name: "shifted line numbers and new blob ids hash the same",
			diff: strings.NewReplacer(
				"index 1111111..2222222 100644", "index abcdef0..0fedcba 100644",
				"@@ -10,7 +10,8 @@", "@@ -110,7 +115,8 @@",
				"@@ -40,6 +41,6 @@", "@@ -140,6 +146,6 @@",
			).Replace(fpBase),
			same: true,
		},
		{
			name: "changed added line",
			diff: strings.Replace(fpBase, "+\td := 4", "+\td := 5", 1),
		},
		{
			name: "changed context line",
			diff: strings.Replace(fpBase, " \tb := 2", " \tb := 9", 1),
		},
		{
			name: "changed function context after @@",
			diff: strings.Replace(fpBase, "@@ func bar() {", "@@ func baz() {", 1),
		},
		{
			name: "different file path",
			diff: strings.ReplaceAll(fpBase, "app/foo.go", "app/other.go"),
		},
		{
			name: "reordered hunks",
			diff: reorderHunks(t, fpBase),
		},
		{
			name: "+index content line is hashed",
			diff: strings.Replace(fpBase, "+\td := 4", "+index abc", 1),
		},
		{
			name: "+@@ content line is hashed",
			diff: strings.Replace(fpBase, "+\td := 4", "+@@ -1 +1 @@", 1),
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			if tc.diff == fpBase {
				t.Fatal("test case does not modify the base diff")
			}
			got := Fingerprint(tc.diff)
			if (got == base) != tc.same {
				t.Fatalf("same=%v, want %v", got == base, tc.same)
			}
		})
	}
}

// Content lines that look like headers keep their own identity: two diffs that
// differ only in such a line, and in nothing a normalization could touch,
// still hash differently.
func TestFingerprint_contentLinesLookingLikeHeaders(t *testing.T) {
	t.Parallel()
	cases := []struct{ a, b string }{
		{"+index abc", "+index abd"},
		{"+@@ -1 +1 @@", "+@@ -2 +2 @@"},
	}
	for _, tc := range cases {
		t.Run(tc.a, func(t *testing.T) {
			t.Parallel()
			a := strings.Replace(fpBase, "+\td := 4", tc.a, 1)
			b := strings.Replace(fpBase, "+\td := 4", tc.b, 1)
			if Fingerprint(a) == Fingerprint(b) {
				t.Fatalf("%q and %q hash the same", tc.a, tc.b)
			}
		})
	}
}

func TestFingerprint_format(t *testing.T) {
	t.Parallel()
	got := Fingerprint(fpBase)
	if len(got) != 64 || strings.ToLower(got) != got {
		t.Fatalf("want 64 lowercase hex chars, got %q", got)
	}
	if Fingerprint(fpBase) != got {
		t.Fatal("not deterministic")
	}
}

// TestFingerprint_acceptedResidualRisk pins accepted behaviour, not a bug:
// the same change moved to another place in the same function, with the same
// 3 context lines on each side and the same function context, hashes the same.
// The hunk's line numbers are the only difference and they are dropped.
func TestFingerprint_acceptedResidualRisk(t *testing.T) {
	t.Parallel()
	const tmpl = `diff --git a/app/foo.go b/app/foo.go
index 1111111..2222222 100644
--- a/app/foo.go
+++ b/app/foo.go
@@ -%s +%s @@ func foo() {
 	log()
 	log()
 	log()
+	check()
 	log()
 	log()
 	log()
`
	early := strings.NewReplacer("%s +%s", "12,6 +12,7").Replace(tmpl)
	late := strings.NewReplacer("%s +%s", "30,6 +30,7").Replace(tmpl)
	if Fingerprint(early) != Fingerprint(late) {
		t.Fatal("moved change within the same function with identical context should hash the same (accepted residual risk)")
	}
}

// A file section with no hunk keeps its `index` line: for a binary file the
// blob ids are all that changes when its content does. A section with hunks
// in the same diff still drops its own.
func TestFingerprint_sectionWithoutHunkKeepsIndex(t *testing.T) {
	t.Parallel()
	const binary = `diff --git a/img/logo.png b/img/logo.png
index aaaaaaa..bbbbbbb 100644
Binary files a/img/logo.png and b/img/logo.png differ
`
	base := Fingerprint(fpBase + binary)
	cases := []struct {
		name string
		diff string
		same bool
	}{
		{name: "binary file identical", diff: fpBase + binary, same: true},
		{name: "binary file replaced",
			diff: fpBase + strings.Replace(binary, "aaaaaaa..bbbbbbb", "aaaaaaa..ccccccc", 1)},
		{name: "text file blob ids still ignored",
			diff: strings.Replace(fpBase, "index 1111111..2222222", "index 3333333..4444444", 1) + binary, same: true},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			if got := Fingerprint(tc.diff); (got == base) != tc.same {
				t.Fatalf("same=%v, want %v", got == base, tc.same)
			}
		})
	}
	// Binary first: its index line stays though a later section has hunks.
	first := binary + fpBase
	replaced := strings.Replace(binary, "aaaaaaa..bbbbbbb", "aaaaaaa..ccccccc", 1) + fpBase
	if Fingerprint(first) == Fingerprint(replaced) {
		t.Fatal("binary file replaced before a text file hashes the same")
	}
}

// reorderHunks swaps the two hunks of fpBase.
func reorderHunks(t *testing.T, d string) string {
	t.Helper()
	i := strings.Index(d, "@@ -10,7")
	j := strings.Index(d, "@@ -40,6")
	if i < 0 || j < 0 {
		t.Fatal("hunk headers not found")
	}
	return d[:i] + d[j:] + d[i:j]
}
