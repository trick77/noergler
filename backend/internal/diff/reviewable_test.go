package diff

import (
	"strings"
	"testing"
)

func TestIsReviewable(t *testing.T) {
	cases := []struct {
		name  string
		input string
		want  bool
	}{
		{"plain source file", "diff --git a/src/main.go b/src/main.go\n@@ -1,1 +1,1 @@\n", true},
		{"png skipped by extension", "diff --git a/logo.png b/logo.png\n", false},
		// The head heuristic scans the whole first line, so the a/ side counts.
		{"old name png, new name py", "diff --git a/logo.png b/logo.py\n", false},
		{"quoted name", "diff --git \"a/my logo.png\" \"b/my logo.png\"\n", false},
		{"binary marker", "diff --git a/f.bin2 b/f.bin2\nBinary files a/f.bin2 and b/f.bin2 differ\n", false},
		// Unparseable path is reviewable, not skipped.
		{"path does not parse", "@@ -1,1 +1,1 @@\n-a\n+b\n", true},
		{"go.sum skipped by name", "diff --git a/go.sum b/go.sum\n", false},
		{"protobuf suffix skipped", "diff --git a/api_pb2.py b/api_pb2.py\n", false},
		{"dotfile basename skipped", "diff --git a/.env b/.env\n", false},
		{"dot directory skipped", "diff --git a/.github/workflows/ci.yaml b/.github/workflows/ci.yaml\n", false},
		{"node_modules skipped", "diff --git a/node_modules/x/i.js b/node_modules/x/i.js\n", false},
		// Every .json is skipped here, even ones DetectLanguage calls build-config.
		{"package.json skipped", "diff --git a/package.json b/package.json\n", false},
		// Git does not quote spaces; it quotes non-ASCII as octal escapes.
		{"har name with spaces skipped", "diff --git a/e2e/Phone Frage anzeigen.har b/e2e/Phone Frage anzeigen.har\n", false},
		{"har octal-escaped name skipped", "diff --git \"a/e2e/Pr\\303\\244vention.har\" \"b/e2e/Pr\\303\\244vention.har\"\n", false},
		{"har prefix in a source name reviewed", "diff --git a/e2e/x.harness.ts b/e2e/x.harness.ts\n", true},
		{"src:// dst:// png skipped", "diff --git src://logo.png dst://logo.png\n", false},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			if got := IsReviewable(tc.input); got != tc.want {
				t.Errorf("IsReviewable() = %v, want %v", got, tc.want)
			}
		})
	}
}

// The binary-marker scan is bounded at 500 characters, not bytes, so a
// multi-byte prefix must not shift the cut.
func TestBinaryMarkerScanIsRuneBounded(t *testing.T) {
	// 400 multi-byte runes, then the marker: still inside the 500-rune window.
	prefix := "diff --git a/f.q b/f.q\n" + strings.Repeat("ü", 400) + "\n"
	if IsReviewable(prefix + "Binary files a/f.q and b/f.q differ\n") {
		t.Error("marker within 500 runes should be seen")
	}
	// Push the marker past 500 runes: no longer seen.
	far := "diff --git a/f.q b/f.q\n" + strings.Repeat("ü", 600) + "\n"
	if !IsReviewable(far + "Binary files a/f.q and b/f.q differ\n") {
		t.Error("marker beyond 500 runes should not be seen")
	}
}

// PathIsReviewable is the name-based half of IsReviewable, for callers holding
// a path but no diff text (the too-large log listing a PR from /changes).
func TestPathIsReviewable(t *testing.T) {
	cases := []struct {
		path string
		want bool
	}{
		{"src/app.go", true},
		// Size-gated, not skipped: there is no diff here to count.
		{"src/main/resources/application.properties", true},
		// The case this was written for: e2e fixtures dominating a diff.
		{"apps/e2e/fixtures/fallartwechsel.json", false},
		{"e2e/recordings/Erfolgreich Summary einblenden.har", false},
		{"docs/architecture/flow.puml", false},
		{".github/workflows/ci.yaml", false},
	}
	for _, c := range cases {
		if got := PathIsReviewable(c.path); got != c.want {
			t.Errorf("PathIsReviewable(%q) = %v, want %v", c.path, got, c.want)
		}
	}
}

// One source of truth for the skip lists: a path both functions can judge must
// get the same verdict, or a list edit would make the log disagree with the
// review it describes.
func TestPathIsReviewableAgreesWithIsReviewable(t *testing.T) {
	cases := []struct {
		path string
		want bool
	}{
		{"src/app.go", true},
		{"README.md", true},
		{"src/app.ts", true},
		{"vendor/github.com/x/y.go", true}, // no vendor/ rule
		{"src/main/resources/application.properties", true},
		{"fixtures/big.json", false},
		{"docs/flow.puml", false},
		{"assets/logo.png", false},
		{"assets/Logo.PNG", false},
		{"go.sum", false},
		{"web/pnpm-lock.yaml", false},
		{"yarn.lock", false},
		{"Cargo.lock", false},
		{"static/app.min.js", false},
		{"static/app.min.css", false},
		{"node_modules/pkg/index.js", false},
		{"dist/bundle.js", false},
		{"pkg/foo.egg-info/setup.py", false},
		{"api/service_pb2.py", false},
		{".github/workflows/ci.yaml", false},
		{"config/.env", false},
	}
	for _, c := range cases {
		p := c.path
		fd := "diff --git a/" + p + " b/" + p + "\n--- a/" + p + "\n+++ b/" + p + "\n@@ -0,0 +1 @@\n+x\n"
		got, viaDiff := PathIsReviewable(p), IsReviewable(fd)
		if got != viaDiff {
			t.Errorf("%q: PathIsReviewable=%v but IsReviewable=%v", p, got, viaDiff)
		}
		if got != c.want {
			t.Errorf("PathIsReviewable(%q) = %v, want %v", p, got, c.want)
		}
	}
}

// propertiesDiff builds a diff of path with n added lines, behind the ---/+++
// headers that must not count.
func propertiesDiff(path string, n int) string {
	var b strings.Builder
	b.WriteString("diff --git a/" + path + " b/" + path + "\n--- a/" + path + "\n+++ b/" + path + "\n@@ -0,0 +1 @@\n")
	for i := 0; i < n; i++ {
		b.WriteString("+key=value\n")
	}
	return b.String()
}

// .properties is sent up to 50 changed lines and skipped whole past it: a hand
// edit is worth a look, a regenerated i18n bundle is not.
func TestPropertiesSizeGate(t *testing.T) {
	cases := []struct {
		name string
		path string
		fd   string
		over bool
	}{
		{"small diff", "src/main/resources/application.properties", propertiesDiff("src/main/resources/application.properties", 3), false},
		{"one over", "messages.properties", propertiesDiff("messages.properties", 51), true},
		{"removals count", "messages.properties", strings.Replace(propertiesDiff("messages.properties", 51), "+key=value\n", "-key=value\n", 26), true},
		// Inside a hunk, a removed "-- x" reads "--- x" and is a change.
		{"removed line starting --", "messages.properties", strings.ReplaceAll(propertiesDiff("messages.properties", 51), "\n+key=value", "\n--- key"), true},
		{"other types not gated", "src/app.go", propertiesDiff("src/app.go", 500), false},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			if _, _, over := ExceedsSizeGate(tc.path, tc.fd); over != tc.over {
				t.Errorf("ExceedsSizeGate() over = %v, want %v", over, tc.over)
			}
			// The gate is not reviewability: the close-time rollup still
			// counts a file reviewed over several small pushes.
			if !IsReviewable(tc.fd) {
				t.Error("IsReviewable() = false; the size gate must not live in it")
			}
		})
	}

	changed, limit, _ := ExceedsSizeGate("messages.properties", propertiesDiff("messages.properties", 51))
	if changed != 51 || limit != 50 {
		t.Errorf("ExceedsSizeGate = (%d, %d), want (51, 50): headers must not count", changed, limit)
	}
}
