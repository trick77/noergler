package render

import (
	"bytes"
	"encoding/json"
	"os"
	"regexp"
	"strings"
	"testing"

	"github.com/trick77/noergler/internal/lang"
)

// rewriteNoticeGolden pins the rewrite notice whole, per language: it is
// posted verbatim on real PRs.
type rewriteNoticeGolden struct {
	DE string `json:"de"`
	EN string `json:"en"`
}

func loadRewriteNoticeGolden(t *testing.T) rewriteNoticeGolden {
	t.Helper()
	blob, err := os.ReadFile("testdata/rewritenotice_golden.json")
	if err != nil {
		t.Fatalf("read rewrite notice golden: %v", err)
	}
	var g rewriteNoticeGolden
	if err := json.Unmarshal(blob, &g); err != nil {
		t.Fatalf("decode rewrite notice golden: %v", err)
	}
	return g
}

func TestRewriteNoticeIsPinned(t *testing.T) {
	g := loadRewriteNoticeGolden(t)
	if got := RewriteNotice(lang.DE, "bob", 3); got != g.DE {
		t.Errorf("RewriteNotice DE\n got:  %q\n want: %q", got, g.DE)
	}
	if got := RewriteNotice(lang.EN, "bob", 3); got != g.EN {
		t.Errorf("RewriteNotice EN\n got:  %q\n want: %q", got, g.EN)
	}
}

// The notice tags the pusher, names the count and never an amount.
func TestRewriteNoticeShape(t *testing.T) {
	money := regexp.MustCompile(`\$|USD|CHF|EUR|€|\d+[.,]\d+`)
	for _, l := range []lang.Lang{lang.DE, lang.EN} {
		got := RewriteNotice(l, "bob", 3)
		if !strings.HasPrefix(got, "@bob ") {
			t.Errorf("%s notice does not start with the mention: %q", l, got)
		}
		if !strings.Contains(got, l.Pick("3-mal", "3 times")) {
			t.Errorf("%s notice lacks the count: %q", l, got)
		}
		if m := money.FindString(got); m != "" {
			t.Errorf("%s notice names an amount (%q): %q", l, m, got)
		}
		for _, banned := range []string{"ß", "—", "\n", "**"} {
			if strings.Contains(got, banned) {
				t.Errorf("%s notice contains %q: %q", l, banned, got)
			}
		}
		quoted := RewriteNotice(l, "bob smith", 3)
		if !strings.HasPrefix(quoted, Mention("bob smith")+" ") || !strings.HasPrefix(quoted, `@"bob smith" `) {
			t.Errorf("%s notice does not quote a non-plain name: %q", l, quoted)
		}
	}
}

// TestRewriteNoticeGoldenUpdate rewrites testdata/rewritenotice_golden.json
// from the current builder when SKIP_GOLDEN_UPDATE=1; otherwise it does
// nothing.
func TestRewriteNoticeGoldenUpdate(t *testing.T) {
	if os.Getenv("SKIP_GOLDEN_UPDATE") != "1" {
		t.Skip("set SKIP_GOLDEN_UPDATE=1 to rewrite the golden")
	}
	g := rewriteNoticeGolden{
		DE: RewriteNotice(lang.DE, "bob", 3),
		EN: RewriteNotice(lang.EN, "bob", 3),
	}
	var buf bytes.Buffer
	enc := json.NewEncoder(&buf)
	enc.SetEscapeHTML(false)
	enc.SetIndent("", " ")
	if err := enc.Encode(g); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile("testdata/rewritenotice_golden.json", buf.Bytes(), 0o644); err != nil {
		t.Fatal(err)
	}
}
