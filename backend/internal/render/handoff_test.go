package render

import (
	"fmt"
	"strings"
	"testing"

	"github.com/trick77/noergler/internal/lang"
)

func threads(n int) []HandoffThread {
	out := make([]HandoffThread, n)
	for i := range out {
		out[i] = HandoffThread{File: "a.go", Line: i + 1, URL: fmt.Sprintf("https://bb/c%d", i+1)}
	}
	return out
}

func TestHandoffBannerCapsTheLinksAndCountsTheRest(t *testing.T) {
	got := HandoffBanner(lang.EN, threads(7))
	want := HandoffBannerSentinel + "\n🔎 **Ready for review** — 7 noergler threads still open: " +
		"[`a.go:1`](https://bb/c1), [`a.go:2`](https://bb/c2), [`a.go:3`](https://bb/c3), " +
		"[`a.go:4`](https://bb/c4), [`a.go:5`](https://bb/c5) and 2 more."
	if got != want {
		t.Errorf("banner =\n%s\nwant\n%s", got, want)
	}
	de := HandoffBanner(lang.DE, threads(6))
	wantDE := HandoffBannerSentinel + "\n🔎 **Bereit für Reviewer** — noch 6 offene noergler-Threads: " +
		"[`a.go:1`](https://bb/c1), [`a.go:2`](https://bb/c2), [`a.go:3`](https://bb/c3), " +
		"[`a.go:4`](https://bb/c4), [`a.go:5`](https://bb/c5) und 1 weitere."
	if de != wantDE {
		t.Errorf("German banner =\n%s\nwant\n%s", de, wantDE)
	}
	// One thread: the singular, no tail.
	if got, want := HandoffBanner(lang.EN, threads(1)), HandoffBannerSentinel+"\n🔎 **Ready for review** — 1 noergler thread still open: [`a.go:1`](https://bb/c1)."; got != want {
		t.Errorf("single banner =\n%s\nwant\n%s", got, want)
	}
	if got, want := HandoffBanner(lang.DE, threads(1)), HandoffBannerSentinel+"\n🔎 **Bereit für Reviewer** — noch 1 offener noergler-Thread: [`a.go:1`](https://bb/c1)."; got != want {
		t.Errorf("German single banner =\n%s\nwant\n%s", got, want)
	}
	// A path cannot break the markdown: a backtick widens the fence.
	odd := HandoffBanner(lang.EN, []HandoffThread{{File: "a`b](x).go", Line: 3, URL: "u"}})
	if !strings.Contains(odd, "[`` a`b](x).go:3 ``](u)") {
		t.Errorf("odd path banner = %s", odd)
	}
	// A whole-file comment has no line.
	if got := HandoffBanner(lang.EN, []HandoffThread{{File: "a.go", URL: "u"}}); !strings.Contains(got, "[`a.go`](u).") {
		t.Errorf("file-level banner = %s", got)
	}
}

func TestStripHandoffBannerBySentinelAndByItsVisibleRow(t *testing.T) {
	body := "## Summary\n\nbody"
	for _, l := range []lang.Lang{lang.EN, lang.DE} {
		banner := HandoffBanner(l, threads(1))
		if got := StripHandoffBanner(banner + "\n\n" + body); got != body {
			t.Errorf("%s with sentinel: %q", l, got)
		}
		// A renderer that ate the sentinel.
		row := strings.TrimPrefix(banner, HandoffBannerSentinel+"\n")
		if got := StripHandoffBanner(row + "\n\n" + body); got != body {
			t.Errorf("%s without sentinel: %q", l, got)
		}
	}
	if got := StripHandoffBanner(body); got != body {
		t.Errorf("no banner: %q", got)
	}
}

// Every banner keeps its place and none stacks, however often each is
// written: cost and stale on top (their strippers look only there), the
// handoff below them.
func TestPlaceHandoffBannerNeverStacksAndStaysBelowTheOthers(t *testing.T) {
	body := "## Summary\n\nbody"
	cost := CostLimitBanner(lang.EN, 6, 5, false)
	stale := StaleBanner("⚠️ x — findings below reflect an earlier commit.")
	hand := HandoffBanner(lang.EN, threads(2))

	got := PlaceHandoffBanner(cost+"\n\n"+stale+"\n\n"+body, hand)
	want := cost + "\n\n" + stale + "\n\n" + hand + "\n\n" + body
	if got != want {
		t.Fatalf("placed =\n%s\nwant\n%s", got, want)
	}
	newer := HandoffBanner(lang.EN, threads(1))
	if again := PlaceHandoffBanner(got, newer); again != cost+"\n\n"+stale+"\n\n"+newer+"\n\n"+body {
		t.Errorf("replaced =\n%s", again)
	}
	if gone := PlaceHandoffBanner(got, ""); gone != cost+"\n\n"+stale+"\n\n"+body {
		t.Errorf("removed =\n%s", gone)
	}
	// Nothing to add or remove: the body comes back byte for byte, so the
	// caller skips the write. A cost banner alone is such a body, and so is
	// one with CRLF line ends from a UI edit.
	for _, b := range []string{body, cost, cost + "\n\n" + body, "x\r\n\r\ny"} {
		if same := PlaceHandoffBanner(b, ""); same != b {
			t.Errorf("no banner, none to remove: %q -> %q", b, same)
		}
	}
	crlf := strings.ReplaceAll(cost, "\n", "\r\n") + "\r\n\r\n" + body
	once := PlaceHandoffBanner(crlf, hand)
	if twice := PlaceHandoffBanner(once, hand); twice != once {
		t.Errorf("CRLF body grows on every write:\n%q\n%q", once, twice)
	}
	// The next cost write still finds its banner on top.
	if StripCostBanner(got) == got {
		t.Error("cost banner no longer on top")
	}
}

// One banner order whatever was written last: cost and stale, stopped,
// handoff. Each placement replaces its own banner, never stacks it.
func TestStoppedAndHandoffBannersKeepOneOrder(t *testing.T) {
	cost := CostLimitBanner(lang.EN, 6, 5, false)
	stopped := StoppedBanner(lang.EN, "bob", "noergler")
	handoff := HandoffBanner(lang.EN, threads(1))
	want := cost + "\n\n" + stopped + "\n\n" + handoff + "\n\nSummary."

	for name, body := range map[string]string{
		"stopped last": PlaceStoppedBanner(cost+"\n\n"+handoff+"\n\nSummary.", stopped),
		"handoff last": PlaceHandoffBanner(cost+"\n\n"+stopped+"\n\nSummary.", handoff),
		"both again":   PlaceHandoffBanner(PlaceStoppedBanner(want, stopped), handoff),
	} {
		if body != want {
			t.Errorf("%s:\n%s\nwant:\n%s", name, body, want)
		}
	}
	if got := PlaceStoppedBanner(want, ""); got != cost+"\n\n"+handoff+"\n\nSummary." {
		t.Errorf("removal:\n%s", got)
	}
	if got := PlaceStoppedBanner("Summary.", ""); got != "Summary." {
		t.Errorf("nothing to remove changed the body: %q", got)
	}
}

// The rate-limit banner sits with the top banners: below cost and stale,
// above stopped and handoff, whatever was written last. Placing it again
// replaces it, never stacks it.
func TestRateLimitBannerKeepsItsPlace(t *testing.T) {
	cost := CostLimitBanner(lang.EN, 6, 5, false)
	stale := StaleBanner("⚠️ x — findings below reflect an earlier commit.")
	rl := RateLimitIgnoreBanner(lang.EN, "0123456789abcdef")
	stopped := StoppedBanner(lang.EN, "bob", "noergler")
	handoff := HandoffBanner(lang.EN, threads(1))
	want := cost + "\n\n" + stale + "\n\n" + rl + "\n\n" + stopped + "\n\n" + handoff + "\n\nSummary."

	for name, body := range map[string]string{
		"rate limit last": PlaceRateLimitIgnoreBanner(cost+"\n\n"+stale+"\n\n"+stopped+"\n\n"+handoff+"\n\nSummary.", rl),
		"stopped last":    PlaceStoppedBanner(cost+"\n\n"+stale+"\n\n"+rl+"\n\n"+handoff+"\n\nSummary.", stopped),
		"handoff last":    PlaceHandoffBanner(cost+"\n\n"+stale+"\n\n"+rl+"\n\n"+stopped+"\n\nSummary.", handoff),
		"all again":       PlaceHandoffBanner(PlaceStoppedBanner(PlaceRateLimitIgnoreBanner(want, rl), stopped), handoff),
	} {
		if body != want {
			t.Errorf("%s:\n%s\nwant:\n%s", name, body, want)
		}
	}
	if got := PlaceRateLimitIgnoreBanner("Summary.", rl); got != rl+"\n\nSummary." {
		t.Errorf("on a bare summary:\n%s", got)
	}
	if got := PlaceRateLimitIgnoreBanner(want, ""); got != cost+"\n\n"+stale+"\n\n"+stopped+"\n\n"+handoff+"\n\nSummary." {
		t.Errorf("removal:\n%s", got)
	}
	// A newer commit replaces the old banner.
	newer := RateLimitIgnoreBanner(lang.EN, "fedcba9876543210")
	if got := PlaceRateLimitIgnoreBanner(rl+"\n\nSummary.", newer); got != newer+"\n\nSummary." {
		t.Errorf("replaced:\n%s", got)
	}
}
