package render

import (
	"strings"
	"testing"

	"github.com/trick77/noergler/internal/lang"
)

// Expected values are written out case by case, not derived from the code
// under test.
func TestStripStaleBanner(t *testing.T) {
	const body = "### Overview\nBody."
	cases := []struct {
		name string
		in   string
		want string
	}{
		{
			name: "no banner returns unchanged",
			in:   "Just a normal summary.\n\nWith two paragraphs.",
			want: "Just a normal summary.\n\nWith two paragraphs.",
		},
		{
			name: "sentinel form is stripped",
			in:   StaleBannerSentinel + "\n⚠️ No response from the model within 10 minutes on commit `abc`.\n\n" + body,
			want: body,
		},
		{
			name: "visible prefix alone is stripped when the renderer ate the sentinel",
			in:   "⚠️ No response from the model within 10 minutes on commit `abc` — findings below reflect an earlier commit.\n\n" + body,
			want: body,
		},
		{
			name: "an unrelated warning emoji is left alone",
			in:   "⚠️ **Something else entirely** happened here.\n\n" + body,
			want: "⚠️ **Something else entirely** happened here.\n\n" + body,
		},
		{
			name: "several blank lines after the banner are all consumed",
			in:   StaleBannerSentinel + "\n⚠️ No response from the model within 10 minutes — findings below reflect an earlier commit.\n\n\n" + body,
			want: body,
		},
		{
			name: "empty body",
			in:   "",
			want: "",
		},
		{
			// Leading blank lines: the "skip to the first blank" loop ends
			// immediately at line 0, then the "skip blanks" loop eats both,
			// so the banner row itself survives and only the blanks go.
			// Unreachable with our own banners, which never lead with a
			// blank line; pinned because it is surprising.
			name: "leading blank lines are consumed but the banner row survives",
			in:   "\n\n⚠️ No response from the model within 10 minutes — findings below reflect an earlier commit.\n\nBody.",
			want: "⚠️ No response from the model within 10 minutes — findings below reflect an earlier commit.\n\nBody.",
		},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			if got := StripStaleBanner(c.in); got != c.want {
				t.Errorf("got %q, want %q", got, c.want)
			}
		})
	}
}

func TestStripCostBanner(t *testing.T) {
	const body = "### Overview\nBody."
	cases := []struct {
		name string
		in   string
		want string
	}{
		{"no banner", "Just a normal summary.\n\nWith two paragraphs.", "Just a normal summary.\n\nWith two paragraphs."},
		{"sentinel form", CostBannerSentinel + "\n⚠️ **Cost limit exceeded** — PR total **$1.00**, over the **$0.50** limit.\n\n" + body, body},
		{"visible prefix only", "⚠️ **Cost limit exceeded** — PR total **$1.00**.\n\n" + body, body},
		{"unrelated warning", "⚠️ Some other warning.\n\nBody.", "⚠️ Some other warning.\n\nBody."},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			if got := StripCostBanner(c.in); got != c.want {
				t.Errorf("got %q, want %q", got, c.want)
			}
		})
	}
}

// Repeated failures must replace the banner, never stack them.
func TestStrippersAreIdempotentAndDoNotStack(t *testing.T) {
	body := "### Overview\nBody."
	first := StaleBanner("⚠️ No response from the model within 10 minutes on commit `aaa`.") + "\n\n" + body
	// A second failure strips the old banner before prepending the new one.
	second := StaleBanner("⚠️ No response from the model within 10 minutes on commit `bbb`.") + "\n\n" + StripStaleBanner(first)
	if got := StripStaleBanner(second); got != body {
		t.Errorf("banners stacked: stripping once left %q", got)
	}
	if got := StripStaleBanner(StripStaleBanner(first)); got != body {
		t.Errorf("not idempotent: %q", got)
	}
}

// All three notice kinds share the stale banner, so the visible-prefix
// fallback has to catch all three. Matching only the timeout wording would
// stack the unparseable and too-large banners whenever Bitbucket's renderer
// ate the sentinel, which is the only case the fallback exists for.
func TestStaleBannerFallbackCoversAllThreeNoticeKinds(t *testing.T) {
	const body = "### Overview\nThe original body."
	banners := map[string]string{
		"timeout":     "⚠️ No response from the model within 5 minutes on commit `abc` — findings below reflect an earlier commit.",
		"unparseable": "⚠️ The model returned an unprocessable response on commit `abc` — findings below reflect an earlier commit.",
		"too large":   "⚠️ Commit `abc` is too large to review within the model's context window — findings below reflect the earlier commit `def`.",
	}
	for name, line := range banners {
		t.Run(name, func(t *testing.T) {
			// The sentinel is gone, as a renderer that strips HTML comments
			// would leave it.
			withBanner := line + "\n\n" + body
			if got := StripStaleBanner(withBanner); got != body {
				t.Errorf("banner not stripped, so a second failure would stack it:\n got: %q", got)
			}
		})
	}
}

// The marker alone is not enough: an unrelated warning the model wrote must
// survive, or a real finding could be eaten.
func TestStaleBannerFallbackIgnoresUnrelatedWarnings(t *testing.T) {
	for _, body := range []string{
		"⚠️ **Something else entirely** happened here.\n\nBody.",
		"The findings below reflect an earlier commit, says the model.\n\nBody.",
		"⚠️ A warning with no marker at all.\n\nBody.",
	} {
		if got := StripStaleBanner(body); got != body {
			t.Errorf("stripped an unrelated warning\n in:  %q\n got: %q", body, got)
		}
	}
}

func TestCostLimitBanner(t *testing.T) {
	// No "@mention to review anyway": at the cap a mention stops too.
	const want = CostBannerSentinel + "\n⚠️ **Cost limit exceeded** — PR total **$1.23**, over the **$0.50** limit. " +
		"Reviews and answers are paused. Ask an admin to raise `REVIEW_MAX_PR_COST_USD`."

	if got := CostLimitBanner(lang.EN, 1.2345, 0.5, false); got != want {
		t.Errorf("completed-run banner\n got:  %q\n want: %q", got, want)
	}
	blocked := want + " The latest commit was **not** reviewed."
	if got := CostLimitBanner(lang.EN, 1.2345, 0.5, true); got != blocked {
		t.Errorf("blocked banner\n got:  %q\n want: %q", got, blocked)
	}

	const wantDE = CostBannerSentinel + "\n⚠️ **Kostenlimit überschritten** — PR gesamt **$1.23**, über dem Limit von **$0.50**. " +
		"Reviews und Antworten sind pausiert. Einen Admin bitten, `REVIEW_MAX_PR_COST_USD` zu erhöhen."
	if got := CostLimitBanner(lang.DE, 1.2345, 0.5, false); got != wantDE {
		t.Errorf("German completed-run banner\n got:  %q\n want: %q", got, wantDE)
	}
	blockedDE := wantDE + " Der neueste Commit wurde **nicht** geprüft."
	if got := CostLimitBanner(lang.DE, 1.2345, 0.5, true); got != blockedDE {
		t.Errorf("German blocked banner\n got:  %q\n want: %q", got, blockedDE)
	}
}

// The banner a cost notice writes must be strippable by the cost stripper, or
// repeated blocked pushes stack.
func TestCostBannerRoundTrips(t *testing.T) {
	body := "### Overview\nBody."
	withBanner := CostLimitBanner(lang.EN, 1.0, 0.5, true) + "\n\n" + body
	if got := StripCostBanner(withBanner); got != body {
		t.Errorf("round trip failed: %q", got)
	}
}

// Only a cost banner with the blocked sentence says blocked, in either
// language.
func TestCostBannerSaysBlocked(t *testing.T) {
	for _, l := range []lang.Lang{lang.EN, lang.DE} {
		if !CostBannerSaysBlocked(CostLimitBanner(l, 6, 5, true) + "\n\nx") {
			t.Errorf("%s blocked banner not seen", l)
		}
		if CostBannerSaysBlocked(CostLimitBanner(l, 6, 5, false) + "\n\nx") {
			t.Errorf("%s plain banner read as blocked", l)
		}
	}
	if CostBannerSaysBlocked("The latest commit was **not** reviewed.") {
		t.Error("the sentence without a banner is not a banner")
	}
	quoted := CostLimitBanner(lang.EN, 6, 5, false) + "\n\nsomeone wrote: The latest commit was **not** reviewed."
	if CostBannerSaysBlocked(quoted) {
		t.Error("the sentence below a plain banner is not the banner's")
	}
}

func TestRateLimitIgnoreBanner(t *testing.T) {
	en := RateLimitIgnoreBanner(lang.EN, "0123456789abcdef")
	wantEN := RateLimitIgnoreBannerSentinel + "\n⛔ **PR ignored**: This PR is too large for the AI model " +
		"(token limit exceeded twice, last at commit `0123456`). noergler no longer reviews it, not even after new pushes, " +
		"and no longer answers questions here.\n\n**Suggestion:** If possible, split the change into smaller PRs. " +
		"A new PR is reviewed as usual."
	if en != wantEN {
		t.Errorf("EN =\n%s\nwant\n%s", en, wantEN)
	}
	de := RateLimitIgnoreBanner(lang.DE, "0123456789abcdef")
	wantDE := RateLimitIgnoreBannerSentinel + "\n⛔ **PR wird ignoriert**: Dieser PR ist zu gross für das KI-Modell " +
		"(Token-Limit zweimal überschritten, zuletzt Commit `0123456`). noergler reviewt ihn nicht mehr, auch nicht nach neuen Pushes, " +
		"und beantwortet hier keine Fragen mehr.\n\n**Vorschlag:** Den Change wenn möglich in kleinere PRs aufteilen. " +
		"Ein neuer PR wird wieder normal reviewt."
	if de != wantDE {
		t.Errorf("DE =\n%s\nwant\n%s", de, wantDE)
	}
	for _, s := range []string{en, de} {
		for _, banned := range []string{"Gateway", "Azure", "Rate-Limit", "gesperrt", "blocked", "ß"} {
			if strings.Contains(s, banned) {
				t.Errorf("banner says %q: %s", banned, s)
			}
		}
	}
}

// Both paragraphs go, by sentinel and by the visible rows; a second strip
// leaves the summary alone.
func TestStripRateLimitIgnoreBanner(t *testing.T) {
	body := "## Summary\n\n**Suggestion:** keep this, it is the summary's."
	for _, l := range []lang.Lang{lang.EN, lang.DE} {
		banner := RateLimitIgnoreBanner(l, "abcdef0123")
		got := StripRateLimitIgnoreBanner(banner + "\n\n" + body)
		if got != body {
			t.Errorf("%s with sentinel: %q", l, got)
		}
		if again := StripRateLimitIgnoreBanner(got); again != body {
			t.Errorf("%s second strip: %q", l, again)
		}
		row := strings.TrimPrefix(banner, RateLimitIgnoreBannerSentinel+"\n")
		if got := StripRateLimitIgnoreBanner(row + "\n\n" + body); got != body {
			t.Errorf("%s without sentinel: %q", l, got)
		}
		if got := StripRateLimitIgnoreBanner(banner); got != "" {
			t.Errorf("%s banner alone: %q", l, got)
		}
		// Wrapped, as a fresh summary is.
		if got := StripRateLimitIgnoreBanner(WrapProse(banner)); got != "" {
			t.Errorf("%s wrapped banner alone: %q", l, got)
		}
	}
	if got := StripRateLimitIgnoreBanner(body); got != body {
		t.Errorf("no banner: %q", got)
	}
}
