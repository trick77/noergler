package render

import (
	"fmt"
	"strings"

	"github.com/trick77/noergler/internal/lang"
)

// Sentinel markers for the two banners we prepend to an existing summary
// comment. Re-runs detect these and replace the previous banner instead of
// stacking new ones.
const (
	StaleBannerSentinel = "<!-- noergler-stale-banner -->"
	CostBannerSentinel  = "<!-- noergler-cost-banner -->"
)

// Visible markers, used as a defensive fallback in case Bitbucket's markdown
// renderer strips the HTML comment sentinel before returning the body.
// Without it, banners would stack on repeated failures.
//
// The cost banner has one wording, so a prefix identifies it. The stale
// banner has three (timeout, unparseable, too large), so matching only the
// timeout prefix would let a renderer that ate the sentinel stack the other
// two. staleBannerMarker is the phrase all six variants share, checked as a
// substring of the banner row rather than a prefix
// (TestStaleBannerFallbackCoversAllThreeNoticeKinds).
//
// Each marker exists once per language: a PR author who switches language
// leaves a banner in the old one, and missing it would stack the next.
const (
	staleBannerVisiblePrefix = "⚠️"
	staleBannerMarker        = "findings below reflect"
	StaleBannerMarkerDE      = "Findings unten zeigen"
	costBannerVisiblePrefix  = "⚠️ **Cost limit exceeded**"
	costBannerVisibleDE      = "⚠️ **Kostenlimit überschritten**"
)

// StripStaleBanner removes a leading staleness banner block. Idempotent.
func StripStaleBanner(body string) string {
	return stripBanner(body, StaleBannerSentinel, isStaleBannerRow)
}

// StripCostBanner removes a leading cost-limit banner block. Idempotent.
func StripCostBanner(body string) string {
	return stripBanner(body, CostBannerSentinel, func(line string) bool {
		return strings.HasPrefix(line, costBannerVisiblePrefix) || strings.HasPrefix(line, costBannerVisibleDE)
	})
}

// isStaleBannerRow reports whether a line looks like one of our three stale
// banners: the warning sign and the phrase every variant carries. Both are
// required, so an unrelated warning the model wrote is left alone.
func isStaleBannerRow(line string) bool {
	return strings.HasPrefix(line, staleBannerVisiblePrefix) &&
		(strings.Contains(line, staleBannerMarker) || strings.Contains(line, StaleBannerMarkerDE))
}

// stripBanner implements both strippers, which are the same algorithm.
//
// Detection priority is sentinel first, then the visible prefix on the first
// non-blank line. On a hit, everything up to and including the first blank
// line that follows the banner row is dropped.
//
// One edge is surprising and is reproduced deliberately: when a
// sentinel-less banner is preceded by blank lines, detection finds the prefix
// on the first non-blank line, but the strip scan starts at line 0, ends
// immediately, and then only eats the leading blanks. The banner row itself
// survives. Unreachable with our own banners, which never lead with a blank
// line; pinned so a tidy-up cannot quietly change it.
func stripBanner(body, sentinel string, isBannerRow func(string) bool) string {
	hasSentinel := strings.HasPrefix(body, sentinel)
	lines := strings.Split(body, "\n")
	if !hasSentinel {
		firstContent := ""
		for _, line := range lines {
			if strings.TrimSpace(line) != "" {
				firstContent = line
				break
			}
		}
		if !isBannerRow(firstContent) {
			return body
		}
	}

	i := 0
	if hasSentinel {
		i = 1
	}
	for i < len(lines) && strings.TrimSpace(lines[i]) != "" {
		i++
	}
	for i < len(lines) && strings.TrimSpace(lines[i]) == "" {
		i++
	}
	return strings.Join(lines[i:], "\n")
}

// StaleBanner builds the sentinel-marked banner block prepended to an
// existing summary when a re-review did not complete.
func StaleBanner(line string) string {
	return StaleBannerSentinel + "\n" + line
}

// CostLimitBanner builds the sentinel-marked over-limit banner block.
//
// At the cap everything stops, mentions included (decided), so the banner
// names no way around it but a higher limit. blocked reports whether a
// review was skipped entirely (the latest commit was not reviewed); false is
// a completed run that overshot the cap, or a reply or question refused.
func CostLimitBanner(l lang.Lang, cumulativeUSD, limitUSD float64, blocked bool) string {
	if l != lang.EN {
		msg := fmt.Sprintf(
			"%s — PR gesamt **$%.2f**, über dem Limit von **$%.2f**. Reviews und Antworten sind pausiert. "+
				"Einen Admin bitten, `REVIEW_MAX_PR_COST_USD` zu erhöhen.",
			costBannerVisibleDE, cumulativeUSD, limitUSD)
		if blocked {
			msg += costBlockedDE
		}
		return CostBannerSentinel + "\n" + msg
	}
	msg := fmt.Sprintf(
		"%s — PR total **$%.2f**, over the **$%.2f** limit. Reviews and answers are paused. "+
			"Ask an admin to raise `REVIEW_MAX_PR_COST_USD`.",
		costBannerVisiblePrefix, cumulativeUSD, limitUSD)
	if blocked {
		msg += costBlockedEN
	}
	return CostBannerSentinel + "\n" + msg
}

// StoppedBannerSentinel marks the banner a stopped PR carries on its summary.
const StoppedBannerSentinel = "<!-- noergler-stopped-banner -->"

// The stopped banner's visible prefixes, the fallback when a renderer ate
// the sentinel.
const (
	stoppedBannerVisibleEN = "⏸️ **Reviews stopped**"
	stoppedBannerVisibleDE = "⏸️ **Reviews gestoppt**"
)

// StoppedBanner is the banner on the summary of a PR someone told noergler
// to stop reviewing: who, and how to bring the reviews back. by is a
// Bitbucket user name, in backticks so it notifies no one.
func StoppedBanner(l lang.Lang, by, bot string) string {
	who := ""
	if by != "" {
		who = l.Pick(" von ", " by ") + "`" + strings.ReplaceAll(by, "`", "") + "`"
	}
	return StoppedBannerSentinel + "\n" + l.Pick(
		stoppedBannerVisibleDE+who+". Neue Pushes werden nicht geprüft, Fragen beantworte ich weiterhin. `@"+bot+" review` nimmt die Reviews wieder auf.",
		stoppedBannerVisibleEN+who+". New pushes are not reviewed; questions are still answered. `@"+bot+" review` resumes them.")
}

// StripStoppedBanner removes a leading stopped banner block. Idempotent.
// Below a cost or stale banner it is PlaceStoppedBanner's to find.
func StripStoppedBanner(body string) string {
	return stripBanner(body, StoppedBannerSentinel, func(line string) bool {
		return strings.HasPrefix(line, stoppedBannerVisibleEN) || strings.HasPrefix(line, stoppedBannerVisibleDE)
	})
}

// RateLimitIgnoreBannerSentinel marks the banner of a PR ignored for good
// after a large prompt hit the rate limit twice.
const RateLimitIgnoreBannerSentinel = "<!-- noergler-ratelimit-banner -->"

// The rate-limit banner's visible prefixes, the fallback when a renderer ate
// the sentinel, and its second paragraph's.
const (
	rateLimitBannerVisibleEN     = "⛔ **PR ignored**"
	rateLimitBannerVisibleDE     = "⛔ **PR wird ignoriert**"
	rateLimitSuggestionVisibleEN = "**Suggestion:**"
	rateLimitSuggestionVisibleDE = "**Vorschlag:**"
)

// RateLimitIgnoreBanner is the banner on the summary of a PR noergler
// ignores for good: its prompt hit the rate limit twice. Two paragraphs, the
// second the suggestion; StripRateLimitIgnoreBanner removes both. commit is
// the last failed one, shown as its 7-character prefix.
func RateLimitIgnoreBanner(l lang.Lang, commit string) string {
	short := ShortSHA(commit, 7)
	if short == "" {
		short = l.Pick("unbekannt", "unknown")
	}
	return RateLimitIgnoreBannerSentinel + "\n" + l.Pick(
		rateLimitBannerVisibleDE+": Dieser PR ist zu gross für das KI-Modell (Token-Limit zweimal überschritten, "+
			"zuletzt Commit `"+short+"`). noergler reviewt ihn nicht mehr, auch nicht nach neuen Pushes, "+
			"und beantwortet hier keine Fragen mehr.\n\n"+
			rateLimitSuggestionVisibleDE+" Den Change wenn möglich in kleinere PRs aufteilen. Ein neuer PR wird wieder normal reviewt.",
		rateLimitBannerVisibleEN+": This PR is too large for the AI model (token limit exceeded twice, "+
			"last at commit `"+short+"`). noergler no longer reviews it, not even after new pushes, "+
			"and no longer answers questions here.\n\n"+
			rateLimitSuggestionVisibleEN+" If possible, split the change into smaller PRs. A new PR is reviewed as usual.")
}

// StripRateLimitIgnoreBanner removes a leading rate-limit banner block, its
// suggestion paragraph included. Idempotent.
func StripRateLimitIgnoreBanner(body string) string {
	rest := stripBanner(body, RateLimitIgnoreBannerSentinel, func(line string) bool {
		return strings.HasPrefix(line, rateLimitBannerVisibleEN) || strings.HasPrefix(line, rateLimitBannerVisibleDE)
	})
	if rest == body {
		return body
	}
	// rest no longer starts with the sentinel: the visible prefix decides.
	return stripBanner(rest, RateLimitIgnoreBannerSentinel, func(line string) bool {
		return strings.HasPrefix(line, rateLimitSuggestionVisibleEN) || strings.HasPrefix(line, rateLimitSuggestionVisibleDE)
	})
}

// The blocked sentence, in both languages: CostBannerSaysBlocked looks for it.
const (
	costBlockedEN = " The latest commit was **not** reviewed."
	costBlockedDE = " Der neueste Commit wurde **nicht** geprüft."
)

// CostBannerSaysBlocked reports whether body carries a cost banner that says
// a review was not run.
func CostBannerSaysBlocked(body string) bool {
	rest := StripCostBanner(body)
	if rest == body {
		return false
	}
	// The banner alone: summary text below it may quote the sentence.
	// On one line: a banner posted as its own comment is wrapped.
	banner := strings.Join(strings.Fields(strings.TrimSuffix(body, rest)), " ")
	return strings.Contains(banner, costBlockedEN) || strings.Contains(banner, costBlockedDE)
}
