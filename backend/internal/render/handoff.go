package render

import (
	"fmt"
	"strings"

	"github.com/trick77/noergler/internal/lang"
)

// The handoff banner: written on the summary when a draft PR goes ready
// while noergler's finding threads are still open, so the human reviewers
// it is handed to see that the bot's round is not closed (user,
// 2026-10-22: a draft is the bot's turn, ready is the humans').
const (
	HandoffBannerSentinel = "<!-- noergler-handoff-banner -->"
	handoffVisibleEN      = "🔎 **Ready for review**"
	handoffVisibleDE      = "🔎 **Bereit für Reviewer**"
	// HandoffMaxLinks is how many open threads the banner links; the rest
	// are counted.
	HandoffMaxLinks = 5
)

// HandoffThread is one open finding thread the banner links to.
type HandoffThread struct {
	File string
	Line int
	URL  string
}

// HandoffBanner is the sentinel-marked banner for open threads. One line:
// the strippers end a banner at its first blank line.
func HandoffBanner(l lang.Lang, open []HandoffThread) string {
	n := len(open)
	links := make([]string, 0, min(n, HandoffMaxLinks))
	for _, t := range open[:min(n, HandoffMaxLinks)] {
		where := t.File
		if t.Line > 0 {
			where = fmt.Sprintf("%s:%d", t.File, t.Line)
		}
		links = append(links, fmt.Sprintf("[%s](%s)", inlineCode(where), t.URL))
	}
	list := strings.Join(links, ", ")
	more := n - len(links)
	var msg string
	if l == lang.EN {
		threads := "threads"
		if n == 1 {
			threads = "thread"
		}
		msg = fmt.Sprintf("%s — %d noergler %s still open: %s", handoffVisibleEN, n, threads, list)
		if more > 0 {
			msg += fmt.Sprintf(" and %d more", more)
		}
	} else {
		threads := "offene noergler-Threads"
		if n == 1 {
			threads = "offener noergler-Thread"
		}
		msg = fmt.Sprintf("%s — noch %d %s: %s", handoffVisibleDE, n, threads, list)
		if more > 0 {
			msg += fmt.Sprintf(" und %d weitere", more)
		}
	}
	return HandoffBannerSentinel + "\n" + msg + "."
}

// StripHandoffBanner removes a leading handoff banner block. Idempotent.
func StripHandoffBanner(body string) string {
	return stripBanner(body, HandoffBannerSentinel, func(line string) bool {
		return strings.HasPrefix(line, handoffVisibleEN) || strings.HasPrefix(line, handoffVisibleDE)
	})
}

// PlaceHandoffBanner rewrites a summary body with banner in place of any
// handoff banner it carries; an empty banner only removes the old one. A
// body with no handoff banner and none to add comes back unchanged, byte
// for byte, so the caller can skip the write.
//
// The cost and stale strippers look at the top of the body only, so the
// handoff banner always goes below them: on top it would hide theirs from
// their next run, and those would stack. Banners on top are peeled off in
// order, kept, and put back above it.
func PlaceHandoffBanner(body, banner string) string {
	return placeBelowTopBanners(body, banner, StripHandoffBanner, StripStoppedBanner)
}

// PlaceStoppedBanner is PlaceHandoffBanner for the stopped banner: below the
// cost, stale and rate-limit banners, for the same reason. An empty banner
// removes it. One order, whichever was written last: cost and stale,
// rate-limit, stopped, handoff. So the stopped banner peels the top three,
// and the handoff banner peels the stopped one too.
func PlaceStoppedBanner(body, banner string) string {
	return placeBelowTopBanners(body, banner, StripStoppedBanner, nil)
}

// PlaceRateLimitIgnoreBanner is PlaceStoppedBanner for the rate-limit
// banner: it blocks, so it sits with the top banners, below cost and stale
// and above stopped and handoff. An empty banner removes it.
func PlaceRateLimitIgnoreBanner(body, banner string) string {
	return placeBelowTopBanners(body, banner, StripRateLimitIgnoreBanner, nil)
}

// placeBelowTopBanners replaces the banner own strips with banner, below
// the cost, stale and rate-limit banners and other (nil: none), which are
// peeled off the top in order and put back above it.
func placeBelowTopBanners(body, banner string, own, other func(string) string) string {
	orig := body
	var head []string
	had := false
	for {
		if s := own(body); s != body {
			had = true
			body = s
			continue
		}
		peeled := false
		for _, strip := range []func(string) string{StripCostBanner, StripStaleBanner, StripRateLimitIgnoreBanner, other} {
			if strip == nil {
				continue
			}
			if s := strip(body); s != body {
				head = append(head, strings.TrimRight(body[:len(body)-len(s)], "\r\n"))
				body = s
				peeled = true
				break
			}
		}
		if !peeled {
			break
		}
	}
	if !had && banner == "" {
		return orig
	}
	if banner != "" {
		head = append(head, banner)
	}
	if body != "" {
		head = append(head, body)
	}
	return strings.Join(head, "\n\n")
}

// inlineCode quotes s as inline code with a fence longer than any backtick
// run inside it, so a path holding a backtick or "](" cannot break the
// banner's markdown (code spans bind tighter than link brackets).
func inlineCode(s string) string {
	longest := lang.BacktickRun(s)
	if longest == 0 {
		return "`" + s + "`"
	}
	fence := strings.Repeat("`", longest+1)
	return fence + " " + s + " " + fence
}
