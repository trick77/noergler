package diff

import (
	"fmt"
	"strings"

	"github.com/trick77/noergler/internal/lang"
)

// Excerpt bounds, unmeasured: the most a Q&A shows of a file it does not
// review is (2*ExcerptRadius+1) lines of ExcerptLineRunes each. A skipped
// file (.json, a lockfile) can be megabytes, a minified one a single line.
const (
	ExcerptRadius    = 10
	ExcerptLineRunes = 200
)

// HunkExcerpt is the part of fileDiff around new-side line newLine: the
// hunk holding it, cut to radius lines either side, under a recomputed
// `@@` header so NumberDiff numbers it as the file does. A line longer than
// lineRunes is cut and marked. "" when no hunk holds the line on its new
// side (a binary file, a header-only diff, a removed or unchanged line
// outside the diff).
func HunkExcerpt(fileDiff string, newLine, radius, lineRunes int) string {
	headerLines, hunks := ParseHunks(fileDiff)
	for _, h := range hunks {
		at, old, nw := -1, h.OldStart, h.NewStart
		olds := make([]int, len(h.BodyLines))
		news := make([]int, len(h.BodyLines))
		for i, line := range h.BodyLines {
			olds[i], news[i] = old, nw
			if strings.HasPrefix(line, `\`) {
				continue
			}
			if newSideLine(line) {
				if nw == newLine && at < 0 {
					at = i
				}
				nw++
			}
			if line == "" || line[0] == '-' || line[0] == ' ' {
				old++
			}
		}
		if at < 0 {
			continue
		}
		from, to := max(0, at-radius), min(len(h.BodyLines), at+radius+1)
		var oldCount, newCount int
		body := make([]string, 0, to-from)
		for _, line := range h.BodyLines[from:to] {
			if !strings.HasPrefix(line, `\`) {
				if newSideLine(line) {
					newCount++
				}
				if line == "" || line[0] == '-' || line[0] == ' ' {
					oldCount++
				}
			}
			if cut := lang.TruncateRunes(line, lineRunes); cut != line {
				line = cut + " [... cut]"
			}
			body = append(body, line)
		}
		var b strings.Builder
		for _, l := range headerLines {
			if strings.HasPrefix(l, "diff --git ") || strings.HasPrefix(l, "--- ") || strings.HasPrefix(l, "+++ ") {
				b.WriteString(lang.TruncateRunes(l, lineRunes) + "\n")
			}
		}
		fmt.Fprintf(&b, "@@ -%d,%d +%d,%d @@\n", olds[from], oldCount, news[from], newCount)
		b.WriteString(strings.Join(body, "\n"))
		return b.String()
	}
	return ""
}
