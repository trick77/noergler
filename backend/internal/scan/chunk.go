package scan

import (
	"context"
	"errors"
	"fmt"
	"net/http"
	"slices"
	"sort"
	"strings"
	"unicode/utf8"

	"github.com/trick77/noergler/internal/bitbucket"
	"github.com/trick77/noergler/internal/diff"
	"github.com/trick77/noergler/internal/inference"
)

// Cursor is the first position not yet scanned: Path "" = start; Line 0
// or 1 = from the file's first line.
type Cursor struct {
	Path string
	Line int
}

// Skip reasons.
const (
	SkipBinary      = "binary"
	SkipInvalidUTF8 = "invalid_utf8"
	SkipTooLarge    = "too_large"
	SkipLineTooLong = "line_too_long"
	SkipGone        = "gone"
)

// Skipped is a file the scan passed over, with why.
type Skipped struct {
	Path, Reason string
}

// Chunk is one scan call's share of a repo.
type Chunk struct {
	Files   []diff.WholeFile // what the prompt shows, real line numbers via StartLine
	Next    Cursor           // where the following chunk starts; zero when Done
	Done    bool             // nothing left after this chunk
	Scanned int              // files this chunk finished (a file split over chunks counts in the chunk holding its last line)
	Skipped []Skipped
	Tokens  int
	// Cut: ctx ended before the chunk was full; Next is the first file not
	// read.
	Cut bool
}

// Overlap is how many lines a window of a split file repeats from the
// window before it, so code across the cut is seen whole once.
const Overlap = 40

// Paths keeps the reviewable paths, sorted bytewise and de-duplicated.
func Paths(all []string) []string {
	out := make([]string, 0, len(all))
	for _, p := range all {
		if p != "" && diff.PathIsReviewable(p) {
			out = append(out, p)
		}
	}
	sort.Strings(out)
	return slices.Compact(out)
}

// Reader returns a file's content at the scanned commit.
type Reader func(ctx context.Context, path string) (string, error)

// Cost is what a chunk's parts cost in tokens; Build sums it against the
// budget.
type Cost struct {
	// File is a whole file.
	File func(path, content string) int
	// Head is a window's heading.
	Head func(path string) int
	// Line is line n of a file, its newline included.
	Line func(n int, line string) int
}

// RawCost counts the content alone: no heading, no line numbers.
func RawCost(count func(string) int) Cost {
	return Cost{
		File: func(_, content string) int { return count(content) },
		Head: func(string) int { return 0 },
		Line: func(_ int, line string) int { return count(line) },
	}
}

// RenderedCost counts what the prompt shows (inference.RenderScanFiles):
// each file's block with the blank line before it, its heading and every
// line behind its number gutter, which costs about as much as a short
// line's code.
func RenderedCost(count func(string) int) Cost {
	return Cost{
		File: func(path, content string) int {
			return count("\n" + inference.RenderScanFiles([]diff.WholeFile{{Path: path, Content: content, StartLine: 1}}))
		},
		Head: func(path string) int { return count(renderedHead(path)) },
		Line: func(n int, line string) int { return count(renderedLine(n, line)) },
	}
}

// renderedHead and renderedLine are RenderScanFiles' heading (with the
// blank line before a file's block) and line; a test pins them to it.
func renderedHead(path string) string { return "\n## File: " + path + "\n" }

func renderedLine(n int, line string) string {
	return fmt.Sprintf("%5d  %s\n", n, strings.TrimSuffix(strings.TrimSuffix(line, "\n"), "\r"))
}

// Build cuts the next chunk from sorted paths (Paths), starting at cur.
// The same paths, contents, budget and cursor always give the same chunk,
// so resuming from Next after a restart reproduces exactly the chunks an
// uninterrupted run cuts.
//
// ctx ending (the read budget's deadline) after something was read cuts
// the chunk short (Cut): what was read is the chunk, Next the first file
// not read. The chunks after it may then differ from an uninterrupted
// run's; every reviewable line is still scanned once the walk ends, none
// skipped. With nothing read yet, ctx's error is returned.
//
// Whole files are added greedily while cost's sum stays within budget; a
// file that does not fit the rest of a non-empty chunk closes it. A file
// over the whole budget is cut on line boundaries into windows that
// repeat the previous window's last Overlap lines; a window chunk holds
// only that window, unless the window is the whole file. Window tokens are
// its heading plus the sum over its lines, each counted once per call. A
// file with a single line over budget is skipped whole.
//
// At most maxFiles files are read per call (skipped ones count; <= 0 = no
// cap). A read error other than too large (*bitbucket.ContentTooLarge) or
// 404 is returned as is: the caller retries the same cursor later.
func Build(ctx context.Context, paths []string, cur Cursor, budget int, cost Cost, read Reader, maxFiles int) (Chunk, error) {
	var ch Chunk
	i := sort.SearchStrings(paths, cur.Path)
	line := 1
	if i < len(paths) && paths[i] == cur.Path {
		line = max(cur.Line, 1)
	}
	reads := 0
	// cut ends the chunk before p when ctx ended: what was read stands.
	cut := func(p string, err error) (Chunk, error) {
		if len(ch.Files) == 0 && len(ch.Skipped) == 0 && ch.Scanned == 0 {
			return Chunk{}, err
		}
		ch.Next, ch.Cut = Cursor{Path: p, Line: line}, true
		return ch, nil
	}
	for i < len(paths) {
		p := paths[i]
		if maxFiles > 0 && reads >= maxFiles {
			ch.Next = Cursor{Path: p, Line: line}
			return ch, nil
		}
		if err := ctx.Err(); err != nil {
			return cut(p, err)
		}
		content, err := read(ctx, p)
		reads++
		if err != nil && ctx.Err() != nil {
			return cut(p, fmt.Errorf("read %s: %w", p, err))
		}
		if err != nil {
			var tl *bitbucket.ContentTooLarge
			switch {
			case errors.As(err, &tl):
				ch.Skipped = append(ch.Skipped, Skipped{p, SkipTooLarge})
			case bitbucket.Status(err) == http.StatusNotFound:
				ch.Skipped = append(ch.Skipped, Skipped{p, SkipGone})
			default:
				return Chunk{}, fmt.Errorf("read %s: %w", p, err)
			}
			i, line = i+1, 1
			continue
		}
		if reason := unreadable(content); reason != "" {
			ch.Skipped = append(ch.Skipped, Skipped{p, reason})
			i, line = i+1, 1
			continue
		}
		if content == "" {
			ch.Scanned++
			i, line = i+1, 1
			continue
		}
		if line == 1 {
			t := cost.File(p, content)
			if ch.Tokens+t <= budget {
				ch.Files = append(ch.Files, diff.WholeFile{Path: p, Content: content, StartLine: 1})
				ch.Tokens += t
				ch.Scanned++
				i++
				continue
			}
			if len(ch.Files) > 0 {
				ch.Next = Cursor{Path: p, Line: 1}
				return ch, nil
			}
		}

		// Window: the chunk holds no file yet.
		lines := splitLines(content)
		head := cost.Head(p)
		costs := make([]int, len(lines))
		tooLong := false
		for k, l := range lines {
			costs[k] = cost.Line(k+1, l)
			if head+costs[k] > budget {
				tooLong = true
				break
			}
		}
		if tooLong {
			ch.Skipped = append(ch.Skipped, Skipped{p, SkipLineTooLong})
			i, line = i+1, 1
			continue
		}
		if line > len(lines) {
			// Past the end: nothing of this file is left.
			ch.Scanned++
			i, line = i+1, 1
			continue
		}
		start, sum, last := line, head, line-1
		for last < len(lines) && sum+costs[last] <= budget {
			sum += costs[last]
			last++
		}
		// last is now the 1-based number of the window's final line.
		ch.Files = append(ch.Files, diff.WholeFile{
			Path:      p,
			Content:   strings.Join(lines[start-1:last], ""),
			StartLine: start,
		})
		ch.Tokens += sum
		if last < len(lines) {
			next := last + 1 - Overlap
			if next <= start {
				next = last + 1
			}
			ch.Next = Cursor{Path: p, Line: next}
			return ch, nil
		}
		ch.Scanned++
		i, line = i+1, 1
		if start > 1 {
			if i < len(paths) {
				ch.Next = Cursor{Path: paths[i], Line: 1}
				return ch, nil
			}
			break
		}
		// The window was the whole file: a normal file, keep filling.
	}
	ch.Done = true
	ch.Next = Cursor{}
	return ch, nil
}

// unreadable names why content is not scanned as text, "" when it is.
func unreadable(content string) string {
	if strings.IndexByte(content, 0) >= 0 {
		return SkipBinary
	}
	if !utf8.ValidString(content) {
		return SkipInvalidUTF8
	}
	return ""
}

// splitLines splits on "\n", each line keeping its newline; a final
// newline ends the last line and adds none.
func splitLines(content string) []string {
	lines := strings.SplitAfter(content, "\n")
	if lines[len(lines)-1] == "" {
		lines = lines[:len(lines)-1]
	}
	return lines
}
