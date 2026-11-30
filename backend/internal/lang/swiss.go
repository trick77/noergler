package lang

import "strings"

// SwissSS writes the model's German prose with Swiss spelling: ß becomes ss
// (ẞ becomes SS). The prompt asks for it, and a model does not always obey;
// this is the blunt rule that makes it hold.
//
// Code is left alone: fenced blocks (``` and ~~~), indented code blocks
// (four spaces or a tab) and inline spans of any backtick run may quote an
// identifier or a string that really contains ß.
//
// It lives here, not in render, so every package that stores or posts
// prose (render for Bitbucket, inference for an Almanach note) applies the
// one rule without a dependency on the other.
func SwissSS(s string) string {
	if !strings.ContainsAny(s, "ßẞ") {
		return s
	}
	swiss := strings.NewReplacer("ß", "ss", "ẞ", "SS")
	return mapProse(s, swiss.Replace, func(code string) string { return code })
}

// WithoutCode is s with its code blanked out, the same code SwissSS leaves
// alone: a fenced or indented block becomes an empty line, an inline span a
// space. For reading what a comment says in prose, never for posting.
func WithoutCode(s string) string {
	return mapProse(s, func(prose string) string { return prose }, func(code string) string {
		if strings.HasSuffix(code, "\n") {
			return "\n"
		}
		return " "
	})
}

// mapProse rewrites s piece by piece: prose through prose, code through
// code. A code line reaches code with its newline.
func mapProse(s string, prose, code func(string) string) string {
	var b strings.Builder
	b.Grow(len(s) + 8)
	fence := ""
	for _, line := range strings.SplitAfter(s, "\n") {
		trimmed := strings.TrimLeft(line, " \t")
		if fence != "" {
			if strings.HasPrefix(trimmed, fence) {
				fence = ""
			}
			b.WriteString(code(line))
			continue
		}
		if f := fenceOf(trimmed); f != "" && !inlineSpan(trimmed, f) {
			fence = f
			b.WriteString(code(line))
			continue
		}
		if strings.HasPrefix(line, "    ") || strings.HasPrefix(line, "\t") {
			b.WriteString(code(line))
			continue
		}
		b.WriteString(proseLine(line, prose, code))
	}
	return b.String()
}

// BacktickRun is the longest run of backticks in s: a fence or code span
// around s needs one more, or the text closes it early.
func BacktickRun(s string) int {
	longest, run := 0, 0
	for _, r := range s {
		if r == '`' {
			run++
			longest = max(longest, run)
		} else {
			run = 0
		}
	}
	return longest
}

// Fence is a backtick fence longer than any backtick run in s, at least
// three, so text inside it cannot close it early.
func Fence(s string) string {
	return strings.Repeat("`", max(3, BacktickRun(s)+1))
}

// OpenFence is the fence of a code block s opens and leaves unclosed, or "".
// A closing fence is the opener's character, at least as long, alone on its
// line; a backtick opener whose rest holds a backtick is an inline span.
func OpenFence(s string) string {
	open := ""
	for _, line := range strings.Split(s, "\n") {
		trimmed := strings.TrimLeft(line, " \t")
		f := fenceOf(trimmed)
		switch {
		case f == "":
		case open == "":
			if inlineSpan(trimmed, f) {
				continue
			}
			open = f
		case f[0] == open[0] && len(f) >= len(open) && strings.TrimSpace(trimmed[len(f):]) == "":
			open = ""
		}
	}
	return open
}

// inlineSpan reports whether a line starting with fence f opens an inline
// code span, not a block: a backtick opener whose rest holds a backtick.
func inlineSpan(trimmed, f string) bool {
	return f[0] == '`' && strings.Contains(trimmed[len(f):], "`")
}

// fenceOf is the opening fence of a line ("```", "~~~~", ...), or "".
func fenceOf(trimmed string) string {
	for _, c := range []byte{'`', '~'} {
		n := 0
		for n < len(trimmed) && trimmed[n] == c {
			n++
		}
		if n >= 3 {
			return trimmed[:n]
		}
	}
	return ""
}

// proseLine rewrites one prose line outside its code spans. A span opens
// with a run of backticks and closes with a run of the same length; an
// unclosed one shields the rest of the line, as Bitbucket renders it.
func proseLine(line string, prose, code func(string) string) string {
	var b strings.Builder
	for i := 0; i < len(line); {
		if line[i] == '`' {
			j := i
			for j < len(line) && line[j] == '`' {
				j++
			}
			run := line[i:j]
			end := strings.Index(line[j:], run)
			if end < 0 {
				b.WriteString(code(line[i:]))
				return b.String()
			}
			b.WriteString(code(line[i : j+end+len(run)]))
			i = j + end + len(run)
			continue
		}
		next := strings.IndexByte(line[i:], '`')
		if next < 0 {
			next = len(line) - i
		}
		b.WriteString(prose(line[i : i+next]))
		i += next
	}
	return b.String()
}
