package merge

import (
	"errors"
	"fmt"
	"strconv"
	"strings"

	"github.com/trick77/noergler/internal/lang"
)

// Ref names one line of a conflict by side and 1-based number: "T3" is
// the target side's third line, "S1" the source side's first. The model
// answers in refs, never in text: it cannot write a line neither side has,
// and the bytes (line ends, a BOM) stay as they were.
type Ref struct {
	Target bool
	N      int
}

func (r Ref) String() string {
	if r.Target {
		return "T" + strconv.Itoa(r.N)
	}
	return "S" + strconv.Itoa(r.N)
}

// ParseRef reads "T3" or "S1". A base ref ("B2") is no ref: the base is
// what both sides changed, taking it back undoes both.
func ParseRef(s string) (Ref, bool) {
	s = strings.TrimSpace(s)
	if len(s) < 2 || (s[0] != 'T' && s[0] != 'S') {
		return Ref{}, false
	}
	n, err := strconv.Atoi(s[1:])
	if err != nil || n < 1 {
		return Ref{}, false
	}
	return Ref{Target: s[0] == 'T', N: n}, true
}

// TrivialResolution is a trivial conflict's resolution: target's lines,
// then source's.
func TrivialResolution(c *Conflict) []Ref {
	out := make([]Ref, 0, len(c.Target)+len(c.Source))
	for i := range c.Target {
		out = append(out, Ref{Target: true, N: i + 1})
	}
	for i := range c.Source {
		out = append(out, Ref{N: i + 1})
	}
	return out
}

// ValidateResolution is the blunt check on a resolution, no judge: every
// ref names a line of the conflict, none twice, each side's lines keep
// their order, it is empty only when both sides are, and it brings back
// no base line a branch deleted or changed (undoesChange). reason is log
// vocabulary, empty when it stands.
func ValidateResolution(c *Conflict, refs []Ref) (reason string) {
	if len(refs) == 0 {
		if len(c.Target) == 0 && len(c.Source) == 0 {
			return ""
		}
		return "empty"
	}
	seen := map[Ref]bool{}
	lastT, lastS := 0, 0
	for _, r := range refs {
		side := c.Source
		if r.Target {
			side = c.Target
		}
		switch {
		case r.N < 1 || r.N > len(side):
			return "unknown_ref"
		case seen[r]:
			return "duplicate_ref"
		}
		seen[r] = true
		if r.Target {
			if r.N < lastT {
				return "order"
			}
			lastT = r.N
		} else {
			if r.N < lastS {
				return "order"
			}
			lastS = r.N
		}
	}
	if undoesChange(c, refs) {
		return "undoes_change"
	}
	return ""
}

// undoesChange reports a base text kept more often than both sides still
// have it beyond the base: max(0, t+s-b) times, over the whole region
// (Base, and each side with the trimmed Head and Tail). A base line one
// branch left as it was and the other deleted or changed is then kept by
// neither count, and keeping it undoes that branch's work. The prompt asks
// for the same (merge_conflict.txt); this is the check when a model does
// not follow it.
//
// Text compares exactly, line end aside: a re-indent is a change (YAML,
// Python), unlike Trivial and Dropped, which ignore whitespace to stay
// safe the other way. Counts know no position: a side that deletes a base
// `}` and adds one elsewhere looks like a kept copy, and a resolution with
// it may be refused. That fails safe, with no push.
func undoesChange(c *Conflict, refs []Ref) bool {
	count := func(lss ...[]string) map[string]int {
		m := map[string]int{}
		for _, ls := range lss {
			for _, l := range ls {
				m[TrimEOL(l)]++
			}
		}
		return m
	}
	base := count(c.Base)
	sides := count(c.Head, c.Target, c.Tail, c.Head, c.Source, c.Tail)
	kept := count(c.Head, Pick(c, refs), c.Tail)
	for x, n := range kept {
		if b := base[x]; b > 0 && n > max(0, sides[x]-b) {
			return true
		}
	}
	return false
}

// Pick is the lines refs name.
func Pick(c *Conflict, refs []Ref) []string {
	out := make([]string, 0, len(refs))
	for _, r := range refs {
		if r.Target {
			out = append(out, c.Target[r.N-1])
		} else {
			out = append(out, c.Source[r.N-1])
		}
	}
	return out
}

// Dropped is the lines of either side a resolution leaves out, target's
// first, without their terminators. Counted per text: a side's line is
// dropped as often as the side has its text more often than the merged
// region does, so a line both sides have, kept once, is no loss, and one
// copy of a line a side repeats on purpose is one. Text is compared
// without whitespace, as Trivial compares it: `f() {` left out beside a
// kept `f () {` is the same line, not a loss.
func Dropped(c *Conflict, refs []Ref) (target, source []string) {
	out := map[string]int{}
	for _, l := range Pick(c, refs) {
		out[lang.NoSpace(l)]++
	}
	side := func(lines []string, isTarget bool) []string {
		have := map[string]int{}
		for _, l := range lines {
			have[lang.NoSpace(l)]++
		}
		used := map[int]bool{}
		for _, r := range refs {
			if r.Target == isTarget {
				used[r.N] = true
			}
		}
		var dropped []string
		for i, l := range lines {
			t := lang.NoSpace(l)
			if !used[i+1] && have[t] > out[t] {
				dropped = append(dropped, TrimEOL(l))
				have[t]--
			}
		}
		return dropped
	}
	return side(c.Target, true), side(c.Source, false)
}

// TrimEOL is a line without its terminator, "\n" or "\r\n".
func TrimEOL(l string) string {
	return strings.TrimSuffix(strings.TrimSuffix(l, "\n"), "\r")
}

// TrimEOLs is TrimEOL over lines; nil stays nil.
func TrimEOLs(ls []string) []string {
	if ls == nil {
		return nil
	}
	out := make([]string, len(ls))
	for i, l := range ls {
		out[i] = TrimEOL(l)
	}
	return out
}

// ErrNoEOL is a line without a newline that would not end the file: joined
// with the next one it changes code nobody chose.
var ErrNoEOL = errors.New("a line without a newline inside the file")

// Assemble writes the merged file: settled lines as they are, each conflict
// as its resolution (one per conflict, in order).
func Assemble(chunks []Chunk, resolutions [][]Ref) ([]byte, error) {
	var lines []string
	k := 0
	for _, c := range chunks {
		if c.Conflict == nil {
			lines = append(lines, c.Lines...)
			continue
		}
		if k >= len(resolutions) {
			return nil, fmt.Errorf("conflict %d has no resolution", k+1)
		}
		lines = append(lines, Pick(c.Conflict, resolutions[k])...)
		k++
	}
	if k != len(resolutions) {
		return nil, fmt.Errorf("%d resolutions for %d conflicts", len(resolutions), k)
	}
	var b strings.Builder
	for i, l := range lines {
		if i < len(lines)-1 && !strings.HasSuffix(l, "\n") {
			return nil, ErrNoEOL
		}
		b.WriteString(l)
	}
	return []byte(b.String()), nil
}

// LineOf is the 1-based line in the assembled file where conflict k
// (0-based) starts, given the resolutions before it.
func LineOf(chunks []Chunk, resolutions [][]Ref, k int) int {
	line, seen := 1, 0
	for _, c := range chunks {
		if c.Conflict == nil {
			line += len(c.Lines)
			continue
		}
		if seen == k {
			return line
		}
		if seen < len(resolutions) {
			line += len(resolutions[seen])
		}
		seen++
	}
	return line
}

// ContextLines is the settled code shown around a conflict.
const ContextLines = 3

// Context is the settled lines around conflict k (0-based) of a file, at
// most ContextLines on each side, terminators kept.
func Context(chunks []Chunk, k int) (before, after []string) {
	seen := -1
	for i, c := range chunks {
		if c.Conflict == nil {
			continue
		}
		seen++
		if seen != k {
			continue
		}
		if i > 0 && chunks[i-1].Conflict == nil {
			ls := chunks[i-1].Lines
			before = ls[max(0, len(ls)-ContextLines):]
		}
		if i+1 < len(chunks) && chunks[i+1].Conflict == nil {
			ls := chunks[i+1].Lines
			after = ls[:min(len(ls), ContextLines)]
		}
		break
	}
	return before, after
}

// Whole is one side of c as a resolution: every line of target's side, or
// of source's.
func Whole(c *Conflict, target bool) []Ref {
	n := len(c.Source)
	if target {
		n = len(c.Target)
	}
	out := make([]Ref, n)
	for i := range out {
		out[i] = Ref{Target: target, N: i + 1}
	}
	return out
}

// Choosable reports a conflict the author may settle by picking one side
// whole: both sides hold lines, they share no non-blank line (whitespace
// ignored: a shared line beside each side's own is two additions, which
// T or S would halve, not two versions), and either alone passes
// ValidateResolution, so neither pick brings back a base line the other
// branch changed.
func Choosable(c *Conflict) bool {
	if len(c.Target) == 0 || len(c.Source) == 0 {
		return false
	}
	target := map[string]bool{}
	for _, l := range c.Target {
		if t := lang.NoSpace(l); t != "" {
			target[t] = true
		}
	}
	for _, l := range c.Source {
		if target[lang.NoSpace(l)] {
			return false
		}
	}
	return ValidateResolution(c, Whole(c, true)) == "" && ValidateResolution(c, Whole(c, false)) == ""
}

// ReadAnswer turns the model's ids, per conflict numbered from 1 in the
// order asked, into refs that each pass ValidateResolution. ask are the
// conflicts the model leaves to the author, each Choosable: they get nil
// refs and true in choose. Every conflict is answered or asked, never
// both. All or nothing: why is log vocabulary for the first problem,
// empty when every conflict stands.
func ReadAnswer(asked []*Conflict, answer map[int][]string, ask []int) (refs [][]Ref, choose []bool, why string) {
	choose = make([]bool, len(asked))
	for _, n := range ask {
		switch {
		case n < 1 || n > len(asked):
			return nil, nil, fmt.Sprintf("asked about conflict %d of %d", n, len(asked))
		case choose[n-1]:
			return nil, nil, fmt.Sprintf("asked about conflict %d twice", n)
		}
		if _, ok := answer[n]; ok {
			return nil, nil, fmt.Sprintf("conflict %d answered and asked", n)
		}
		if !Choosable(asked[n-1]) {
			return nil, nil, fmt.Sprintf("conflict %d: no whole side to pick", n)
		}
		choose[n-1] = true
	}
	if len(answer)+len(ask) != len(asked) {
		return nil, nil, fmt.Sprintf("%d resolutions and %d asked for %d conflicts", len(answer), len(ask), len(asked))
	}
	refs = make([][]Ref, len(asked))
	for i, c := range asked {
		if choose[i] {
			continue
		}
		ids, ok := answer[i+1]
		if !ok {
			return nil, nil, fmt.Sprintf("conflict %d unanswered", i+1)
		}
		rs := make([]Ref, 0, len(ids))
		for _, id := range ids {
			r, ok := ParseRef(id)
			if !ok {
				return nil, nil, fmt.Sprintf("conflict %d: bad ref %q", i+1, id)
			}
			rs = append(rs, r)
		}
		if why := ValidateResolution(c, rs); why != "" {
			return nil, nil, fmt.Sprintf("conflict %d: %s", i+1, why)
		}
		refs[i] = rs
	}
	return refs, choose, ""
}
