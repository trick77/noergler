package diff

import (
	"hash/fnv"
	"slices"
	"strconv"
	"strings"
)

// NumberDiff prefixes every hunk body line with its new-file line number, so
// the model reads a finding's line instead of counting it from the `@@`
// header. Counting is what put findings past the end of a file and one hunk
// line off in the evals.
//
// Added and context lines carry their number; a removed line and a
// `\ No newline` marker carry a blank gutter of the same width, since neither
// exists in the new file. Header lines (diff --git, ---, +++) and `@@` lines
// pass through unchanged. The gutter width is the widest number actually
// written, so columns line up.
//
// The width is NOT taken from the `@@` counts: a body can hold more new-side
// lines than its header claims (context expansion does not count
// space-stripped blank lines), and a width sized from the header would be one
// digit short the moment the real count crosses 9, 99, 999.
//
// Splits on "\n" only, like ParseHunks: this is the diff the prompt shows,
// and its own terminators are the only ones that may split it.
func NumberDiff(fileDiff string) string {
	lines := strings.Split(fileDiff, "\n")

	// Pass one: the number each line carries, 0 for none.
	nums := make([]int, len(lines))
	highest, next, inHunk := 0, 0, false
	for i, line := range lines {
		if m := hunkHeaderRE.FindStringSubmatch(line); m != nil {
			next, inHunk = atoiOr(m[3], 0), true
			continue
		}
		// The trailing "" of a diff ending in a newline stays as it was, so
		// the rejoin reproduces that newline and nothing more.
		if !inHunk || (i == len(lines)-1 && line == "") || !newSideLine(line) {
			continue
		}
		nums[i] = next
		highest = max(highest, next)
		next++
	}

	// Pass two: render with the width the numbers need.
	width := len(strconv.Itoa(highest))
	blank := strings.Repeat(" ", width)
	out := make([]string, 0, len(lines))
	inHunk = false
	for i, line := range lines {
		switch {
		case hunkHeaderRE.MatchString(line):
			inHunk = true
			out = append(out, line)
		case !inHunk || (i == len(lines)-1 && line == ""):
			out = append(out, line)
		case newSideLine(line):
			out = append(out, pad(nums[i], width)+" "+line)
		default:
			out = append(out, blank+" "+line)
		}
	}
	return strings.Join(out, "\n")
}

// newSideLine reports whether a hunk body line exists in the new file: an
// added line, a context line, or an empty line (a context line whose single
// leading space was stripped in transit).
func newSideLine(line string) bool {
	return line == "" || line[0] == '+' || line[0] == ' '
}

func pad(n, width int) string {
	s := strconv.Itoa(n)
	return strings.Repeat(" ", width-len(s)) + s
}

// ShownLine is one new-side line the prompt showed for a file: its text
// reduced to two hashes, and whether the diff added it.
//
// Hash is whitespace-loose, for matching a quote. Exact keeps the leading
// whitespace, for judging a suggestion: in Python, YAML or a Makefile a
// re-indented line is a different line, and a fix that only changes the
// indent is a real fix.
type ShownLine struct {
	Hash  uint64
	Exact uint64
	Added bool
}

// FileAnchors is what one file's diff showed: its new-side lines by line
// number, and the hashes of the lines it removed.
//
// Removed lines are evidence but never an anchor. A finding about deleted
// code (a dropped `defer`, a lost check) quotes the removed line, yet can
// only be posted on a line that exists in the new file.
//
// Content is every line of the full file the prompt showed, hashed, sorted
// and deduplicated for binary search. Evidence may quote it (the prompt shows
// the whole file, and a model quoting the call a bug hangs on quotes it from
// there), but like a removed line it anchors nothing: only diff lines can be
// posted on. A slice, not a map: eight bytes a line, for every file.
type FileAnchors struct {
	Shown   map[int]ShownLine
	Removed map[uint64]bool
	Content []uint64
}

// InContent reports whether the full file has a line hashing to h.
func (fa FileAnchors) InContent(h uint64) bool {
	_, found := slices.BinarySearch(fa.Content, h)
	return found
}

// AnchorIndex maps each reviewed path to what its diff showed.
//
// Hashes rather than text: it rides on the review plan across the inference
// stage, and the plan carries no file bodies and no diff. Eight bytes and a
// flag per shown line is what a finding's evidence is checked against.
type AnchorIndex map[string]FileAnchors

// BuildAnchorIndex indexes the diffs as the prompt renders them. Build it
// from the final file list, after compression and context expansion, so it
// holds exactly the lines the model saw.
func BuildAnchorIndex(files []FileReviewData) AnchorIndex {
	idx := make(AnchorIndex, len(files))
	for _, f := range files {
		fa := FileAnchors{Shown: map[int]ShownLine{}, Removed: map[uint64]bool{}}
		_, hunks := ParseHunks(f.Diff)
		for _, h := range hunks {
			n := h.NewStart
			for _, line := range h.BodyLines {
				switch {
				case newSideLine(line):
					text := line
					if text != "" {
						text = text[1:]
					}
					fa.Shown[n] = ShownLine{Hash: HashLine(text), Exact: HashExact(text), Added: strings.HasPrefix(line, "+")}
					n++
				case line[0] == '-':
					fa.Removed[HashLine(line[1:])] = true
				}
			}
		}
		if f.ContentFetched {
			for _, line := range strings.Split(f.Content, "\n") {
				fa.Content = append(fa.Content, HashLine(line))
			}
			slices.Sort(fa.Content)
			fa.Content = slices.Compact(fa.Content)
		}
		idx[f.Path] = fa
	}
	return idx
}

// WholeFile is one file shown in full, with no diff, or a window of it:
// Content holds the lines from StartLine on (0 or 1 = from line 1), so a
// chunk of lines 400-900 keeps its real line numbers.
type WholeFile struct {
	Path      string
	Content   string
	StartLine int
}

// IndexFiles is BuildAnchorIndex for files shown whole: every line is a
// shown line under its real number, as a diff's context line would be
// (Added false: nothing was added), so a quote of any line matches on the
// new side and a finding can anchor to it. Content holds the same lines'
// hashes. Nothing is removed. Windows of one path merge into one entry.
//
// Splits on "\n" like the diff path; a final newline ends the last line
// and adds none, a CR is ignored by both hashes.
func IndexFiles(files []WholeFile) AnchorIndex {
	idx := make(AnchorIndex, len(files))
	for _, f := range files {
		fa, ok := idx[f.Path]
		if !ok {
			fa = FileAnchors{Shown: map[int]ShownLine{}, Removed: map[uint64]bool{}}
		}
		lines := strings.Split(f.Content, "\n")
		if lines[len(lines)-1] == "" {
			lines = lines[:len(lines)-1]
		}
		n := max(f.StartLine, 1)
		for _, line := range lines {
			h := HashLine(line)
			fa.Shown[n] = ShownLine{Hash: h, Exact: HashExact(line)}
			fa.Content = append(fa.Content, h)
			n++
		}
		slices.Sort(fa.Content)
		fa.Content = slices.Compact(fa.Content)
		idx[f.Path] = fa
	}
	return idx
}

// contextKey files the lines the prompt showed outside any reviewed file. NUL
// cannot be in a path, so no finding names it as its file.
const contextKey = "\x00context"

// AddContextDiff indexes a diff the prompt showed as context only (the
// cumulative PR diff of an incremental review), with each line's marker taken
// off. Its lines can be quoted as evidence and nothing else: no finding is
// posted on them, and a finding still needs a diff line of its own file. On
// an incremental review the contract a push breaks may have changed in an
// earlier push, and is then shown here and nowhere else.
func (idx AnchorIndex) AddContextDiff(d string) {
	if strings.TrimSpace(d) == "" {
		return
	}
	lines := strings.Split(d, "\n")
	for i, line := range lines {
		if line != "" && strings.ContainsRune("+- ", rune(line[0])) {
			lines[i] = line[1:]
		}
	}
	idx.addContext(lines)
}

// AddContextLines indexes lines the prompt showed as context only, as they
// stand (the unchanged files' references): quotable as evidence, never an
// anchor, like AddContextDiff's.
func (idx AnchorIndex) AddContextLines(lines []string) {
	if len(lines) == 0 {
		return
	}
	idx.addContext(lines)
}

// addContext files the lines' hashes under contextKey, sorted and unique.
func (idx AnchorIndex) addContext(lines []string) {
	fa := idx[contextKey]
	for _, line := range lines {
		fa.Content = append(fa.Content, HashLine(line))
	}
	slices.Sort(fa.Content)
	fa.Content = slices.Compact(fa.Content)
	idx[contextKey] = fa
}

// HashLine is the hash a shown line and a quoted evidence line are compared
// by. Whitespace runs collapse to one space and the ends are trimmed, so a
// quote that re-indents or re-spaces the code still matches it. strings.Fields
// splits on Unicode space, NBSP included, which the diff text can carry.
func HashLine(text string) uint64 {
	h := fnv.New64a()
	_, _ = h.Write([]byte(strings.Join(strings.Fields(text), " ")))
	return h.Sum64()
}

// HashExact hashes a line as written, trailing whitespace and a CR aside:
// the indent counts. See ShownLine.
func HashExact(text string) uint64 {
	h := fnv.New64a()
	_, _ = h.Write([]byte(strings.TrimRight(text, " \t\r")))
	return h.Sum64()
}

// FilesOf is a multi-file diff as per-file entries with no content, for
// BuildAnchorIndex: each path keeps the lines its diff shows. A part with no
// parseable path is left out, since nothing could name it.
func FilesOf(d string) []FileReviewData {
	var out []FileReviewData
	for _, fd := range SplitByFile(d) {
		if path := ExtractPath(fd); path != "" {
			out = append(out, FileReviewData{Path: path, Diff: fd})
		}
	}
	return out
}

// AddedLines maps each file of a diff to the hashes of the lines it adds.
// On an incremental review the focused diff is one push; this, built from the
// cumulative PR diff, is every line the PR as a whole added, so a bug an
// earlier push introduced is never taken for an old one. Hashes only: it
// rides on the review plan, which carries no diff.
func AddedLines(d string) map[string]map[uint64]bool {
	out := map[string]map[uint64]bool{}
	for _, fd := range SplitByFile(d) {
		path := ExtractPath(fd)
		if path == "" {
			continue
		}
		set := map[uint64]bool{}
		_, hunks := ParseHunks(fd)
		for _, h := range hunks {
			for _, line := range h.BodyLines {
				if strings.HasPrefix(line, "+") {
					set[HashLine(line[1:])] = true
				}
			}
		}
		out[path] = set
	}
	return out
}
