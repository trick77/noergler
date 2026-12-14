package inference

import (
	"encoding/json"
	"fmt"
	"regexp"
	"slices"
	"strconv"
	"strings"

	"github.com/trick77/noergler/internal/diff"
	"github.com/trick77/noergler/internal/lang"
)

// DropReason says why ValidateFindings refused a finding. The values are log
// and eval-report vocabulary; do not reword them.
type DropReason string

const (
	// DropUnknownFile means the finding names a file the prompt did not show.
	DropUnknownFile DropReason = "unknown_file"
	// DropNoEvidence means no non-blank evidence line was quoted.
	DropNoEvidence DropReason = "no_evidence"
	// DropEvidenceNotFound means a quoted line is in no shown file: neither
	// the finding's own diff or full content, nor another file's. The model
	// quoted code that is not there.
	DropEvidenceNotFound DropReason = "evidence_not_found"
	// DropEvidenceOutsideDiff means every quoted line comes from the full
	// file, none from the diff: the finding is about code the PR did not
	// touch, or quoted around the change instead of at it.
	DropEvidenceOutsideDiff DropReason = "evidence_outside_diff"
	// DropAnchorMismatch means the evidence exists, but not near `line`, and
	// the first evidence line matches several shown lines, so there is no
	// single line to move the finding to.
	DropAnchorMismatch DropReason = "anchor_mismatch"
	// DropNoopSuggestion means the suggested fix is the code already there,
	// or only reorders `key: value` entries. The finding argues a change that
	// changes nothing.
	DropNoopSuggestion DropReason = "noop_suggestion"
)

// DroppedFinding is a finding ValidateFindings refused, with the reason.
type DroppedFinding struct {
	Finding ReviewFinding
	Reason  DropReason
}

// anchorSlack is how far `line` may sit from a quoted evidence line and still
// count as anchored on it. A finding about a block is anchored on its opening
// line about as often as on the line that breaks; both are honest.
const anchorSlack = 2

// ValidateFindings checks every finding against the lines the prompt showed.
//
// Blunt on purpose, like eval scoring: file, line hashes and a fixed rule
// set, never a second model. Kept findings come back in input order; a
// re-anchored one carries its corrected line.
//
//   - the file must be one the prompt showed;
//   - every non-blank evidence line must be a shown line, and at least one
//     of them a diff line of that file; a line quoted from another shown
//     file supports the finding but ties it to nothing; a comment line may
//     be quoted without its marker, and any line wrapped as a "string";
//   - an evidence line must sit within anchorSlack of `line`, else the
//     finding moves to the first evidence line when that line is unique in
//     the file, else it is dropped;
//   - a suggestion that is the code already at `line` (at `line..end_line`
//     with a valid range), or only reorders `key: value` entries there, is
//     dropped;
//   - `end_line` is kept only when it is not before `line`, the range spans
//     at most FixMaxLines and the diff shows every line of it; otherwise it
//     is cleared (RangeDropped), never the finding. A moved finding loses it.
func ValidateFindings(findings []ReviewFinding, idx diff.AnchorIndex) Validation {
	var v Validation
	for _, f := range findings {
		f.File = ShownPath(f.File, idx)
		orig := f
		var rangeWhy string
		if f.EndLine != nil {
			// Checked before validateOne, so the no-op check compares a
			// suggestion only against a range the diff bears out.
			if rangeWhy = rangeReason(idx[f.File], f.Line, *f.EndLine); rangeWhy != "" {
				f.EndLine = nil
			}
		}
		reason, line := validateOne(f, idx)
		if reason != "" {
			v.Dropped = append(v.Dropped, DroppedFinding{Finding: orig, Reason: reason})
			continue
		}
		if line != f.Line {
			v.Reanchored = append(v.Reanchored, Reanchor{File: f.File, From: f.Line, To: line})
			from := f.Line
			f.MovedFrom, f.Line = &from, line
			// The suggestion was written for the line the model cited.
			// Bitbucket's Apply replaces the line the comment sits on, so
			// keeping it would overwrite the new line with another line's
			// fix. The comment still says what is wrong. The range was
			// read from the cited line too.
			f.Suggestion = nil
			f.EndLine = nil
		} else if rangeWhy != "" {
			v.RangeDropped = append(v.RangeDropped, RangeDrop{File: f.File, Line: f.Line, EndLine: *orig.EndLine, Reason: rangeWhy})
			// The suggestion was written for line..end_line; on line
			// alone Apply would replace one line with it, even a
			// one-line suggestion.
			if *orig.EndLine > f.Line {
				f.PlainFence = true
			}
		} else if f.EndLine != nil {
			fa := idx[f.File]
			f.RangeStartAdded, f.RangeEndAdded = fa.Shown[f.Line].Added, fa.Shown[*f.EndLine].Added
			if *f.EndLine == f.Line && f.Suggestion != nil && repeatsNextLine(*f.Suggestion, fa.Shown, f.Line) {
				f.PlainFence = true
			}
		}
		v.Kept = append(v.Kept, f)
	}
	return v
}

// repeatsNextLine reports whether a multi-line suggestion with end_line ==
// line quotes the line after line. The examples teach end_line == line, so
// a model may keep it while its block in fact rewrites the next line too:
// Apply replaces line alone and the next line ends up twice.
func repeatsNextLine(suggestion string, shown map[int]diff.ShownLine, line int) bool {
	next, ok := shown[line+1]
	if !ok {
		return false
	}
	var lines []string
	for _, l := range strings.Split(suggestion, "\n") {
		if strings.TrimSpace(l) != "" {
			lines = append(lines, l)
		}
	}
	if len(lines) < 2 {
		return false
	}
	for _, l := range lines {
		if diff.HashLine(l) == next.Hash {
			return true
		}
	}
	return false
}

// rangeReason says why line..end is no range a comment can span, "" when it
// is one: not before line, at most FixMaxLines long, every line shown by the
// diff (Bitbucket anchors only diff lines; a gap between hunks breaks it).
func rangeReason(fa diff.FileAnchors, line, end int) string {
	switch {
	case end < line:
		return "end_line before line"
	case end-line+1 > FixMaxLines:
		return fmt.Sprintf("range over %d lines", FixMaxLines)
	}
	for n := line; n <= end; n++ {
		if !inDiff(fa, n) {
			return fmt.Sprintf("line %d not in the diff", n)
		}
	}
	return ""
}

// SettleVerdict sets the decision to what the PR summary's issue list
// supports, once: earlier findings still open plus this run's. The prompt
// ties the decision to the findings (request_changes needs an `issue`,
// approve_with_followups a `suggestion`), and the summary covers the whole
// PR, so the verdict never disagrees with the list under it: not "request
// changes" over "None." after a drop or a thread the author closed, not
// "approve" over an open issue the model never saw because the budget
// trimmed it. A matching verdict keeps the model's rationale; a changed one
// replaces it, since the model's argued for the other decision. The
// replacement says why, and is posted, so it is in l. A drop alone can only
// lower: it takes a finding out of the list, never puts one in. The drops
// are named as the cause only when they could have carried the model's
// verdict. earlierKnown false (the earlier findings unreadable): lowers
// only for the drops, since a list that could not be read argues for
// nothing and the prompt showed the model no earlier finding to argue from.
func SettleVerdict(s ReviewSummary, earlier, current, dropped []ReviewFinding, earlierKnown bool, l lang.Lang) ReviewSummary {
	want := VerdictOf(slices.Concat(earlier, current))
	was := verdictRank(s.VerdictDecision)
	dropsCarry := verdictRank(VerdictOf(dropped)) >= was
	if want == s.VerdictDecision {
		// The decision holds, but a rationale argued beside a dropped finding
		// that could carry it may name that finding, which is not on the PR:
		// replaced by what the list shows.
		if len(dropped) > 0 && dropsCarry && was > 0 {
			s.VerdictRationale = pluralRationale(l, demanding(slices.Concat(earlier, current), want),
				"Empfehlung: 1 offenes Finding verlangt sie.",
				"Empfehlung: %d offene Findings verlangen sie.",
				"Verdict: 1 open finding demands it.",
				"Verdict: %d open findings demand it.")
		}
		return s
	}
	if !earlierKnown && verdictRank(want) < was && !dropsCarry {
		return s
	}
	s.VerdictDecision = want
	switch {
	case verdictRank(want) == was:
		// An unknown decision ranks as approve; naming it is no change.
	case verdictRank(want) < was && dropsCarry:
		// Named are the drops that could have carried it, not every one.
		n := 0
		for _, f := range dropped {
			if verdictRank(VerdictOf([]ReviewFinding{f})) >= was {
				n++
			}
		}
		s.VerdictRationale = pluralRationale(l, n,
			"Empfehlung herabgestuft: 1 Finding zurückgehalten, dessen Beleg der Diff nicht stützt.",
			"Empfehlung herabgestuft: %d Findings zurückgehalten, deren Beleg der Diff nicht stützt.",
			"Verdict lowered: 1 finding whose evidence the diff did not bear out was withheld.",
			"Verdict lowered: %d findings whose evidence the diff did not bear out were withheld.")
	case verdictRank(want) < was:
		s.VerdictRationale = l.Pick(
			"Empfehlung herabgestuft: die offenen Findings des PR stützen sie nicht.",
			"Verdict lowered: the PR's open findings do not support it.")
	default:
		s.VerdictRationale = pluralRationale(l, demanding(slices.Concat(earlier, current), want),
			"Empfehlung angehoben: 1 offenes Finding verlangt sie.",
			"Empfehlung angehoben: %d offene Findings verlangen sie.",
			"Verdict raised: 1 open finding demands it.",
			"Verdict raised: %d open findings demand it.")
	}
	return s
}

// demanding counts the findings that demand decision, not every one: six
// suggestions beside the issue do not request changes. As VerdictOf
// reads them: an issue requests changes, any other severity (an empty one
// included) asks for follow-ups.
func demanding(findings []ReviewFinding, decision string) int {
	n := 0
	for _, f := range findings {
		if (f.Severity == "issue") == (decision == "request_changes") {
			n++
		}
	}
	return n
}

// pluralRationale picks the singular or the counted plural in l.
func pluralRationale(l lang.Lang, n int, deOne, deMany, enOne, enMany string) string {
	if n == 1 {
		return l.Pick(deOne, enOne)
	}
	return fmt.Sprintf(l.Pick(deMany, enMany), n)
}

// VerdictOf is the decision the prompt ties to findings, as SettleVerdict
// sets it from the open ones: any `issue` requests changes, only
// suggestions approve with follow-ups, none approves.
func VerdictOf(findings []ReviewFinding) string {
	supported := "approve"
	for _, f := range findings {
		if f.Severity == "issue" {
			return "request_changes"
		}
		supported = "approve_with_followups"
	}
	return supported
}

// SeverityRank orders findings for posting and for the PR summary's list:
// issues, then suggestions, then anything else.
func SeverityRank(s string) int {
	switch s {
	case "issue":
		return 0
	case "suggestion":
		return 1
	default:
		return 99
	}
}

// verdictRank orders the decisions by strictness; an unknown one ranks as
// approve, the parser's default.
func verdictRank(d string) int {
	return max(0, slices.Index(VerdictDecisions, d))
}

// Validation is ValidateFindings' verdict on one review's findings.
type Validation struct {
	Kept    []ReviewFinding
	Dropped []DroppedFinding
	// Reanchored lists the kept findings whose line was moved to their
	// evidence. Each one is a line the model got wrong.
	Reanchored []Reanchor
	// RangeDropped lists the kept findings whose end_line was cleared, and
	// why. The finding stays, on its one line.
	RangeDropped []RangeDrop
}

// RangeDrop is one end_line ValidateFindings cleared.
type RangeDrop struct {
	File          string
	Line, EndLine int
	Reason        string
}

// Reanchor is one finding moved from the line the model cited to the line
// its evidence is on.
type Reanchor struct {
	File     string
	From, To int
}

func validateOne(f ReviewFinding, idx diff.AnchorIndex) (DropReason, int) {
	fa, ok := idx[f.File]
	if !ok {
		return DropUnknownFile, 0
	}

	// anchors are the evidence lines the diff shows on its new side. A
	// quoted removed line, or a full-file line outside the diff, is valid
	// evidence, but nothing can be posted on it.
	var anchors []uint64
	touched := false
	quoted := quotedLines(f.Evidence, fa)
	for _, q := range quoted {
		switch {
		case q.where == notFound && shownElsewhere(q.text, idx):
			// A cross-file finding quotes the contract the diff changed in
			// one file beside the caller that breaks in this one. The other
			// file's line is real evidence, but neither an anchor nor a diff
			// line of this file: the in-diff rule below still wants one of
			// those. Seen in the evals: the right bug on the right line,
			// dropped for quoting the changed signature next to it.
		case q.where == notFound:
			return DropEvidenceNotFound, 0
		case q.where == onNewSide:
			anchors = append(anchors, q.hash)
			touched = true
		case q.where == onRemovedSide:
			touched = true
		}
	}
	if len(quoted) == 0 {
		return DropNoEvidence, 0
	}
	// Full-file lines alone tie the finding to nothing the diff changed, and
	// the line check below would then accept any shown line at all.
	if !touched {
		return DropEvidenceOutsideDiff, 0
	}

	line := f.Line
	switch {
	case len(anchors) == 0:
		// Only removed lines (plus, maybe, full-file ones) quoted: the anchor
		// cannot be checked against them, so it must at least be a line the
		// diff showed.
		if !inDiff(fa, line) {
			return DropAnchorMismatch, 0
		}
	default:
		n, ok := reanchor(line, anchors, fa)
		if !ok {
			return DropAnchorMismatch, 0
		}
		line = n
	}

	// Judged only where the model put it: a moved finding loses its
	// suggestion, and comparing it against the new line would compare it
	// with code it was never written for.
	end := 0
	if f.EndLine != nil {
		end = *f.EndLine
	}
	if f.Suggestion != nil && line == f.Line && isNoopSuggestion(*f.Suggestion, line, end, fa.Shown, anchors) {
		return DropNoopSuggestion, 0
	}
	return "", line
}

// reanchor is the line a finding cited at line ends up on, given the hashes
// of its evidence lines shown on the new side (at least one): line itself
// when it is shown and within anchorSlack of one, else the nearest such
// line within the slack, else the first evidence line when it is unique in
// the file. Near its evidence but on a line the diff did not show (past a
// hunk's end, or past EOF): Bitbucket refuses both anchors there, so the
// finding moves to the closest evidence line. false: no single line to move
// it to.
func reanchor(line int, anchors []uint64, fa diff.FileAnchors) (int, bool) {
	n, near := nearestAnchor(line, anchors, fa.Shown)
	if near && inDiff(fa, line) {
		return line, true
	}
	if near {
		return n, true
	}
	at := linesWithHash(anchors[0], fa.Shown)
	if len(at) != 1 {
		return 0, false
	}
	return at[0], true
}

// gutterRE is the line-number gutter NumberDiff writes, plus the diff marker
// after it, in case the model copied the whole rendered line. The removed-line
// form has a blank gutter, so it is the marker alone. ASCII digits on
// purpose: the gutter is ours, never the file's text.
var gutterRE = regexp.MustCompile(`^\s*[0-9]+ [ +]`)

// isAnnotation reports whether a quoted line is a note or an elision rather
// than code: `//` or `#` followed by a space (or alone), a `/* … */` with
// nothing after it, or an ellipsis and nothing else. Only an evidence line
// that matches nothing is tested: a real comment in the diff matches and
// counts as evidence.
//
// The shapes are narrow so code stays checked: bare `*`, `--`, `#` and `...`
// start a pointer write, a decrement, `#include`/`#[derive]` and a JS spread,
// and `/* nolint */ err = nil` carries code after its comment. Known limit,
// accepted: an invented comment line still passes, so a finding resting on a
// made-up comment plus one real diff line gets through.
func isAnnotation(quote string) bool {
	if inner, ok := unwrapQuoted(quote); ok {
		quote = inner
	}
	t := strings.TrimSpace(quote)
	switch {
	case t == "..." || t == "…":
		return true
	case t == "//" || strings.HasPrefix(t, "// "), t == "#" || strings.HasPrefix(t, "# "):
		return true
	case strings.HasPrefix(t, "/* ") || t == "/*":
		// Unclosed, or closed at the very end: no code after the comment.
		end := strings.Index(t, "*/")
		return end < 0 || end == len(t)-2
	}
	return false
}

// evidenceSource says where a quoted line was found.
type evidenceSource int

const (
	notFound      evidenceSource = iota
	onNewSide                    // an added or context line the diff showed
	onRemovedSide                // a line the diff removed
	inContentOnly                // a full-file line outside the diff
)

// matchEvidence finds a quoted line among the shown, removed or full-file
// ones, and says which. The quote as given is tried first, then with a
// copied gutter or a leading diff marker taken off: code can itself start
// with `+`, `-` or a digit, so a stripped form is only a fallback. A comment
// marker put back on comes next, and a quote unwrapped from a string literal
// comes last.
func matchEvidence(quote string, fa diff.FileAnchors) (uint64, evidenceSource) {
	_, h, where := matchEvidenceForm(quote, fa)
	return h, where
}

// matchEvidenceForm is matchEvidence, also returning the form of the quote
// that matched (gutter or marker taken off, comment marker put back on,
// unwrapped): the line as the file has it, modulo whitespace.
func matchEvidenceForm(quote string, fa diff.FileAnchors) (string, uint64, evidenceSource) {
	candidates := evidenceForms(quote)
	// Last, the quote wrapped as a string literal, `"// Deliver …"`. Seen in
	// the evals: two doc comment lines quoted that way matched nothing and
	// took a correct finding down. A line that is itself a string literal
	// matched as written above, so unwrapping only rescues one that did not.
	// No comment marker is put back on the unwrapped text: a quoted literal
	// `"retry"` would match the comment `# retry`.
	if inner, ok := unwrapQuoted(quote); ok {
		candidates = append(candidates, strippedForms(inner)...)
	}
	// Candidate first, then where it is found: the quote as written wins
	// anywhere before a stripped form is tried anywhere. Stripping first
	// would let a removed YAML line `- run: x` match the unrelated shown
	// line ` run: x`.
	for _, c := range candidates {
		h := diff.HashLine(c)
		switch {
		case len(linesWithHash(h, fa.Shown)) > 0:
			return c, h, onNewSide
		case fa.Removed[h]:
			return c, h, onRemovedSide
		case fa.InContent(h):
			return c, h, inContentOnly
		}
	}
	return "", 0, notFound
}

// quotedLine is one evidence line as matchEvidence found it. form is the
// form that matched, empty when none did.
type quotedLine struct {
	text  string
	form  string
	hash  uint64
	where evidenceSource
}

// quotedLines matches every evidence line against fa, in order, leaving out
// blank lines and the model's own notes: an annotation (isAnnotation) that
// matches nothing, an elision between quoted lines or a note like "// close
// is missing here". Seen in the evals on a correct finding; it is not code,
// so it proves nothing either way. Left out before any caller looks at a
// line found nowhere: a note that happens to read like a comment in another
// file is still a note. What a line found nowhere costs is the caller's.
func quotedLines(evidence []string, fa diff.FileAnchors) []quotedLine {
	var out []quotedLine
	for _, e := range evidence {
		if strings.TrimSpace(e) == "" {
			continue
		}
		form, h, where := matchEvidenceForm(e, fa)
		if where == notFound && isAnnotation(e) {
			continue
		}
		out = append(out, quotedLine{text: e, form: form, hash: h, where: where})
	}
	return out
}

// evidenceForms is strippedForms, then the quote with a comment marker put
// back on.
func evidenceForms(quote string) []string {
	candidates := strippedForms(quote)
	// Last, the quote as a comment line copied without its marker. Seen in
	// the evals: a doc comment line quoted minus its `//` matched nothing and
	// took a correct finding down. The index holds hashes, not text, so the
	// marker is put back on and the result must be a whole shown line.
	if t := strings.TrimSpace(quote); t != "" {
		for _, m := range commentMarkers {
			candidates = append(candidates, m+t)
		}
	}
	return candidates
}

// strippedForms is a quote as written, then with a copied gutter or diff
// marker taken off.
func strippedForms(quote string) []string {
	candidates := []string{quote}
	if loc := gutterRE.FindStringIndex(quote); loc != nil {
		candidates = append(candidates, quote[loc[1]:])
	}
	if t := strings.TrimLeft(quote, " \t"); strings.HasPrefix(t, "+") || strings.HasPrefix(t, "-") {
		candidates = append(candidates, t[1:])
	}
	return candidates
}

// unwrapQuoted takes a quote out of the double quotes the model wrapped it
// in, undoing the escapes inside (`\"`, `\t`) as JSON, else as Go, else
// keeping the inside as it is. Not wrapped, or empty inside: false.
func unwrapQuoted(quote string) (string, bool) {
	t := strings.TrimSpace(quote)
	if len(t) < 3 || t[0] != '"' || t[len(t)-1] != '"' {
		return "", false
	}
	var s string
	if json.Unmarshal([]byte(t), &s) != nil {
		var err error
		if s, err = strconv.Unquote(t); err != nil {
			s = t[1 : len(t)-1]
		}
	}
	return s, strings.TrimSpace(s) != ""
}

// commentMarkers are the line-comment openers a quote may have lost. Every
// one but `//` carries its space: `*cfg = x`, `#include` and `--count` are
// code, and without the space a quoted `cfg = x` would match the pointer
// write. HashLine collapses the space run, so `//  text` matches too.
//
// Known limit, accepted: commented-out code quoted as live code passes
// (`// return nil` shown, `return nil` quoted), and so does the tail of a
// Markdown bullet or heading. The text is in the file either way; what is
// refused is a line that is nowhere.
var commentMarkers = []string{"// ", "//", "/// ", "# ", "* ", "-- "}

// shownElsewhere reports whether a quoted line is in any indexed file or in
// the context diff. Asked only once the finding's own file has no such line,
// so a hit is another file's.
func shownElsewhere(quote string, idx diff.AnchorIndex) bool {
	for _, fa := range idx {
		if _, where := matchEvidence(quote, fa); where != notFound {
			return true
		}
	}
	return false
}

// nearestAnchor is the shown line within anchorSlack of line that carries an
// evidence hash, closest first, the lower line on a tie.
func nearestAnchor(line int, hashes []uint64, shown map[int]diff.ShownLine) (int, bool) {
	for d := 0; d <= anchorSlack; d++ {
		for _, n := range []int{line - d, line + d} {
			if s, ok := shown[n]; ok && slices.Contains(hashes, s.Hash) {
				return n, true
			}
		}
	}
	return 0, false
}

func linesWithHash(h uint64, shown map[int]diff.ShownLine) []int {
	var at []int
	for n, s := range shown {
		if s.Hash == h {
			at = append(at, n)
		}
	}
	return at
}

// keyValueRE is one comma-terminated `key: value` entry of an object, map,
// dict or struct literal, whose order does not change what the code does.
// The trailing comma is what makes it an entry: a Python annotated
// assignment, a dataclass field or a CSS declaration also reads `key: value`,
// and in each of those order matters. A value is required and `:=` is
// excluded. `[\pL\pN_.$-]`, not `\w`: RE2's `\w` is ASCII. Group 1 is the key.
var keyValueRE = regexp.MustCompile(`^['"]?([\pL\pN_.$-]+)['"]?[ \t]*:[ \t]*[^=\s].*,$`)

// isNoopSuggestion reports whether applying the suggestion at line would
// leave the code as it is: the same lines in the same order, or the same
// lines where every one that moved is a literal entry with its own key.
// Reordering statements can be a real fix, so a moved statement keeps the
// finding.
//
// Only lines the diff showed can be compared. If any line the suggestion
// would replace was not shown, the suggestion is not judged. Nor is one that
// stops short of an evidence line right after the lines it replaces: the
// finding quoted that line, so the suggestion deletes it.
//
// end > 0 is a validated end_line: the suggestion replaces exactly
// line..end, so it is compared against those lines and no others.
func isNoopSuggestion(suggestion string, line, end int, shown map[int]diff.ShownLine, evidence []uint64) bool {
	var sug []string
	for _, l := range strings.Split(suggestion, "\n") {
		if strings.TrimSpace(l) != "" {
			sug = append(sug, l)
		}
	}
	if len(sug) == 0 {
		return false
	}
	// The existing lines the suggestion would replace, skipping blank ones
	// the way the suggestion's blank lines were skipped. Compared by Exact,
	// not Hash: a suggestion that only re-indents a line changes the code in
	// Python or YAML, so it is never a no-op. A model that re-indents a
	// genuine no-op keeps its finding; that is the cheaper mistake.
	blank := diff.HashLine("")
	var have []uint64
	if end > 0 {
		for n := line; n <= end; n++ {
			s, ok := shown[n]
			if !ok {
				return false
			}
			if s.Hash != blank {
				have = append(have, s.Exact)
			}
		}
		if len(have) != len(sug) {
			return false
		}
	} else {
		n := line
		for ; len(have) < len(sug); n++ {
			s, ok := shown[n]
			if !ok {
				return false
			}
			if s.Hash != blank {
				have = append(have, s.Exact)
			}
		}
		if next, ok := shown[n]; ok && slices.Contains(evidence, next.Hash) {
			return false
		}
	}

	counts := map[uint64]int{}
	for _, h := range have {
		counts[h]++
	}
	movedKeys := map[string]bool{}
	for i, l := range sug {
		h := diff.HashExact(l)
		if counts[h] == 0 {
			return false
		}
		counts[h]--
		if h == have[i] {
			continue
		}
		m := keyValueRE.FindStringSubmatch(strings.TrimSpace(l))
		if m == nil || movedKeys[m[1]] {
			return false
		}
		movedKeys[m[1]] = true
	}
	return true
}

// ShownPath resolves a git diff path (a/x, b/x) to the shown file x, so the
// poster sends File verbatim. An exact match wins, so a real top-level a/ or
// b/ directory keeps its name. Dedupe resolves stored paths the same way:
// rows written before this kept the model's prefix.
func ShownPath(p string, idx diff.AnchorIndex) string {
	if _, ok := idx[p]; ok {
		return p
	}
	if s := StripSidePrefix(p); s != p {
		if _, ok := idx[s]; ok {
			return s
		}
	}
	return p
}

// StripSidePrefix drops a git diff side prefix (a/ or b/), if any.
func StripSidePrefix(p string) string {
	if strings.HasPrefix(p, "a/") || strings.HasPrefix(p, "b/") {
		return p[2:]
	}
	return p
}
