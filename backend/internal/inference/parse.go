package inference

import (
	"bytes"
	"encoding/json"
	"errors"
	"log/slog"
	"math"
	"regexp"
	"slices"
	"strconv"
	"strings"

	"github.com/trick77/noergler/internal/lang"
)

// VerdictDecisions is the accepted verdict enum. Anything else is dropped.
var VerdictDecisions = []string{"approve", "approve_with_followups", "request_changes"}

// The kinds of defect a finding names: the review prompt's four remit
// items, security split out from bugs so the summary can count it.
const (
	CategoryBug           = "bug"
	CategorySecurity      = "security"
	CategorySecret        = "secret"
	CategoryGuideline     = "guideline"
	CategoryContradiction = "contradiction"
)

// Categories is every category, the schema's enum.
var Categories = []string{CategoryBug, CategorySecurity, CategorySecret, CategoryGuideline, CategoryContradiction}

// IsSecurityCategory reports whether a category is one the summary counts
// as security-relevant.
func IsSecurityCategory(c string) bool { return c == CategorySecurity || c == CategorySecret }

// ReviewSummary is the non-finding half of a review response.
//
// Every field is populated on every review: sentinel strings carry the
// "nothing to report" case rather than empty values, so the posted comment can
// render a stable section list.
//
// VerdictDecision defaults to "approve", not empty, and keeps that default
// when the model returns an unrecognised decision or nothing at all. Build a
// summary with NewReviewSummary, never a bare struct literal, or an
// unparseable response silently reports "request_changes"-shaped emptiness
// instead of the approval default.
type ReviewSummary struct {
	// Overview is the whole PR; LatestPush is what the latest push alone
	// changed, empty on a full review. Two slots, so the scope of each is
	// the schema's, not the model's choice.
	Overview            string
	LatestPush          string
	Strengths           []string
	SecurityPerformance string
	TestCoverage        string
	VerdictDecision     string
	VerdictRationale    string
}

// DefaultVerdictDecision is the value a summary carries until the model
// supplies a recognised one.
const DefaultVerdictDecision = "approve"

// NewReviewSummary returns a summary with the documented field defaults.
func NewReviewSummary() ReviewSummary {
	return ReviewSummary{VerdictDecision: DefaultVerdictDecision}
}

// ComplianceRequirement is one acceptance-criteria check. Requirement and Met
// must be present and correctly typed or the item is skipped. File and Quote
// are the line the model says shows the requirement met, unchecked:
// ConfirmCompliance decides which stand.
type ComplianceRequirement struct {
	Requirement string `json:"requirement"`
	Met         bool   `json:"met"`
	File        string `json:"file,omitempty"`
	Quote       string `json:"quote,omitempty"`
}

// ParsedReview is the result of parsing a model review response.
//
// ComplianceRequirements is nil when the response could not be parsed at all,
// which is distinct from an empty slice meaning the model legitimately returned
// none. The timeout and 413 paths also emit the nil sentinel, so ParseFailed is
// what identifies a refusal or unparseable output specifically.
type ParsedReview struct {
	Findings []ReviewFinding
	// Fixed are the earlier findings the model says the focused diff fixes,
	// unchecked: ValidateFixed decides which stand.
	Fixed []FixedClaim
	// PreExisting are bugs in code the PR did not change, unchecked:
	// ValidatePreExisting decides which stand. Never posted.
	PreExisting []PreExistingBug
	// Focus is where the model says a person should read first, unchecked:
	// ValidateFocus decides which stand.
	Focus []FocusItem
	// Visual is what the model said per screenshot id, unchecked: the
	// caller maps ids to the pairs it sent and drops the rest.
	Visual                 []VisualChange
	ComplianceRequirements []ComplianceRequirement
	Summary                ReviewSummary
	ParseFailed            bool
	// Diagnostics are the operator-facing lines the parser produced. ParseReview
	// stays a pure function, so it returns them instead and the caller, which
	// holds the request context, emits them bound to team and pr_tag.
	Diagnostics []ParseDiagnostic
}

// ParseDiagnostic is one operator-facing line the parser produced.
type ParseDiagnostic struct {
	Level   slog.Level
	Message string
	// Args are the line's key-value pairs, as slog takes them.
	Args []any
}

// warn and info append a diagnostic at the level the event is alerted on.
func (p *ParsedReview) warn(msg string, args ...any) {
	p.Diagnostics = append(p.Diagnostics, ParseDiagnostic{Level: slog.LevelWarn, Message: msg, Args: args})
}

func (p *ParsedReview) info(msg string, args ...any) {
	p.Diagnostics = append(p.Diagnostics, ParseDiagnostic{Level: slog.LevelInfo, Message: msg, Args: args})
}

// parseErrorDiagnostic splits a decode failure in two: malformed JSON reports
// the content prefix, while a well-formed non-object (an array, a scalar, or
// null) reports only that it is not an object.
func parseErrorDiagnostic(err error, content string) ParseDiagnostic {
	var syntax *json.SyntaxError
	if errors.As(err, &syntax) {
		return ParseDiagnostic{
			Level:   slog.LevelError,
			Message: "failed to parse review response as JSON",
			Args:    []any{"item", lang.TruncateRunes(content, 200)},
		}
	}
	return ParseDiagnostic{Level: slog.LevelError, Message: "review response is not a JSON object"}
}

// decodesAs reports whether raw is present and holds a value of dst's type.
//
// It is a type check, which json.Unmarshal alone is not: a missing key
// yields a nil RawMessage and an explicit null both decode as a silent no-op,
// leaving the zero value in place, so `{"met": null}` would read as a real
// "not met" rather than a malformed item.
func decodesAs(raw json.RawMessage, dst any) bool {
	if len(raw) == 0 || isJSONNull(raw) {
		return false
	}
	return json.Unmarshal(raw, dst) == nil
}

// Severities are the only values a finding may carry. The JSON schema already
// constrains them; this is the belt-and-braces check, so downstream stats and
// label rendering can trust the value even if the model regresses past the
// enum.
var Severities = []string{"issue", "suggestion"}

// ReviewFinding is one finding from the model. File, Line, Severity and
// Comment are required; a finding missing any
// of them, or carrying an unknown severity, is skipped rather than failing the
// batch.
type ReviewFinding struct {
	File     string
	Line     int
	Severity string
	Comment  string

	// Confidence, Headline and Suggestion are optional. Nil means absent,
	// which is distinct from an empty value.
	Confidence *int
	Headline   *string
	Suggestion *string

	// EndLine is the last new-side line the finding's code spans, nil for
	// one line. Missing, null or unparsable reads as nil, never a drop;
	// ValidateFindings clears a range the diff does not bear out.
	EndLine *int
	// RangeStartAdded and RangeEndAdded say whether Line and EndLine are
	// added lines (else context), kept by ValidateFindings with a valid
	// range: each end of a range anchor carries its own line type.
	RangeStartAdded bool `json:"-"`
	RangeEndAdded   bool `json:"-"`

	// PlainFence forbids the suggestion fence: the suggestion was written
	// for a range the comment does not span (cleared, refused or ignored),
	// so Apply would replace other lines than it was written for. Set by
	// validation and the post, never parsed.
	PlainFence bool `json:"-"`

	// Evidence is the diff lines the finding rests on, copied verbatim.
	// Nil when absent; ValidateFindings drops such a finding, the parser
	// does not, so the drop is logged with its reason like every other.
	Evidence []string

	// BlockingRule is the id (B<n>) of the blocking rule the model says the
	// finding violates, nil when none. A claim only: CheckBlocking decides.
	BlockingRule *string

	// Category is the kind of defect (Category*), nil when the model named
	// none or an unknown one: the finding stands either way.
	Category *string

	// Blocking is what code made of BlockingRule ("" when the model named
	// none), BlockingText the rule's text when its id was known: for the
	// inline comment, the summary and the findings row. Set by the review
	// (or read back from the row), never parsed.
	Blocking     BlockingOutcome `json:"-"`
	BlockingText string          `json:"-"`

	// MovedFrom is the line the model cited when ValidateFindings moved the
	// finding to its evidence; nil = not moved (a pointer: the model can
	// cite line 0). Set by validation, never parsed or serialized, so it
	// travels with the finding through dedupe, the cap and the post.
	MovedFrom *int `json:"-"`
}

// parseFinding validates one finding, reporting whether it survives.
//
// The wire contract coerces leniently: a numeric string becomes an int
// ("1" -> 1), while a float with a fractional part is refused. The first is a
// model quirk worth tolerating, the second would silently move a finding to
// the wrong line.
func parseFinding(raw json.RawMessage) (ReviewFinding, bool) {
	var probe struct {
		File     *string          `json:"file"`
		Line     *json.RawMessage `json:"line"`
		EndLine  *json.RawMessage `json:"end_line"`
		Severity *string          `json:"severity"`
		Comment  *string          `json:"comment"`
		// Confidence goes through coerceInt too: it is a REQUIRED field in the
		// response schema, so a model emitting it as 95.0 would otherwise drop
		// every finding in the batch and report a silent empty review.
		Confidence *json.RawMessage `json:"confidence"`
		Headline   *string          `json:"headline"`
		Suggestion *string          `json:"suggestion"`
		Evidence   *json.RawMessage `json:"evidence"`
		// BlockingRule: anything but a string reads as no claim; the
		// finding stands either way.
		BlockingRule json.RawMessage `json:"blocking_rule"`
		// Category: an unknown value reads as none; the finding stands.
		Category json.RawMessage `json:"category"`
	}
	if json.Unmarshal(raw, &probe) != nil {
		return ReviewFinding{}, false
	}
	if probe.File == nil || probe.Severity == nil || probe.Comment == nil || probe.Line == nil {
		return ReviewFinding{}, false
	}
	if !validSeverity(*probe.Severity) {
		return ReviewFinding{}, false
	}
	line, ok := coerceInt(*probe.Line)
	if !ok {
		return ReviewFinding{}, false
	}
	out := ReviewFinding{
		File:       *probe.File,
		Line:       line,
		Severity:   *probe.Severity,
		Comment:    *probe.Comment,
		Headline:   probe.Headline,
		Suggestion: probe.Suggestion,
	}
	if probe.EndLine != nil {
		if n, ok := coerceInt(*probe.EndLine); ok {
			out.EndLine = &n
		}
	}
	if probe.Evidence != nil {
		out.Evidence = coerceEvidence(*probe.Evidence)
	}
	var rule string
	if json.Unmarshal(probe.BlockingRule, &rule) == nil && strings.TrimSpace(rule) != "" {
		out.BlockingRule = &rule
	}
	var category string
	if json.Unmarshal(probe.Category, &category) == nil && slices.Contains(Categories, category) {
		out.Category = &category
	}
	// confidence is optional, so an explicit null is absent rather than
	// invalid. Any other unusable value drops the finding.
	if probe.Confidence != nil && !isJSONNull(*probe.Confidence) {
		n, ok := coerceInt(*probe.Confidence)
		if !ok {
			return ReviewFinding{}, false
		}
		out.Confidence = &n
	}
	return out, true
}

// coerceEvidence reads the evidence array, one line per element. An element
// holding several lines, or a single string instead of an array, is split:
// a model that quotes three lines as one string still quoted them, and
// hashed whole they would match no line at all. Anything else is absent,
// and ValidateFindings drops it.
func coerceEvidence(raw json.RawMessage) []string {
	var items []string
	if json.Unmarshal(raw, &items) != nil || items == nil {
		var s string
		if json.Unmarshal(raw, &s) != nil {
			return nil
		}
		items = []string{s}
	}
	var lines []string
	for _, it := range items {
		lines = append(lines, strings.Split(it, "\n")...)
	}
	return lines
}

// isJSONNull reports whether raw is the JSON literal null. Needed because Go
// unmarshals null into most types without error, leaving the zero value, so a
// null would read as a real 0 rather than a malformed field.
func isJSONNull(raw json.RawMessage) bool {
	return string(bytes.TrimSpace(raw)) == "null"
}

func validSeverity(s string) bool { return slices.Contains(Severities, s) }

// coerceInt accepts an integer, a string holding one, or a float equal to its
// own truncation. The wire contract coerces leniently: 95.0 -> 95, "95" -> 95;
// 95.5 is refused, because silently truncating it would move a finding to the
// wrong line.
func coerceInt(raw json.RawMessage) (int, bool) {
	// null unmarshals into an int without error, leaving 0, but a required
	// field holding null is invalid, not 0. Same trap as the map case.
	if isJSONNull(raw) {
		return 0, false
	}
	// The wire contract coerces a bool too: true -> 1, false -> 0.
	var b bool
	if json.Unmarshal(raw, &b) == nil {
		if b {
			return 1, true
		}
		return 0, true
	}
	var n int
	if json.Unmarshal(raw, &n) == nil {
		return n, true
	}
	var f float64
	if json.Unmarshal(raw, &f) == nil {
		if trunc := math.Trunc(f); trunc == f {
			return int(trunc), true
		}
		return 0, false
	}
	var s string
	if json.Unmarshal(raw, &s) == nil {
		if n, err := strconv.Atoi(strings.TrimSpace(s)); err == nil {
			return n, true
		}
	}
	return 0, false
}

// stripFence removes a leading ``` line and, when the final line is exactly a
// fence, that too. The opening line is dropped unconditionally (including its
// info string), the closing one only when it is exactly "```" after trimming.
func stripFence(content string) string {
	if !strings.HasPrefix(content, "```") {
		return content
	}
	lines := splitLines(content)
	if len(lines) > 0 {
		lines = lines[1:]
	}
	if len(lines) > 0 && strings.TrimSpace(lines[len(lines)-1]) == "```" {
		lines = lines[:len(lines)-1]
	}
	return strings.Join(lines, "\n")
}

// ParseReview parses a model review response.
func ParseReview(content string) ParsedReview {
	content = stripFence(strings.TrimSpace(content))

	var raw map[string]json.RawMessage
	// A JSON array or scalar fails to unmarshal into a map. `null` does NOT:
	// Go accepts it and leaves the map nil, so without the nil check a bare
	// null would parse as an empty review instead of a parse failure.
	if err := json.Unmarshal([]byte(content), &raw); err != nil || raw == nil {
		// The summary still carries the default verdict.
		return ParsedReview{
			Summary:     NewReviewSummary(),
			ParseFailed: true,
			Diagnostics: []ParseDiagnostic{parseErrorDiagnostic(err, content)},
		}
	}

	out := ParsedReview{
		ComplianceRequirements: []ComplianceRequirement{},
		Summary:                NewReviewSummary(),
	}

	for _, item := range out.listItems(raw, "compliance_requirements") {
		// requirement must be a string and met a bool: this is a TYPE
		// check, so a present key holding null fails it. Probing for
		// presence alone is not enough, because encoding/json decodes a
		// null into a string or bool field without error, turning {"met":
		// null} into a silent "not met" and {"requirement": null} into the
		// "???" placeholder the summary renders.
		var probe map[string]json.RawMessage
		var reqStr string
		var metBool bool
		if json.Unmarshal(item, &probe) != nil || !decodesAs(probe["requirement"], &reqStr) || !decodesAs(probe["met"], &metBool) {
			out.warn("skipping malformed entry", "field", "compliance_requirements", "item", string(item))
			continue
		}
		// file and quote are nullable: absent or null reads as none, which
		// ConfirmCompliance then refuses like any other unproven line.
		var file, quote string
		decodesAs(probe["file"], &file)
		decodesAs(probe["quote"], &quote)
		out.ComplianceRequirements = append(out.ComplianceRequirements,
			ComplianceRequirement{Requirement: reqStr, Met: metBool, File: file, Quote: quote})
	}

	out.Summary.Overview = strings.TrimSpace(decodeString(raw["overview"]))
	// A blank overview parses fine but means the model returned no summary at
	// all, which the operator should see.
	if out.Summary.Overview == "" {
		out.warn("overview empty after parse")
	}
	out.Summary.LatestPush = strings.TrimSpace(decodeString(raw["latest_push"]))
	out.Summary.SecurityPerformance = strings.TrimSpace(decodeString(raw["security_performance"]))
	out.Summary.TestCoverage = strings.TrimSpace(decodeString(raw["test_coverage"]))

	// Non-string and blank entries are dropped; the rest keep their original
	// spacing, because the blank test trims but the stored value does not.
	for _, item := range out.listItems(raw, "strengths") {
		var s string
		if json.Unmarshal(item, &s) != nil || strings.TrimSpace(s) == "" {
			continue
		}
		out.Summary.Strengths = append(out.Summary.Strengths, s)
	}

	if rawVerdict, ok := raw["verdict"]; ok {
		var verdict map[string]json.RawMessage
		if err := json.Unmarshal(rawVerdict, &verdict); err == nil {
			// An unrecognised decision leaves the default in place rather than
			// clearing it, and the rationale is kept either way.
			decision := decodeString(verdict["decision"])
			for _, allowed := range VerdictDecisions {
				if decision == allowed {
					out.Summary.VerdictDecision = decision
					break
				}
			}
			out.Summary.VerdictRationale = strings.TrimSpace(decodeString(verdict["rationale"]))
		}
	}

	for _, item := range out.listItems(raw, "findings") {
		f, ok := parseFinding(item)
		if !ok {
			out.warn("skipping malformed entry", "field", "findings", "item", string(item))
			continue
		}
		// A finding whose suggestion says there is nothing to do is
		// not a finding.
		if f.Suggestion != nil && IsVacuousSuggestion(*f.Suggestion) {
			out.info("dropping no-issue finding (vacuous suggestion)", "item", string(item))
			continue
		}
		out.Findings = append(out.Findings, f)
	}

	// The claim lists say when they are not an array, so a malformed claim
	// never reads as none.
	for _, item := range out.listItems(raw, "fixed") {
		c, ok := parseFixedClaim(item)
		if !ok {
			out.warn("skipping malformed entry", "field", "fixed", "item", string(item))
			continue
		}
		out.Fixed = append(out.Fixed, c)
	}

	for _, item := range out.listItems(raw, "review_focus") {
		f, ok := parseFocus(item)
		if !ok {
			out.warn("skipping malformed entry", "field", "review_focus", "item", lang.TruncateRunes(string(item), 200))
			continue
		}
		out.Focus = append(out.Focus, f)
	}

	for _, item := range out.listItems(raw, "pre_existing") {
		b, ok := parsePreExisting(item)
		if !ok {
			out.warn("skipping malformed entry", "field", "pre_existing", "item", lang.TruncateRunes(string(item), 200))
			continue
		}
		out.PreExisting = append(out.PreExisting, b)
	}

	// One entry is one change, with every screenshot that shows it; each id
	// gets the same sentence, so the summary folds them into one line (user,
	// 2026-11-02). An entry without a string id or with a blank change says
	// nothing about any screenshot and is dropped. Item by item: one
	// malformed entry must not take the good ones with it.
	for _, item := range out.listItems(raw, "visual_changes") {
		var e struct {
			IDs     []json.RawMessage `json:"ids"`
			ID      json.RawMessage   `json:"id"`
			Change  string            `json:"change"`
			Visible json.RawMessage   `json:"visible"`
		}
		if json.Unmarshal(item, &e) != nil {
			out.warn("skipping malformed entry", "field", "visual_changes", "item", lang.TruncateRunes(string(item), 200))
			continue
		}
		change := strings.TrimSpace(e.Change)
		if change == "" {
			out.warn("skipping empty visual_changes entry")
			continue
		}
		// The one-id shape from before ids: a provider that does not enforce
		// the schema, or a model on habit, still gets its line.
		if len(e.IDs) == 0 && len(e.ID) > 0 {
			e.IDs = []json.RawMessage{e.ID}
		}
		// Id by id, like the items: a blank or non-string id costs that id
		// alone, never the screenshots beside it. A repeat in the same item
		// is the same answer, not a second one.
		var ids []string
		for _, rawID := range e.IDs {
			id := strings.TrimSpace(decodeString(rawID))
			switch {
			case id == "":
				out.warn("skipping blank or non-string visual_changes id", "item", lang.TruncateRunes(string(rawID), 50))
			case !slices.Contains(ids, id):
				ids = append(ids, id)
			}
		}
		if len(ids) == 0 {
			out.warn("skipping visual_changes entry without ids")
			continue
		}
		// Only a literal false hides the line: anything else the
		// model put there shows it.
		invisible := string(e.Visible) == "false"
		for _, id := range ids {
			out.Visual = append(out.Visual, VisualChange{ID: id, Change: change, Invisible: invisible})
		}
	}

	return out
}

// listItems is one list field of the response, item by item. A missing key
// and null (how models often spell an empty list) are no items. Anything
// else that is not an array is no items either, and said: a dropped list
// changes what is posted, so it gets its line.
func (p *ParsedReview) listItems(raw map[string]json.RawMessage, key string) []json.RawMessage {
	v, ok := raw[key]
	if !ok || isJSONNull(v) {
		return nil
	}
	var items []json.RawMessage
	if err := json.Unmarshal(v, &items); err != nil {
		p.warn("skipping malformed list", "field", key, "item", lang.TruncateRunes(string(v), 200))
		return nil
	}
	return items
}

// VisualChange is the model's line on one screenshot pair.
type VisualChange struct {
	ID     string `json:"id"`
	Change string `json:"change"`
	// Invisible: the model named no difference it could see, so the pair
	// gets no line. Decoded from `visible`; absent reads as visible, so a
	// model that leaves it out loses no line.
	Invisible bool `json:"-"`
}

// decodeString returns raw as a string, or "" when it is absent or not a
// string: a non-string value is discarded rather than rendered.
func decodeString(raw json.RawMessage) string {
	if len(raw) == 0 {
		return ""
	}
	var s string
	if json.Unmarshal(raw, &s) != nil {
		return ""
	}
	return s
}

// vacuousSuggestionPatterns drop findings whose suggestion says there is
// nothing to do.
//
// RE2's \b and \s are ASCII, but these patterns must treat whitespace and
// word characters as Unicode, and they need it in BOTH directions:
//   - "no fix needed" written with non-breaking spaces must match;
//     plain RE2 \s would not see them.
//   - "üno fix needed" must NOT match: ü is a word character, so there
//     is no word boundary there; plain RE2 \b would match.
//
// So \s becomes [\s\p{Zs}] and \b is spelled out against the Unicode word set.
var vacuousSuggestionPatterns = []*regexp.Regexp{
	regexp.MustCompile(`(?i)` + wordStart + `no` + uniSpace + `+fix(es)?` + uniSpace + `+(needed|required)` + wordEnd),
	regexp.MustCompile(`(?i)` + wordStart + `no` + uniSpace + `+changes?` + uniSpace + `+(needed|required)` + wordEnd),
	regexp.MustCompile(`(?i)` + wordStart + `nothing` + uniSpace + `+to` + uniSpace + `+(fix|change)` + wordEnd),
	regexp.MustCompile(`(?i)` + wordStart + `code` + uniSpace + `+is` + uniSpace + `+(actually` + uniSpace + `+)?correct` + wordEnd),
	regexp.MustCompile(`(?i)` + wordStart + `this` + uniSpace + `+is` + uniSpace + `+correct` + wordEnd),
	regexp.MustCompile(`(?i)^n/?a$`),
}

const (
	// uniSpace matches Unicode whitespace, including non-breaking and other
	// Unicode spaces that RE2's ASCII \s misses.
	uniSpace = `[\s\p{Zs}]`
	// wordStart and wordEnd stand in for a Unicode-aware \b.
	wordStart = `(?:^|[^\pL\pN_])`
	wordEnd   = `(?:$|[^\pL\pN_])`
)

// maxVacuousSuggestionLen bounds what is considered vacuous: a long suggestion
// containing one of these phrases is still a real suggestion.
const maxVacuousSuggestionLen = 120

// IsVacuousSuggestion reports whether a suggestion says there is nothing to do.
func IsVacuousSuggestion(suggestion string) bool {
	stripped := strings.TrimSpace(suggestion)
	if stripped == "" {
		return false
	}
	// Measured in characters, not bytes.
	if len([]rune(stripped)) > maxVacuousSuggestionLen {
		return false
	}
	for _, p := range vacuousSuggestionPatterns {
		if p.MatchString(stripped) {
			return true
		}
	}
	return false
}

// ParseMentionEnvelope is the one parse of a mention.txt envelope: the
// answer rendered as markdown, falling back to the raw content when parsing
// fails (a model that disregards the envelope still produces a usable
// reply), and `apply`, true only for a literal JSON true (a model without
// the field, or off the envelope, applies nothing), so the two never read
// one response two ways.
func ParseMentionEnvelope(content string) (answer string, apply bool) {
	text := strings.TrimSpace(content)
	if text == "" {
		return "", false
	}
	stripped := text
	if strings.HasPrefix(stripped, "```") {
		stripped = strings.TrimSpace(stripFence(stripped))
	}

	var raw map[string]json.RawMessage
	// As in ParseReview, `null` unmarshals into a nil map rather than failing.
	if err := json.Unmarshal([]byte(stripped), &raw); err != nil || raw == nil {
		return text, false
	}
	apply = string(raw["apply"]) == "true"
	rawAnswer, ok := raw["answer"]
	if !ok {
		return text, apply
	}
	if json.Unmarshal(rawAnswer, &answer) != nil {
		return text, apply
	}
	answer = strings.TrimSpace(answer)

	var refLines []string
	if rawRefs, ok := raw["refs"]; ok {
		var items []json.RawMessage
		if json.Unmarshal(rawRefs, &items) == nil {
			for _, item := range items {
				var ref struct {
					File string           `json:"file"`
					Line *json.RawMessage `json:"line"`
				}
				if json.Unmarshal(item, &ref) != nil || ref.File == "" {
					continue
				}
				// A line is rendered only when it is an integer: a float or a
				// string is rejected. A bool would be accepted as an integer
				// line by the wire contract but not by json.Unmarshal into
				// int; a bool line is vanishingly unlikely and renders
				// without it.
				if ref.Line != nil {
					var line int
					if json.Unmarshal(*ref.Line, &line) == nil {
						refLines = append(refLines, "- `"+ref.File+"`:"+strconv.Itoa(line))
						continue
					}
				}
				refLines = append(refLines, "- `"+ref.File+"`")
			}
		}
	}
	if len(refLines) > 0 {
		answer = answer + "\n\n**References:**\n" + strings.Join(refLines, "\n")
	}
	return answer, apply
}
