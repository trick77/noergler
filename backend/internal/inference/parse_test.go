package inference

import (
	"strings"
	"testing"
)

// The review-response parse is pinned: these are the shapes the model emits.
func TestParseReviewIsPinned(t *testing.T) {
	cases := []struct {
		name        string
		content     string
		wantFailed  bool
		wantReqsNil bool
		wantReqs    int
		overview    string
		decision    string
		rationale   string
	}{
		{name: "plain object", content: `{"overview": "ok"}`, overview: "ok", decision: "approve"},
		{name: "fenced json", content: "```json\n{\"overview\": \"ok\"}\n```", overview: "ok", decision: "approve"},

		// Unparseable: requirements are nil, not empty, and the verdict keeps
		// its default.
		{name: "empty", content: "", wantFailed: true, wantReqsNil: true, decision: "approve"},
		{name: "json array", content: `[1, 2, 3]`, wantFailed: true, wantReqsNil: true, decision: "approve"},

		{name: "compliance missing met", content: `{"compliance_requirements": [{"requirement": "r"}]}`, wantReqs: 0, decision: "approve"},

		// An unrecognised decision keeps the default and the rationale.
		{name: "verdict bad decision", content: `{"verdict": {"decision": "nope", "rationale": "why"}}`, decision: "approve", rationale: "why"},
		{name: "verdict request_changes", content: `{"verdict": {"decision": "request_changes"}}`, decision: "request_changes"},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			got := ParseReview(tc.content)

			if got.ParseFailed != tc.wantFailed {
				t.Errorf("ParseFailed = %v, want %v", got.ParseFailed, tc.wantFailed)
			}
			if tc.wantReqsNil {
				if got.ComplianceRequirements != nil {
					t.Errorf("ComplianceRequirements = %v, want nil sentinel", got.ComplianceRequirements)
				}
			} else {
				if got.ComplianceRequirements == nil {
					t.Fatal("ComplianceRequirements is nil, want non-nil")
				}
				if len(got.ComplianceRequirements) != tc.wantReqs {
					t.Errorf("got %d requirements, want %d", len(got.ComplianceRequirements), tc.wantReqs)
				}
			}
			if got.Summary.Overview != tc.overview {
				t.Errorf("Overview = %q, want %q", got.Summary.Overview, tc.overview)
			}
			if got.Summary.VerdictDecision != tc.decision {
				t.Errorf("VerdictDecision = %q, want %q", got.Summary.VerdictDecision, tc.decision)
			}
			if got.Summary.VerdictRationale != tc.rationale {
				t.Errorf("VerdictRationale = %q, want %q", got.Summary.VerdictRationale, tc.rationale)
			}
		})
	}
}

// The nil sentinel and ParseFailed carry different information: timeout and
// 413 paths also emit the sentinel, so only the flag identifies a refusal.
func TestNilRequirementsDistinctFromEmpty(t *testing.T) {
	empty := ParseReview(`{"compliance_requirements": []}`)
	if empty.ComplianceRequirements == nil {
		t.Error("an explicit empty list must not become the nil sentinel")
	}
	if empty.ParseFailed {
		t.Error("an empty list is a successful parse")
	}

	failed := ParseReview("not json")
	if failed.ComplianceRequirements != nil {
		t.Error("an unparseable response must yield the nil sentinel")
	}
	if !failed.ParseFailed {
		t.Error("an unparseable response must set ParseFailed")
	}
}

// The latest push has its own slot beside the PR's overview; null (a full
// review) is no push.
func TestParseLatestPush(t *testing.T) {
	got := ParseReview(`{"overview": "Adds retries.", "latest_push": " Fixes a typo. "}`)
	if got.Summary.Overview != "Adds retries." || got.Summary.LatestPush != "Fixes a typo." {
		t.Errorf("summary = %+v", got.Summary)
	}
	if got := ParseReview(`{"overview": "Adds retries.", "latest_push": null}`); got.Summary.LatestPush != "" {
		t.Errorf("null latest_push = %q, want empty", got.Summary.LatestPush)
	}
}

// end_line coerces like line; unusable is nil and never drops the finding.
func TestParseFindingEndLine(t *testing.T) {
	cases := []struct {
		name string
		key  string // the end_line member
		want int    // 0 = nil
	}{
		{"present", `, "end_line": 7`, 7},
		{"unparsable", `, "end_line": "seven"`, 0},
		{"fractional", `, "end_line": 7.5`, 0},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			got := ParseReview(`{"findings": [{"file": "a.py", "line": 5, "severity": "issue", "comment": "c"` + c.key + `}]}`)
			if len(got.Findings) != 1 {
				t.Fatalf("Findings = %+v, want the finding kept", got.Findings)
			}
			end := got.Findings[0].EndLine
			switch {
			case c.want == 0 && end != nil:
				t.Errorf("EndLine = %d, want nil", *end)
			case c.want != 0 && (end == nil || *end != c.want):
				t.Errorf("EndLine = %v, want %d", end, c.want)
			}
		})
	}
}

// The vacuous-suggestion rule is pinned: a change here silently changes
// which findings are dropped.
func TestIsVacuousSuggestionIsPinned(t *testing.T) {
	cases := []struct {
		in   string
		want bool
	}{
		{"No fix needed", true},
		{"The code is correct", true},
		{"n/a", true},
		{"Add a nil check", false},
		// Non-breaking spaces must match, which RE2's ASCII \s would not,
		// hence [\s\p{Zs}].
		{"no fix needed", true},
		// ü is a word character, so there is no boundary here and this must
		// NOT match. RE2's ASCII \b would have matched, hence the explicit
		// boundary.
		{"üno fix needed", false},
		// Over 120 characters is a real suggestion regardless of content.
		{strings.Repeat("x", 121) + " no fix needed", false},
	}
	for _, tc := range cases {
		if got := IsVacuousSuggestion(tc.in); got != tc.want {
			t.Errorf("IsVacuousSuggestion(%q) = %v, want %v (pinned)", tc.in, got, tc.want)
		}
	}
}

// The length bound counts characters, not bytes: a suggestion of 100 two-byte
// runes is 200 bytes, so a byte-based bound would wrongly reject it as long.
func TestVacuousLengthBoundIsRunes(t *testing.T) {
	// 100 umlauts, then the vacuous phrase: 114 runes (under the bound) but
	// 214 bytes (over it).
	s := strings.Repeat("ü", 100) + " no fix needed"
	if n := len([]rune(s)); n > maxVacuousSuggestionLen {
		t.Fatalf("fixture is %d runes, want under %d", n, maxVacuousSuggestionLen)
	}
	if len(s) <= maxVacuousSuggestionLen {
		t.Fatalf("fixture is %d bytes, want over %d", len(s), maxVacuousSuggestionLen)
	}
	// The phrase is preceded by a space, so the Unicode boundary holds and
	// this matches. A byte-based length bound would have rejected it first.
	if !IsVacuousSuggestion(s) {
		t.Error("a multi-byte suggestion under 120 runes must still be checked")
	}
}

// The mention-response parse is pinned: these are the shapes the model emits.
// None carries a literal "apply": true, so none applies anything; the
// fallback paths above all (off the envelope is never an apply).
func TestParseMentionEnvelopeIsPinned(t *testing.T) {
	cases := []struct {
		name, content, want string
	}{
		{"plain envelope", `{"answer": "hi"}`, "hi"},
		{"with refs", `{"answer": "hi", "refs": [{"file": "a.py", "line": 3}]}`, "hi\n\n**References:**\n- `a.py`:3"},
		// A non-integer line renders the file alone.
		{"ref line float", `{"answer": "hi", "refs": [{"file": "a.py", "line": 3.5}]}`, "hi\n\n**References:**\n- `a.py`"},
		// A non-string answer falls back to the raw text.
		{"answer not string", `{"answer": 42}`, `{"answer": 42}`},
		{"not json", "just text", "just text"},
		// null unmarshals into a nil map in Go rather than failing, so the
		// explicit nil check is what makes it fall back to the raw text.
		{"json null", "null", "null"},
		{"fenced", "```json\n{\"answer\": \"hi\"}\n```", "hi"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			got, apply := ParseMentionEnvelope(tc.content)
			if got != tc.want {
				t.Errorf("ParseMentionEnvelope(%q) answer = %q, want %q", tc.content, got, tc.want)
			}
			if apply {
				t.Errorf("ParseMentionEnvelope(%q) apply = true, want false", tc.content)
			}
		})
	}
}

func TestStripFence(t *testing.T) {
	cases := []struct{ name, in, want string }{
		{"unclosed", "```json\n{\"a\": 1}", `{"a": 1}`},
		// The closing fence is dropped only when the line is exactly a fence.
		{"trailing fence with text", "```json\n{\"a\": 1}\n``` trailing", "{\"a\": 1}\n``` trailing"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			if got := stripFence(tc.in); got != tc.want {
				t.Errorf("stripFence(%q) = %q, want %q", tc.in, got, tc.want)
			}
		})
	}
}
