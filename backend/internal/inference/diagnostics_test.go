package inference

import (
	"fmt"
	"strings"
	"testing"
)

// ParseReview is a pure function, so it returns its diagnostics and the
// caller emits them; these pin which line fires for which input, and at what
// level (an operator alerting on ERROR must not be paged for a dropped
// vacuous finding).
//
// The fixed strings are pinned byte for byte. The lines about one item carry
// its raw JSON bytes (`{"requirement":null}`): what they pin is that the item
// warns at all, and that its own bytes reach the line.

// diagnosticsOf renders one parse's diagnostics as "LEVEL|message key=value"
// lines.
func diagnosticsOf(content string) []string {
	var out []string
	for _, d := range ParseReview(content).Diagnostics {
		line := d.Level.String() + "|" + d.Message
		for i := 0; i+1 < len(d.Args); i += 2 {
			line += fmt.Sprintf(" %v=%v", d.Args[i], d.Args[i+1])
		}
		out = append(out, line)
	}
	return out
}

func TestParseDiagnosticsIsPinned(t *testing.T) {
	cases := []struct {
		name    string
		content string
		want    []string
	}{
		// A decode failure and a well-formed non-object are split: only
		// malformed JSON reports the content prefix, and alone: no overview
		// warning on top.
		{
			name:    "malformed json reports the prefix",
			content: "{bad",
			want:    []string{"ERROR|failed to parse review response as JSON item={bad"},
		},
		{
			name:    "array is not an object",
			content: "[1]",
			want:    []string{"ERROR|review response is not a JSON object"},
		},
		// null decodes without error into a nil map, so only the nil check
		// catches it: a bare null is not an object.
		{
			name:    "null is not an object",
			content: "null",
			want:    []string{"ERROR|review response is not a JSON object"},
		},
		{
			name:    "missing overview warns",
			content: `{}`,
			want:    []string{"WARN|overview empty after parse"},
		},
		{
			name:    "malformed compliance requirement warns per item",
			content: `{"overview":"x","compliance_requirements":[{"requirement":"r"},42]}`,
			want: []string{
				`WARN|skipping malformed entry field=compliance_requirements item={"requirement":"r"}`,
				"WARN|skipping malformed entry field=compliance_requirements item=42",
			},
		},
		// A present key holding null fails the type check. Go's
		// json.Unmarshal decodes null as a silent no-op, so a presence probe
		// would accept it and turn {"met":null} into a real "not met".
		{
			name:    "null met is malformed",
			content: `{"overview":"x","compliance_requirements":[{"requirement":"r","met":null}]}`,
			want:    []string{`WARN|skipping malformed entry field=compliance_requirements item={"requirement":"r","met":null}`},
		},
		{
			name:    "malformed finding warns",
			content: `{"overview":"x","findings":[42]}`,
			want:    []string{"WARN|skipping malformed entry field=findings item=42"},
		},
		{
			name:    "vacuous suggestion is info, not warn",
			content: `{"overview":"x","findings":[{"file":"a.py","line":1,"severity":"issue","comment":"c","suggestion":"No fix needed"}]}`,
			want: []string{
				`INFO|dropping no-issue finding (vacuous suggestion) item={"file":"a.py","line":1,"severity":"issue","comment":"c","suggestion":"No fix needed"}`,
			},
		},
		{
			name: "malformed focus, pre-existing and visual entries warn with their list",
			content: `{"overview":"x","review_focus":[1],"pre_existing":[2],"visual_changes":[3,{"ids":["S1"],"change":" "},` +
				`{"ids":[4],"change":"moved"}]}`,
			want: []string{
				"WARN|skipping malformed entry field=review_focus item=1",
				"WARN|skipping malformed entry field=pre_existing item=2",
				"WARN|skipping malformed entry field=visual_changes item=3",
				"WARN|skipping empty visual_changes entry",
				"WARN|skipping blank or non-string visual_changes id item=4",
				"WARN|skipping visual_changes entry without ids",
			},
		},
		// A good response says nothing at all: a diagnostic per review would
		// be noise in the operator's log.
		{
			name:    "a clean response is silent",
			content: `{"overview":"x","findings":[{"file":"a.py","line":1,"severity":"issue","comment":"c"}]}`,
			want:    nil,
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			got := diagnosticsOf(tc.content)
			if len(got) != len(tc.want) {
				t.Fatalf("diagnostics = %q, want %q", got, tc.want)
			}
			for i := range got {
				if got[i] != tc.want[i] {
					t.Errorf("diagnostic %d = %q, want %q", i, got[i], tc.want[i])
				}
			}
		})
	}
}

// The warning is only half of it: a nulled field must not reach the summary
// either. {"met":null} accepted as false renders a real ❌ against a
// requirement the model never judged, and {"requirement":null} renders the
// "???" placeholder.
func TestNulledComplianceFieldsAreDropped(t *testing.T) {
	for _, item := range []string{`{"requirement":null,"met":true}`, `{"requirement":"r","met":null}`} {
		got := ParseReview(`{"overview":"x","compliance_requirements":[` + item + `]}`)
		if len(got.ComplianceRequirements) != 0 {
			t.Errorf("%s: kept %+v, want it skipped", item, got.ComplianceRequirements)
		}
	}
}

// A well-formed item is still kept, including met:false, which must not be
// confused with an absent or nulled value.
func TestWellFormedComplianceRequirementsSurvive(t *testing.T) {
	got := ParseReview(`{"overview":"x","compliance_requirements":[` +
		`{"requirement":"does X","met":true},{"requirement":"does Y","met":false}]}`)

	if len(got.ComplianceRequirements) != 2 {
		t.Fatalf("kept %+v, want 2", got.ComplianceRequirements)
	}
	if got.ComplianceRequirements[0] != (ComplianceRequirement{Requirement: "does X", Met: true}) {
		t.Errorf("first = %+v", got.ComplianceRequirements[0])
	}
	if got.ComplianceRequirements[1] != (ComplianceRequirement{Requirement: "does Y", Met: false}) {
		t.Errorf("second = %+v", got.ComplianceRequirements[1])
	}
	if len(got.Diagnostics) != 0 {
		t.Errorf("well-formed items warned: %v", got.Diagnostics)
	}
}

// The quoted proof survives the parse; a null one reads as none
// (ConfirmCompliance then leaves the requirement out) and warns nothing.
func TestComplianceQuoteIsParsed(t *testing.T) {
	got := ParseReview(`{"overview":"x","compliance_requirements":[` +
		`{"requirement":"does X","met":true,"file":"a.go","quote":"x := 1"},` +
		`{"requirement":"does Y","met":true,"file":null,"quote":null}]}`)

	want := []ComplianceRequirement{
		{Requirement: "does X", Met: true, File: "a.go", Quote: "x := 1"},
		{Requirement: "does Y", Met: true},
	}
	if len(got.ComplianceRequirements) != len(want) {
		t.Fatalf("kept %+v, want %+v", got.ComplianceRequirements, want)
	}
	for i := range want {
		if got.ComplianceRequirements[i] != want[i] {
			t.Errorf("item %d = %+v, want %+v", i, got.ComplianceRequirements[i], want[i])
		}
	}
	if len(got.Diagnostics) != 0 {
		t.Errorf("items warned: %v", got.Diagnostics)
	}
}

// The prefix is capped at 200 characters. A cut at 200 bytes would split a
// multi-byte rune and corrupt the log line.
func TestParseFailurePrefixIsCappedInRunes(t *testing.T) {
	content := strings.Repeat("ü", 300)
	got := diagnosticsOf(content)
	if len(got) != 1 {
		t.Fatalf("diagnostics = %q, want exactly one", got)
	}

	const prefix = "ERROR|failed to parse review response as JSON item="
	body := strings.TrimPrefix(got[0], prefix)
	if body == got[0] {
		t.Fatalf("unexpected message shape: %q", got[0])
	}
	if n := len([]rune(body)); n != 200 {
		t.Errorf("prefix is %d runes, want 200", n)
	}
	if strings.ContainsRune(body, '�') {
		t.Error("prefix split a multi-byte rune")
	}
}
