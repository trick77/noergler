package inference

import (
	"encoding/json"
	"fmt"
	"slices"
	"strings"
	"testing"
)

func TestExtractBlockingRules(t *testing.T) {
	md := strings.Join([]string{
		"# Rules",
		"[blocking] No SQL in controllers.",
		"- [BLOCKING] Every handler checks the tenant.",
		"  * [Blocking]   Money is nano-USD,\tnever float.\r",
		"- [blocking] No SQL in controllers.", // repeat
		"- [blocking]",                        // empty
		"- not [blocking] mid-line",
		"1. [blocking] Numbered items count.",
		"+ [blocking] So do plus items.",
		"```md",
		"- [blocking] an example in a fence",
		"```",
		"~~~",
		"[blocking] another example",
		"~~~",
		" - [blocking] Unicode indentation counts.",
		"- [blocking] A wrapped rule goes",
		"  on over indented lines,",
		"\tall of them.",
		"  - but a nested item ends it",
		"- [blocking] So does",
		"a line at the margin.",
		"- [blocking] And a",
		"",
		"  blank line.",
		"- [blocking]   No SQL",
		"  in controllers.", // re-wrapped repeat of B1
	}, "\n")
	rules, over := ExtractBlockingRules(md)
	want := []BlockingRule{
		{ID: "B1", Text: "No SQL in controllers."},
		{ID: "B2", Text: "Every handler checks the tenant."},
		{ID: "B3", Text: "Money is nano-USD, never float."},
		{ID: "B4", Text: "Numbered items count."},
		{ID: "B5", Text: "So do plus items."},
		{ID: "B6", Text: "Unicode indentation counts."},
		{ID: "B7", Text: "A wrapped rule goes on over indented lines, all of them."},
		{ID: "B8", Text: "So does"},
		{ID: "B9", Text: "And a"},
	}
	if fmt.Sprint(rules) != fmt.Sprint(want) || len(over) != 0 {
		t.Errorf("rules = %q, over = %q\nwant %q", rules, over, want)
	}
}

func TestExtractBlockingRulesCaps(t *testing.T) {
	var b strings.Builder
	for i := range MaxBlockingRules + 2 {
		fmt.Fprintf(&b, "- [blocking] rule %d\n", i)
	}
	fmt.Fprintf(&b, "- [blocking] %s\n", strings.Repeat("x", 400))
	rules, over := ExtractBlockingRules(b.String())
	if len(rules) != MaxBlockingRules || len(over) != 3 || rules[9].ID != "B10" || over[0] != "rule 10" {
		t.Errorf("len = %d, over = %q, last = %+v", len(rules), over, rules[len(rules)-1])
	}
	long, _ := ExtractBlockingRules("[blocking] " + strings.Repeat("y", 400))
	if n := len([]rune(long[0].Text)); n != maxBlockingRuleRunes || !strings.HasSuffix(long[0].Text, "…") {
		t.Errorf("long rule = %d runes: %q", n, long[0].Text)
	}
}

func TestRenderBlockingRules(t *testing.T) {
	if got := RenderBlockingRules(nil); got != "" {
		t.Errorf("no rules must render nothing, got %q", got)
	}
	got := RenderBlockingRules([]BlockingRule{{ID: "B1", Text: "No SQL."}, {ID: "B2", Text: "Tenant."}})
	if !strings.HasPrefix(got, "### Blocking rules\n") || !strings.HasSuffix(got, "- B1: No SQL.\n- B2: Tenant.") {
		t.Errorf("block = %q", got)
	}
	// A nested file's rule names the files it covers.
	got = RenderBlockingRules([]BlockingRule{{ID: "B1", Text: "No SQL."}, {ID: "B2", Text: "Cents.", Dir: "services/pay/"}})
	if !strings.HasSuffix(got, "- B1: No SQL.\n- B2 (only files under `services/pay/`): Cents.") {
		t.Errorf("nested block = %q", got)
	}
}

// Several files: root first, one numbering, one cap; a text repeats only
// within one directory, and a nested repeat of a root rule takes no slot.
func TestExtractBlockingRulesFrom(t *testing.T) {
	var root strings.Builder
	for i := range 8 {
		fmt.Fprintf(&root, "- [blocking] root %d\n", i)
	}
	rules, over := ExtractBlockingRulesFrom([]RuleSource{
		{Text: root.String() + "- [blocking] shared\n"},
		{Dir: "a/", Text: "- [blocking] shared\n- [blocking] a only\n- [blocking] a only\n- [blocking] sibling\n"},
		{Dir: "b/", Text: "- [blocking] sibling\n- [blocking] b two\n"},
	})
	if len(rules) != MaxBlockingRules {
		t.Fatalf("rules = %d, want the shared cap %d", len(rules), MaxBlockingRules)
	}
	if r := rules[8]; r.ID != "B9" || r.Text != "shared" || r.Dir != "" {
		t.Errorf("B9 = %+v, want the root's shared", r)
	}
	if r := rules[9]; r.ID != "B10" || r.Text != "a only" || r.Dir != "a/" {
		t.Errorf("B10 = %+v, want a/'s own rule: its repeat of the root's takes no slot", r)
	}
	if want := []string{"sibling", "sibling", "b two"}; !slices.Equal(over, want) {
		t.Errorf("over = %q, want %q (a sibling's same text is a rule of its own)", over, want)
	}
}

// A child repeating its parent directory's rule takes no slot; a sibling
// of that parent's child that marks it is still covered by the parent.
func TestExtractBlockingRulesFromParentRepeat(t *testing.T) {
	rules, _ := ExtractBlockingRulesFrom([]RuleSource{
		{Dir: "services/", Text: "- [blocking] Cents.\n"},
		{Dir: "services/pay/", Text: "- [blocking] Cents.\n- [blocking] Pay only.\n"},
		{Dir: "web/", Text: "- [blocking] Cents.\n"},
	})
	var got []string
	for _, r := range rules {
		got = append(got, r.Dir+r.Text)
	}
	if want := []string{"services/Cents.", "services/pay/Pay only.", "web/Cents."}; !slices.Equal(got, want) {
		t.Errorf("rules = %q, want %q", got, want)
	}
}

func TestStripRuleIDs(t *testing.T) {
	s := NewRuleIDStripper([]BlockingRule{{ID: "B1"}, {ID: "B7"}})
	for in, want := range map[string]string{
		"Violates blocking rule B7: prod deploy from stage.": "Violates blocking rule: prod deploy from stage.",
		"Verletzt die blockierende Regel b7.":                "Verletzt die blockierende Regel.",
		"Verstoss gegen Regel `B1` in `stage.yaml`.":         "Verstoss gegen Regel in `stage.yaml`.",
		"Sets `deploy-prod: true` in stage (B7).":            "Sets `deploy-prod: true` in stage.",
		"Breaks rules B1 and B7, and the tenant check.":      "Breaks rules, and the tenant check.",
		"Violates rule **B7** in stage.":                     "Violates rule in stage.",
		"Verletzt die Blockierregel B7.":                     "Verletzt die Blockierregel.",
		"Sets deploy-prod in stage (see rule B7).":           "Sets deploy-prod in stage.",
		"Sets deploy-prod in stage (B1, B7).":                "Sets deploy-prod in stage.",
		"Breaks it.\n(B7) Also here.":                        "Breaks it.\n Also here.",
		"Per rule B1's wording.":                             "Per rule's wording.",
		"`hash(B1)` ignores the seed (B1).":                  "`hash(B1)` ignores the seed.",
		"`=SUM(b1)` misses row 3 (b1).":                      "`=SUM(b1)` misses row 3 (b1).",
		"Writes cell B7 of the sheet.":                       "Writes cell B7 of the sheet.",
		"Violates rule B3, which this review does not have.": "Violates rule B3, which this review does not have.",
		"Rule B10 is not B1.":                                "Rule B10 is not B1.",
	} {
		if got := s.Text(in); got != want {
			t.Errorf("%q -> %q, want %q", in, got, want)
		}
	}
	if got := NewRuleIDStripper(nil).Text("rule B1"); got != "rule B1" {
		t.Errorf("no rules: %q", got)
	}
}

func TestStripRuleIDsFromReview(t *testing.T) {
	h := "Stage deploys prod (B1)"
	in := ParsedReview{
		Findings: []ReviewFinding{{Comment: "Violates rule B1.", Headline: &h}, {Comment: "Fine."}},
		Summary:  ReviewSummary{Overview: "Turns on deploy-prod, violating blocking rule B1.", Strengths: []string{"Small (B1)", "Clear"}},
		Focus:    []FocusItem{{File: "a.yaml", Line: 1, Why: "Check rule B1 here."}},
	}
	out, n := NewRuleIDStripper([]BlockingRule{{ID: "B1"}}).Review(in)
	if n != 5 {
		t.Errorf("n = %d, want 5", n)
	}
	if out.Findings[0].Comment != "Violates rule." || *out.Findings[0].Headline != "Stage deploys prod" ||
		out.Summary.Overview != "Turns on deploy-prod, violating blocking rule." ||
		out.Summary.Strengths[0] != "Small" || out.Focus[0].Why != "Check rule here." {
		t.Errorf("out = %+v", out)
	}
	if h != "Stage deploys prod (B1)" || in.Findings[0].Comment != "Violates rule B1." ||
		in.Summary.Strengths[0] != "Small (B1)" || in.Focus[0].Why != "Check rule B1 here." {
		t.Errorf("the input was changed in place: %+v", in)
	}
}

func TestCheckBlocking(t *testing.T) {
	rules := []BlockingRule{{ID: "B1", Text: "No SQL."}, {ID: "B2", Text: "Tenant."}, {ID: "B3", Text: "Cents.", Dir: "pay/"}}
	conf := func(n int) *int { return &n }
	id := func(s string) *string { return &s }
	for name, c := range map[string]struct {
		f    ReviewFinding
		want BlockingOutcome
		ok   bool
		rule string
	}{
		"accepted":     {ReviewFinding{Severity: "issue", Confidence: conf(90), BlockingRule: id("B2")}, BlockingTask, true, "Tenant."},
		"unknown id":   {ReviewFinding{Severity: "issue", Confidence: conf(99), BlockingRule: id("B4")}, BlockingUnknownRule, false, ""},
		"in scope":     {ReviewFinding{File: "pay/x/a.go", Severity: "issue", Confidence: conf(99), BlockingRule: id("B3")}, BlockingTask, true, "Cents."},
		"out of scope": {ReviewFinding{File: "web/a.ts", Severity: "issue", Confidence: conf(99), BlockingRule: id("B3")}, BlockingUnknownRule, false, "Cents."},
		"prefix only":  {ReviewFinding{File: "payments/a.go", Severity: "issue", Confidence: conf(99), BlockingRule: id("B3")}, BlockingUnknownRule, false, "Cents."},
		"suggestion":   {ReviewFinding{Severity: "suggestion", Confidence: conf(99), BlockingRule: id("B1")}, BlockingSeverity, false, "No SQL."},
		"under 90":     {ReviewFinding{Severity: "issue", Confidence: conf(89), BlockingRule: id("B1")}, BlockingConfidence, false, "No SQL."},
	} {
		t.Run(name, func(t *testing.T) {
			rule, outcome, ok := CheckBlocking(c.f, rules)
			text := ""
			if rule != nil {
				text = rule.Text
			}
			if outcome != c.want || ok != c.ok || text != c.rule {
				t.Errorf("= %q %v %q, want %q %v %q", outcome, ok, text, c.want, c.ok, c.rule)
			}
		})
	}
}

// A category is kept only when it is one of the enum; anything else reads
// as none and the finding stands.
func TestParseCategory(t *testing.T) {
	for raw, want := range map[string]string{
		`"secret"`: "secret",
		`"style"`:  "",
		`3`:        "",
	} {
		item := `{"file": "a.go", "line": 1, "severity": "issue", "comment": "c", "category": ` + raw + `}`
		f, ok := parseFinding(json.RawMessage(item))
		if !ok {
			t.Errorf("%s: the finding must stand", raw)
			continue
		}
		got := ""
		if f.Category != nil {
			got = *f.Category
		}
		if got != want {
			t.Errorf("%s: category = %q, want %q", raw, got, want)
		}
	}
}

// A blocking_rule that is no string is no claim; the finding stands.
func TestParseBlockingRule(t *testing.T) {
	for raw, want := range map[string]string{
		`"B1"`: "B1",
		`""`:   "",
		`3`:    "",
	} {
		item := `{"file": "a.go", "line": 1, "severity": "issue", "comment": "c", "blocking_rule": ` + raw + `}`
		f, ok := parseFinding(json.RawMessage(item))
		if !ok {
			t.Errorf("%s: the finding must stand", raw)
			continue
		}
		got := ""
		if f.BlockingRule != nil {
			got = *f.BlockingRule
		}
		if got != want || f.Marked() != (want != "") {
			t.Errorf("%s: rule = %q, marked = %v", raw, got, f.Marked())
		}
	}
}
