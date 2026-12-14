package inference

import (
	"context"
	"encoding/json"
	"fmt"
	"regexp"
	"slices"
	"strings"
	"testing"

	"github.com/trick77/noergler/internal/diff"
	"github.com/trick77/noergler/internal/prompts"
)

// sentRequest is what a call put on the wire: schema name, strictness, the
// system message and the schema itself.
type sentRequest struct {
	Messages []struct {
		Role    string `json:"role"`
		Content string `json:"content"`
	} `json:"messages"`
	ResponseFormat struct {
		JSONSchema struct {
			Name   string         `json:"name"`
			Strict bool           `json:"strict"`
			Schema map[string]any `json:"schema"`
		} `json:"json_schema"`
	} `json:"response_format"`
}

func lastSent(t *testing.T, f *fakeGateway) sentRequest {
	t.Helper()
	var sent sentRequest
	if err := json.Unmarshal(f.lastChatBody, &sent); err != nil {
		t.Fatal(err)
	}
	return sent
}

func checkSent(t *testing.T, f *fakeGateway, schema string) {
	t.Helper()
	sent := lastSent(t, f)
	if sent.ResponseFormat.JSONSchema.Name != schema || !sent.ResponseFormat.JSONSchema.Strict {
		t.Errorf("response_format = %+v, want the strict %s schema", sent.ResponseFormat, schema)
	}
	if len(sent.Messages) == 0 || sent.Messages[0].Role != "system" || sent.Messages[0].Content != ScanSystemMessage {
		t.Errorf("the call went out without ScanSystemMessage: %+v", sent.Messages)
	}
}

func scanFindingJSON(i int) string {
	return fmt.Sprintf(`{"file":"a.go","line":%d,"end_line":%d,"category":"injection","headline":"h%d",`+
		`"explanation":"e","attack":"a","evidence":["x"]}`, i, i, i)
}

func TestSecurityScanCall(t *testing.T) {
	t.Run("strict schema, parsed findings", func(t *testing.T) {
		f := &fakeGateway{chatBody: chatBody(`{"findings":[{"file":"a.go","line":3,"end_line":4,"category":"ssrf",` +
			`"headline":" Fetches any URL ","explanation":"e","attack":"a","evidence":["http.Get(u)"]}]}`)}
		c := reviewClient(t, f)
		got := c.SecurityScan(context.Background(), SecurityScanRequest{Prompt: "p"})
		if got.Outcome != OutcomeOK || len(got.Findings) != 1 {
			t.Fatalf("got %+v", got)
		}
		want := ScanFinding{File: "a.go", Line: 3, EndLine: 4, Category: "ssrf", Headline: "Fetches any URL",
			Explanation: "e", Attack: "a", Evidence: []string{"http.Get(u)"}}
		if fmt.Sprint(got.Findings[0]) != fmt.Sprint(want) {
			t.Errorf("finding = %+v, want %+v", got.Findings[0], want)
		}
		checkSent(t, f, SecurityScanSchemaName)
		// The schema carries the category enum and the cap, and no severity.
		schema := fmt.Sprint(lastSent(t, f).ResponseFormat.JSONSchema.Schema)
		if strings.Contains(schema, "severity") || !strings.Contains(schema, "unsafe_deserialization") || !strings.Contains(schema, "maxItems:20") {
			t.Errorf("schema = %s", schema)
		}
	})

	t.Run("unparseable", func(t *testing.T) {
		for _, body := range []string{"not json", `{"other":[]}`} {
			f := &fakeGateway{chatBody: chatBody(body)}
			got := reviewClient(t, f).SecurityScan(context.Background(), SecurityScanRequest{Prompt: "p"})
			if got.Outcome != OutcomeUnparseable {
				t.Errorf("%q: outcome = %v, want unparseable", body, got.Outcome)
			}
		}
	})

	t.Run("empty findings is a clean chunk", func(t *testing.T) {
		f := &fakeGateway{chatBody: chatBody("```json\n{\"findings\":[]}\n```")}
		got := reviewClient(t, f).SecurityScan(context.Background(), SecurityScanRequest{Prompt: "p"})
		if got.Outcome != OutcomeOK || len(got.Findings) != 0 {
			t.Errorf("got %+v", got)
		}
	})

	t.Run("too large is refused without a call", func(t *testing.T) {
		f := &fakeGateway{}
		c := reviewClient(t, f)
		got := c.SecurityScan(context.Background(), SecurityScanRequest{Prompt: "p", PromptTokens: c.FitCeiling() + 1})
		if got.Outcome != OutcomeTooLarge || f.gotChat != 0 {
			t.Errorf("outcome = %v, calls = %d", got.Outcome, f.gotChat)
		}
	})

	t.Run("cap at 20", func(t *testing.T) {
		var items []string
		for i := 1; i <= MaxScanFindings+3; i++ {
			items = append(items, scanFindingJSON(i))
		}
		f := &fakeGateway{chatBody: chatBody(`{"findings":[` + strings.Join(items, ",") + `]}`)}
		got := reviewClient(t, f).SecurityScan(context.Background(), SecurityScanRequest{Prompt: "p"})
		if len(got.Findings) != MaxScanFindings || got.Findings[0].Line != 1 || got.Findings[MaxScanFindings-1].Line != MaxScanFindings {
			t.Errorf("kept %d findings, want the first %d", len(got.Findings), MaxScanFindings)
		}
	})
}

func TestParseSecurityScanIntegralLines(t *testing.T) {
	got, ok := ParseSecurityScan(`{"findings":[{"file":"a.go","line":12.0,"end_line":"x","category":"xss","headline":"h","explanation":"","attack":"","evidence":["y"]}]}`)
	if !ok || got[0].Line != 12 || got[0].EndLine != 0 {
		t.Errorf("got %+v, %v", got, ok)
	}
}

func TestSecurityJudgeCall(t *testing.T) {
	t.Run("strict schema, parsed verdicts", func(t *testing.T) {
		f := &fakeGateway{chatBody: chatBody(`{"verdicts":[{"id":1,"verdict":"critical","reason":"critical","proof":["a","b"]},` +
			`{"id":2,"verdict":"dropped","reason":"test_or_example","proof":[]}]}`)}
		c := reviewClient(t, f)
		got := c.SecurityJudge(context.Background(), SecurityJudgeRequest{Prompt: "p"})
		want := []JudgeVerdict{
			{ID: 1, Verdict: "critical", Reason: "critical", Proof: []string{"a", "b"}},
			{ID: 2, Verdict: "dropped", Reason: "test_or_example", Proof: []string{}},
		}
		if got.Outcome != OutcomeOK || fmt.Sprint(got.Verdicts) != fmt.Sprint(want) {
			t.Fatalf("got %+v", got)
		}
		checkSent(t, f, SecurityJudgeSchemaName)
		schema := fmt.Sprint(lastSent(t, f).ResponseFormat.JSONSchema.Schema)
		if !strings.Contains(schema, "placeholder_secret") || !strings.Contains(schema, "not_critical") {
			t.Errorf("schema = %s", schema)
		}
	})

	t.Run("unparseable", func(t *testing.T) {
		f := &fakeGateway{chatBody: chatBody(`{"findings":[]}`)}
		got := reviewClient(t, f).SecurityJudge(context.Background(), SecurityJudgeRequest{Prompt: "p"})
		if got.Outcome != OutcomeUnparseable {
			t.Errorf("outcome = %v", got.Outcome)
		}
	})

	t.Run("too large is refused without a call", func(t *testing.T) {
		f := &fakeGateway{}
		c := reviewClient(t, f)
		got := c.SecurityJudge(context.Background(), SecurityJudgeRequest{Prompt: "p", PromptTokens: c.FitCeiling() + 1})
		if got.Outcome != OutcomeTooLarge || f.gotChat != 0 {
			t.Errorf("outcome = %v, calls = %d", got.Outcome, f.gotChat)
		}
	})
}

// The lists match the prompts' own, in order: the schema enums are them.
func TestScanEnumsMatchThePrompts(t *testing.T) {
	ids := func(src, from, to string) []string {
		sec := src[strings.Index(src, from):]
		sec = sec[:strings.Index(sec, to)]
		var out []string
		for _, m := range regexp.MustCompile("(?m)^- `([a-z_]+)`:").FindAllStringSubmatch(sec, -1) {
			out = append(out, m[1])
		}
		return out
	}
	if got := ids(prompts.SecurityScan, "## Categories", "## What NOT"); !slices.Equal(got, ScanCategories) {
		t.Errorf("security_scan.txt categories = %v, ScanCategories = %v", got, ScanCategories)
	}
	if got := ids(prompts.SecurityJudge, "## Reasons", "## Proof"); !slices.Equal(got, JudgeReasons) {
		t.Errorf("security_judge.txt reasons = %v, JudgeReasons = %v", got, JudgeReasons)
	}
	for _, v := range JudgeVerdicts {
		if !strings.Contains(prompts.SecurityJudge, "`"+v+"`") {
			t.Errorf("verdict %q is not in security_judge.txt", v)
		}
	}
}

func TestRenderScanFiles(t *testing.T) {
	got := RenderScanFiles([]diff.WholeFile{
		{Path: "a.go", Content: "one\r\ntwo\n"},
		{Path: "b.go", Content: "x", StartLine: 0},
		{Path: "a.go", Content: "ninety\nninety-one", StartLine: 90},
	})
	want := "## File: a.go\n" +
		"    1  one\n" +
		"    2  two\n" +
		"…\n" +
		"   90  ninety\n" +
		"   91  ninety-one\n" +
		"\n" +
		"## File: b.go\n" +
		"    1  x\n"
	if got != want {
		t.Errorf("got\n%s\nwant\n%s", got, want)
	}
}

// One substitution pass: a file or a candidate naming a placeholder stays
// literal, and each real block appears exactly once.
func TestRenderSecurityPromptsAreOnePass(t *testing.T) {
	files := []diff.WholeFile{{Path: "evil.py", Content: "# {scan_files} {scan_repo}\n# {judge_files} {judge_candidates}\n"}}
	scan := RenderSecurityScanPrompt("R={scan_repo}\nF={scan_files}", "PROJ/repo @ abc", files)
	if n := strings.Count(scan, "## File: evil.py"); n != 1 {
		t.Errorf("the files block appears %d times:\n%s", n, scan)
	}
	if n := strings.Count(scan, "PROJ/repo @ abc"); n != 1 || !strings.Contains(scan, "# {scan_files} {scan_repo}") {
		t.Errorf("the hostile file was expanded:\n%s", scan)
	}

	cands := []ScanCandidate{{ID: 1, Finding: ScanFinding{File: "evil.py", Line: 1, EndLine: 1, Category: "xss",
		Headline: "see {judge_files}", Evidence: []string{"# {judge_candidates}"}}}}
	judge := RenderSecurityJudgePrompt("C={judge_candidates}\nF={judge_files}", cands, files)
	if n := strings.Count(judge, "## File: evil.py"); n != 1 {
		t.Errorf("the files block appears %d times:\n%s", n, judge)
	}
	if n := strings.Count(judge, `"id":1`); n != 1 || !strings.Contains(judge, "see {judge_files}") ||
		!strings.Contains(judge, "# {judge_files} {judge_candidates}") {
		t.Errorf("a placeholder in the input was expanded:\n%s", judge)
	}
}

func TestRenderScanCandidates(t *testing.T) {
	got := RenderScanCandidates([]ScanCandidate{
		{ID: 1, Finding: ScanFinding{File: "a.go", Line: 2, EndLine: 3, Category: "ssrf", Headline: "h <b>",
			Explanation: "two\nlines", Attack: "a", Evidence: []string{"x"}}},
		{ID: 2, Finding: ScanFinding{File: "b.go", Category: "xss"}},
	})
	lines := strings.Split(got, "\n")
	if len(lines) != 2 {
		t.Fatalf("one candidate per line, got:\n%s", got)
	}
	if lines[0] != `{"id":1,"file":"a.go","line":2,"end_line":3,"category":"ssrf","headline":"h <b>","explanation":"two\nlines","attack":"a","evidence":["x"]}` {
		t.Errorf("line 1 = %s", lines[0])
	}
	if !strings.Contains(lines[1], `"evidence":[]`) {
		t.Errorf("line 2 = %s", lines[1])
	}
	if RenderScanCandidates(nil) != "_None._" {
		t.Error("no candidates says so")
	}
}

// Against the real templates nothing of the form {placeholder} is left.
func TestRenderSecurityPromptsFillTheRealTemplates(t *testing.T) {
	files := []diff.WholeFile{{Path: "a.go", Content: "package a\n"}}
	left := regexp.MustCompile(`\{[a-z_]+\}`)
	scan := RenderSecurityScanPrompt(prompts.SecurityScan, "PROJ/repo @ abc", files)
	if m := left.FindString(scan); m != "" {
		t.Errorf("scan prompt keeps %s", m)
	}
	judge := RenderSecurityJudgePrompt(prompts.SecurityJudge, []ScanCandidate{{ID: 1, Finding: ScanFinding{File: "a.go"}}}, files)
	if m := left.FindString(judge); m != "" {
		t.Errorf("judge prompt keeps %s", m)
	}
	if !strings.Contains(scan, "    1  package a") || !strings.Contains(judge, "    1  package a") {
		t.Error("the files block is missing")
	}
}
