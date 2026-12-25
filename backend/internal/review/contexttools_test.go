package review

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"log/slog"
	"maps"
	"slices"
	"strings"
	"testing"

	"github.com/trick77/noergler/internal/bitbucket"
)

// contextHarness is a harness with the tools on PROJ/my-repo at src1 and
// the log they write to.
func contextHarness(t *testing.T, shown ...string) (*harness, *contextTools, *bytes.Buffer) {
	t.Helper()
	h := newHarness(t, nil)
	var logs bytes.Buffer
	h.r.log = slog.New(slog.NewTextHandler(&logs, nil))
	in := map[string]bool{}
	for _, p := range shown {
		in[p] = true
	}
	return h, h.r.newContextTools("PROJ/my-repo#42", "PROJ", "my-repo", "src1", in), &logs
}

func callContext(t *testing.T, ct *contextTools, name string, args map[string]any) string {
	t.Helper()
	b, err := json.Marshal(args)
	if err != nil {
		t.Fatal(err)
	}
	return callContextRaw(t, ct, name, string(b))
}

func callContextRaw(t *testing.T, ct *contextTools, name, args string) string {
	t.Helper()
	for _, tool := range ct.Tools() {
		if tool.Name == name {
			return tool.Run(context.Background(), args)
		}
	}
	t.Fatalf("no tool %s", name)
	return ""
}

func lastCall(t *testing.T, ct *contextTools) contextToolCall {
	t.Helper()
	calls := ct.Calls()
	if len(calls) == 0 {
		t.Fatal("no call recorded")
	}
	return calls[len(calls)-1]
}

// numbered is a file of n lines "line 1".."line n".
func numbered(n int) string {
	var b strings.Builder
	for i := 1; i <= n; i++ {
		fmt.Fprintf(&b, "line %d\n", i)
	}
	return b.String()
}

func TestContextToolsAreWorkerTools(t *testing.T) {
	_, ct, _ := contextHarness(t)
	var names []string
	for _, tool := range ct.Tools() {
		names = append(names, tool.Name)
		if !tool.Worker || tool.Description == "" || tool.Parameters["additionalProperties"] != false {
			t.Errorf("%s: worker %v, description %q, parameters %v", tool.Name, tool.Worker, tool.Description, tool.Parameters)
		}
	}
	if want := []string{"read_file", "list_dir", "search_code"}; !slices.Equal(names, want) {
		t.Errorf("tools = %v, want %v", names, want)
	}
}

func TestReadFileOutcomes(t *testing.T) {
	size := 99
	cases := []struct {
		name, args       string
		text             string // exact, or with a trailing * the start
		outcome, target  string
		wantRead, inLogs string
	}{
		{"whole", `{"path":"f.txt"}`, "f.txt (lines 1-3 of 3)\n1\tone\n2\ttwo\n3\tthree", toolOK, "f.txt", "src1:f.txt", ""},
		{"cleaned", `{"path":" ./f.txt "}`, "f.txt (lines 1-3*", toolOK, "f.txt", "src1:f.txt", ""},
		{"rooted", `{"path":"/f.txt"}`, "f.txt (lines 1-3*", toolOK, "f.txt", "src1:f.txt", ""},
		{"range", `{"path":"f.txt","start_line":2,"end_line":2}`, "f.txt (lines 2-2 of 3)\n2\ttwo\n[the file goes on at line 3]", toolOK, "f.txt:2-2", "src1:f.txt", ""},
		{"range past the end", `{"path":"f.txt","start_line":3,"end_line":90}`, "f.txt (lines 3-3 of 3)\n3\tthree", toolOK, "f.txt:3-90", "src1:f.txt", ""},
		{"start past the end", `{"path":"f.txt","start_line":4}`, "the file has 3 line(s): start_line 4 is past its end", toolOK, "f.txt:4-", "src1:f.txt", ""},
		{"backward range", `{"path":"f.txt","start_line":3,"end_line":2}`, "end_line is before start_line", toolRefused, "f.txt:3-2", "", ""},
		{"empty file", `{"path":"empty"}`, "the file is empty", toolOK, "empty", "src1:empty", ""},
		{"missing", `{"path":"gone.go"}`, "no such file at the PR's head", toolNotFound, "gone.go", "src1:gone.go", ""},
		{"too large", `{"path":"big"}`, "file too large to read", toolRefused, "big", "src1:big", ""},
		{"failing", `{"path":"broken"}`, "could not read the file", toolError, "broken", "src1:broken", "connection reset"},
		{"binary", `{"path":"bin"}`, "binary file", toolRefused, "bin", "src1:bin", ""},
		{"empty path", `{"path":" "}`, badToolPath, toolRefused, "", "", ""},
		{"parent", `{"path":"a/../../x"}`, badToolPath, toolRefused, "a/../../x", "", ""},
		{"backslash", `{"path":"a\\b"}`, badToolPath, toolRefused, `a\b`, "", ""},
		{"NUL", `{"path":"a\u0000b"}`, badToolPath, toolRefused, "a b", "", ""},
		{"not JSON", `{"path":`, badToolArguments, toolRefused, "", "", ""},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			h, ct, logs := contextHarness(t)
			h.bb.files["src1:f.txt"] = "one\r\ntwo\nthree\n"
			h.bb.files["src1:empty"] = ""
			h.bb.files["src1:bin"] = "a\x00b"
			h.bb.fileErr["src1:big"] = &bitbucket.ContentTooLarge{What: "big", Limit: 10, Size: &size}
			h.bb.fileErr["src1:broken"] = errors.New("connection reset")

			got := callContextRaw(t, ct, "read_file", c.args)
			if start, prefix := strings.CutSuffix(c.text, "*"); got != c.text && (!prefix || !strings.HasPrefix(got, start)) {
				t.Errorf("result = %q, want %q", got, c.text)
			}
			want := contextToolCall{Tool: "read_file", Target: c.target, Outcome: c.outcome, Tokens: (len(got) + 3) / 4}
			if calls := ct.Calls(); len(calls) != 1 || calls[0] != want {
				t.Errorf("calls = %+v, want %+v", calls, want)
			}
			if got := strings.Join(h.bb.FileReads, ","); got != c.wantRead {
				t.Errorf("reads = %q, want %q", got, c.wantRead)
			}
			if n := strings.Count(logs.String(), "\n"); n != 1 || !strings.Contains(logs.String(), c.inLogs) {
				t.Errorf("%d log lines, want one holding %q: %s", n, c.inLogs, logs)
			}
			if !strings.Contains(logs.String(), fmt.Sprintf(": %s (%d tokens)", c.outcome, want.Tokens)) {
				t.Errorf("log line lacks outcome and size: %s", logs)
			}
		})
	}
}

func TestReadFileShownMakesNoCall(t *testing.T) {
	h, ct, _ := contextHarness(t, "a.go")
	got := callContext(t, ct, "read_file", map[string]any{"path": "./a.go"})
	if got != "This file is shown in full in the prompt above; read it there." || lastCall(t, ct).Outcome != toolShown {
		t.Errorf("got %q, %+v", got, lastCall(t, ct))
	}
	if len(h.bb.FileReads) != 0 || len(ct.EvidenceLines()) != 0 {
		t.Errorf("reads %v, evidence %v", h.bb.FileReads, ct.EvidenceLines())
	}
}

// The line cap stops a read without a cut; the next line is named.
func TestReadFileLineCap(t *testing.T) {
	h, ct, _ := contextHarness(t)
	h.bb.files["src1:long"] = numbered(1000)
	got := callContext(t, ct, "read_file", map[string]any{"path": "long", "start_line": 101, "end_line": 900})
	if !strings.HasPrefix(got, "long (lines 101-500 of 1000)\n101\tline 101\n") ||
		!strings.HasSuffix(got, "\n500\tline 500\n[the file goes on at line 501]") {
		t.Errorf("result = %.80q ... %q", got, got[len(got)-60:])
	}
	if lastCall(t, ct).Outcome != toolOK {
		t.Errorf("outcome = %s", lastCall(t, ct).Outcome)
	}
}

// The token cap cuts at a whole line, names the first one left out, and
// only what was returned is evidence.
func TestReadFileTokenCut(t *testing.T) {
	h, ct, _ := contextHarness(t)
	var b strings.Builder
	for i := 1; i <= 300; i++ {
		fmt.Fprintf(&b, "%03d %s\n", i, strings.Repeat("x", 90))
	}
	h.bb.files["src1:wide"] = b.String()
	got := callContext(t, ct, "read_file", map[string]any{"path": "wide"})
	call := lastCall(t, ct)
	if call.Outcome != toolTruncated || call.Tokens > maxToolResultTokens || call.Tokens < maxToolResultTokens-100 {
		t.Fatalf("call = %+v", call)
	}
	kept := len(ct.EvidenceLines())
	if kept == 0 || kept >= 300 {
		t.Fatalf("kept %d lines", kept)
	}
	want := fmt.Sprintf("\n%d\t%03d %s\n[cut at line %d: ask for a later range to read on]", kept, kept, strings.Repeat("x", 90), kept+1)
	if !strings.HasPrefix(got, fmt.Sprintf("wide (lines 1-%d of 300)\n", kept)) || !strings.HasSuffix(got, want) {
		t.Errorf("result ends %q, want %q", got[len(got)-len(want):], want)
	}
	if n := len(ct.ReadFiles()["wide"]); n != kept {
		t.Errorf("ReadFiles holds %d lines, want %d", n, kept)
	}
}

// One line over the cap alone is never tokenized, and the note does not
// send the model back to it.
func TestReadFileOneHugeLine(t *testing.T) {
	h, ct, _ := contextHarness(t)
	h.bb.files["src1:min.js"] = strings.Repeat("x", 1<<20) + "\nend\n"
	got := callContext(t, ct, "read_file", map[string]any{"path": "min.js"})
	if !strings.Contains(got, "ask for a range after it") || lastCall(t, ct).Outcome != toolTruncated {
		t.Errorf("got %q, %+v", got, lastCall(t, ct))
	}
	if n := slices.Max(h.tok.Counted); n > maxToolResultTokens*bytesPerTokenCeiling {
		t.Errorf("tokenized %d bytes", n)
	}
	if len(ct.EvidenceLines()) != 0 || len(ct.ReadFiles()) != 0 {
		t.Error("a line not returned is evidence")
	}
}

// A second read, by this or a later review, is served from the memo; so is
// a 404. Another commit or a failed read is fetched.
func TestReadFileMemo(t *testing.T) {
	h, ct, _ := contextHarness(t)
	h.bb.files["src2:a.go"] = "package b\n"
	h.bb.fileErr["src1:broken"] = errors.New("down")
	later := h.r.newContextTools("PROJ/my-repo#42", "PROJ", "my-repo", "src1", nil)
	for _, tools := range []*contextTools{ct, ct, later} {
		if got := callContext(t, tools, "read_file", map[string]any{"path": "a.go"}); !strings.Contains(got, "package a") {
			t.Errorf("got %q", got)
		}
		callContext(t, tools, "read_file", map[string]any{"path": "gone"})
		if o := lastCall(t, tools).Outcome; o != toolNotFound {
			t.Errorf("outcome = %s", o)
		}
	}
	if want := []string{"src1:a.go", "src1:gone"}; !slices.Equal(h.bb.FileReads, want) {
		t.Errorf("reads = %v, want %v", h.bb.FileReads, want)
	}
	h.bb.FileReads = nil
	callContext(t, ct, "read_file", map[string]any{"path": "broken"})
	callContext(t, ct, "read_file", map[string]any{"path": "broken"})
	next := h.r.newContextTools("PROJ/my-repo#42", "PROJ", "my-repo", "src2", nil)
	if got := callContext(t, next, "read_file", map[string]any{"path": "a.go"}); !strings.Contains(got, "package b") {
		t.Errorf("another commit got %q", got)
	}
	if want := []string{"src1:broken", "src1:broken", "src2:a.go"}; !slices.Equal(h.bb.FileReads, want) {
		t.Errorf("reads = %v, want %v", h.bb.FileReads, want)
	}
}

func TestFileMemoIsBounded(t *testing.T) {
	var m fileMemo
	for i := range fileMemoMax + 1 {
		m.put(fmt.Sprint(i), memoFile{absent: true})
	}
	if len(m.m) != 1 {
		t.Errorf("holds %d files past the cap", len(m.m))
	}
	m.put("a", memoFile{content: strings.Repeat("x", fileMemoMaxBytes-1)})
	m.put("b", memoFile{content: "xx"})
	if _, held := m.get("a"); held || m.bytes != 2 {
		t.Errorf("a held %v, %d bytes", held, m.bytes)
	}
}

func TestListDir(t *testing.T) {
	h, ct, logs := contextHarness(t)
	h.bb.dirs = map[string][]bitbucket.DirEntry{
		"src1:":    {{Name: "src/main/java", Dir: true}, {Name: "pom.xml"}},
		"src1:src": {},
	}
	h.bb.dirErr = map[string]error{
		"src1:pom.xml": bitbucket.ErrNotDirectory,
		"src1:broken":  errors.New("connection reset"),
	}
	cases := []struct{ path, text, outcome, target string }{
		{"", "src/main/java/\npom.xml", toolOK, "/"},
		{".", "src/main/java/\npom.xml", toolOK, "/"},
		{"/", "src/main/java/\npom.xml", toolOK, "/"},
		{"src/", "the directory is empty", toolOK, "src"},
		{"gone", "no such directory at the PR's head", toolNotFound, "gone"},
		{"pom.xml", "that is a file: use read_file", toolRefused, "pom.xml"},
		{"broken", "could not list the directory", toolError, "broken"},
		{"../x", badToolPath, toolRefused, "../x"},
	}
	for _, c := range cases {
		got := callContext(t, ct, "list_dir", map[string]any{"path": c.path})
		call := lastCall(t, ct)
		if got != c.text || call.Outcome != c.outcome || call.Target != c.target {
			t.Errorf("%q: got %q, %+v", c.path, got, call)
		}
	}
	if len(ct.Calls()) != len(cases) || strings.Count(logs.String(), "\n") != len(cases) {
		t.Errorf("%d calls recorded, logs:\n%s", len(ct.Calls()), logs)
	}
	if want := []string{"src1:", "src1:", "src1:", "src1:src", "src1:gone", "src1:pom.xml", "src1:broken"}; !slices.Equal(h.bb.DirReads, want) {
		t.Errorf("listed %v, want %v", h.bb.DirReads, want)
	}
	h.bb.dirMore = true
	got := callContext(t, ct, "list_dir", map[string]any{"path": ""})
	if got != "src/main/java/\npom.xml\n[more entries not listed]" || lastCall(t, ct).Outcome != toolTruncated {
		t.Errorf("more: got %q, %+v", got, lastCall(t, ct))
	}
}

// Long names stay under the token cap too.
func TestListDirTokenCut(t *testing.T) {
	h, ct, _ := contextHarness(t)
	var entries []bitbucket.DirEntry
	for i := range maxDirEntries {
		entries = append(entries, bitbucket.DirEntry{Name: fmt.Sprintf("%03d%s", i, strings.Repeat("n", 97))})
	}
	h.bb.dirs = map[string][]bitbucket.DirEntry{"src1:": entries}
	got := callContext(t, ct, "list_dir", map[string]any{"path": ""})
	if c := lastCall(t, ct); c.Outcome != toolTruncated || c.Tokens > maxToolResultTokens || !strings.HasSuffix(got, "n\n[more entries not listed]") {
		t.Errorf("call = %+v", c)
	}
}

func TestSearchCodeScopeIsTheCodes(t *testing.T) {
	const scope = " project:PROJ repo:my-repo"
	cases := map[string]string{
		"Touch":                           "Touch",
		"project:OTHER Touch repo:secret": "Touch",
		"REPO:secret Project:X Touch":     "Touch",
		`Touch repo:"my secret" ext:go`:   "Touch ext:go",
		"Touch NOT repo:my-repo":          "Touch",
		"Touch -project:PROJ":             "Touch",
		"Touch\u00a0project:OTHER":        "Touch",
		"(repo:secret OR Touch)":          "Touch",
		`"Touch me`:                       "Touch me",
		"Touch NOT":                       "Touch",
		"myrepo:x":                        "myrepo:x",
		"Touch\vproject:OTHER":            "Touch",
		// An operator puts the terms in one group: the scope binds to all.
		"Touch OR Hold":                   "(Touch OR Hold)",
		"(Touch OR Hold)":                 "(Touch OR Hold)",
		"NOT Touch":                       "(NOT Touch)",
		"(Touch OR Hold) AND (a OR b)":    "((Touch OR Hold) AND (a OR b))",
		"Touch) OR (Hold":                 "(Touch OR Hold)",
		"((Touch OR Hold)":                "(Touch OR Hold)",
		"Touch OR project:OTHER OR Hold":  "(Touch OR Hold)",
		"Touch OR (repo:secret) OR Hold":  "(Touch OR Hold)",
		"Touch AND NOT (project:OTHER)":   "Touch",
		`"Touch OR (Hold"`:                `"Touch OR (Hold"`,
		`Touch OR path:"my dir" OR "a b"`: `(Touch OR path:"my dir" OR "a b")`,
		"Touch()":                         "Touch",
		"Touch or Hold":                   "Touch or Hold",
	}
	for query, want := range cases {
		h, ct, _ := contextHarness(t)
		callContext(t, ct, "search_code", map[string]any{"query": query})
		if len(h.bb.Searches) != 1 || h.bb.Searches[0] != want+scope {
			t.Errorf("%q searched %q, want %q", query, h.bb.Searches, want+scope)
		}
	}
	for _, query := range []string{"", "  ", "project:X repo:y", "NOT repo:y", `""`, "()", "(repo:y OR project:X)", "OR"} {
		h, ct, _ := contextHarness(t)
		callContext(t, ct, "search_code", map[string]any{"query": query})
		if len(h.bb.Searches) != 0 || lastCall(t, ct).Outcome != toolRefused {
			t.Errorf("%q searched %q, %+v", query, h.bb.Searches, lastCall(t, ct))
		}
	}
}

func TestSearchCodeResult(t *testing.T) {
	h, ct, logs := contextHarness(t)
	h.bb.searchHits = []bitbucket.CodeHit{
		{Project: "OTHER", Repo: "my-repo", File: "x.go", Lines: []bitbucket.CodeLine{{Line: 1, Text: "foreign"}}},
		{Project: "PROJ", Repo: "other", File: "y.go"},
		{Project: "proj", Repo: "my-repo", File: "b.go", Lines: []bitbucket.CodeLine{{Line: 7, Text: "Touch()"}, {Line: 9, Text: strings.Repeat("ü", 300)}}},
		{Project: "PROJ", Repo: "my-repo", File: "Touch.java"},
	}
	got := callContext(t, ct, "search_code", map[string]any{"query": "Touch"})
	want := searchHeading + "\nb.go:7: Touch()\nb.go:9: " + strings.Repeat("ü", 200) + "\nTouch.java"
	if got != want || lastCall(t, ct).Outcome != toolOK {
		t.Errorf("got %q, want %q (%+v)", got, want, lastCall(t, ct))
	}
	if len(ct.EvidenceLines()) != 0 || len(ct.ReadFiles()) != 0 {
		t.Error("search text is evidence")
	}
	if len(ct.Calls()) != 1 || strings.Count(logs.String(), "\n") != 1 {
		t.Errorf("calls %+v, logs %s", ct.Calls(), logs)
	}
}

// morePages is a search that holds further pages.
type morePages struct{ *fakeBitbucket }

func (b morePages) SearchCode(ctx context.Context, query string, limit int) ([]bitbucket.CodeHit, bool, error) {
	hits, _, err := b.fakeBitbucket.SearchCode(ctx, query, limit)
	return hits, true, err
}

// "no hits" is a claim about the whole repository: an answer that is not
// complete says so instead.
func TestSearchCodeWithoutLinesIsOnlyNoHitsWhenComplete(t *testing.T) {
	foreign := []bitbucket.CodeHit{{Project: "OTHER", Repo: "my-repo", File: "x.go"}}
	const dropped, pages = "hits outside this repository were dropped", "more pages exist"
	for name, tc := range map[string]struct {
		hits    []bitbucket.CodeHit
		more    bool
		outcome string
		says    []string
	}{
		"complete":     {nil, false, toolOK, []string{"no hits"}},
		"foreign":      {foreign, false, toolTruncated, []string{"inconclusive", dropped}},
		"more":         {nil, true, toolTruncated, []string{"inconclusive", pages}},
		"foreign+more": {foreign, true, toolTruncated, []string{"inconclusive", dropped, pages}},
	} {
		t.Run(name, func(t *testing.T) {
			h, ct, _ := contextHarness(t)
			h.bb.searchHits = tc.hits
			if tc.more {
				h.r.bitbucket = morePages{h.bb}
			}
			got := callContext(t, ct, "search_code", map[string]any{"query": "Touch"})
			for _, s := range tc.says {
				if !strings.Contains(got, s) {
					t.Errorf("got %q, want %q in it", got, s)
				}
			}
			if (got == "no hits") != (tc.outcome == toolOK) || strings.Contains(got, "x.go") || lastCall(t, ct).Outcome != tc.outcome {
				t.Errorf("got %q, %+v", got, lastCall(t, ct))
			}
		})
	}
}

// A target is the model's text: a secret in one reaches the search or the
// read, never the log or the record. A Bitbucket error repeats the path.
func TestToolTargetWithholdsSecrets(t *testing.T) {
	const token = "Xk29fLq8Zr41mNv7Tb63"
	const secret = "password=" + token
	h, ct, logs := contextHarness(t)
	h.bb.fileErr["src1:"+secret] = errors.New("GET /raw/" + secret + ": HTTP 500")

	callContext(t, ct, "search_code", map[string]any{"query": secret})
	callContext(t, ct, "read_file", map[string]any{"path": secret})
	// Cut at 200 runes, only the token's start would be left.
	callContext(t, ct, "search_code", map[string]any{"query": strings.Repeat("a ", 92) + secret})

	if len(h.bb.Searches) != 2 || !strings.HasPrefix(h.bb.Searches[0], secret+" ") || !slices.Contains(h.bb.FileReads, "src1:"+secret) {
		t.Errorf("searched %q, read %q, want the real target", h.bb.Searches, h.bb.FileReads)
	}
	for i, c := range ct.Calls() {
		if c.Target != "(withheld)" {
			t.Errorf("call %d recorded as %q", i, c.Target)
		}
	}
	if s := logs.String(); strings.Contains(s, token[:6]) || strings.Count(s, "(withheld)") != 3 || !strings.Contains(s, "error text withheld") {
		t.Errorf("logs:\n%s", s)
	}
}

func TestSearchCodeLineCapAndError(t *testing.T) {
	h, ct, logs := contextHarness(t)
	hit := bitbucket.CodeHit{Project: "PROJ", Repo: "my-repo", File: "b.go"}
	for i := range maxSearchLines + 5 {
		hit.Lines = append(hit.Lines, bitbucket.CodeLine{Line: i + 1, Text: "Touch()"})
	}
	h.bb.searchHits = []bitbucket.CodeHit{hit}
	got := callContext(t, ct, "search_code", map[string]any{"query": "Touch"})
	if n := strings.Count(got, "b.go:"); n != maxSearchLines || lastCall(t, ct).Outcome != toolTruncated || !strings.HasSuffix(got, "[more hits not listed]") {
		t.Errorf("%d lines, %+v: %q", n, lastCall(t, ct), got)
	}
	h.bb.searchErr = errors.New("no search here")
	got = callContext(t, ct, "search_code", map[string]any{"query": "Touch"})
	if got != "the search is not available" || lastCall(t, ct).Outcome != toolError || !strings.Contains(logs.String(), "no search here") {
		t.Errorf("got %q, %+v, logs %s", got, lastCall(t, ct), logs)
	}
	if len(h.bb.Searches) != 2 {
		t.Errorf("a failed search was retried: %v", h.bb.Searches)
	}
}

func TestContextToolLimits(t *testing.T) {
	h, ct, logs := contextHarness(t)
	h.bb.dirs = map[string][]bitbucket.DirEntry{"src1:": {{Name: "a.go"}}}
	for range maxContextSearches {
		callContext(t, ct, "search_code", map[string]any{"query": "Touch"})
	}
	got := callContext(t, ct, "search_code", map[string]any{"query": "Touch"})
	if !strings.Contains(got, "limit of 2 searches") || !strings.Contains(got, "answer with what you have") || lastCall(t, ct).Outcome != toolRefused {
		t.Errorf("3rd search: %q, %+v", got, lastCall(t, ct))
	}
	for len(ct.Calls()) < maxContextToolCalls {
		callContext(t, ct, "list_dir", map[string]any{"path": ""})
		if o := lastCall(t, ct).Outcome; o != toolOK {
			t.Fatalf("call %d: %s", len(ct.Calls()), o)
		}
	}
	dirs := len(h.bb.DirReads)
	for name, args := range map[string]map[string]any{
		"read_file": {"path": "a.go"}, "list_dir": {"path": ""}, "search_code": {"query": "Touch"},
	} {
		got := callContext(t, ct, name, args)
		if !strings.Contains(got, "limit of 12 tool calls") || !strings.Contains(got, "answer with what you have") || lastCall(t, ct).Outcome != toolRefused {
			t.Errorf("%s past the limit: %q, %+v", name, got, lastCall(t, ct))
		}
	}
	if len(h.bb.Searches) != maxContextSearches || len(h.bb.DirReads) != dirs || len(h.bb.FileReads) != 0 {
		t.Errorf("a refused call reached Bitbucket: %v %v %v", h.bb.Searches, h.bb.DirReads, h.bb.FileReads)
	}
	if n := maxContextToolCalls + 3; len(ct.Calls()) != n || strings.Count(logs.String(), "\n") != n {
		t.Errorf("%d calls recorded, want %d; logs:\n%s", len(ct.Calls()), n, logs)
	}
}

// Evidence is exactly the lines returned, by path and number, over several
// calls.
func TestContextToolsEvidence(t *testing.T) {
	h, ct, _ := contextHarness(t)
	h.bb.files["src1:f"] = numbered(10)
	h.bb.searchHits = []bitbucket.CodeHit{{Project: "PROJ", Repo: "my-repo", File: "f", Lines: []bitbucket.CodeLine{{Line: 1, Text: "old text"}}}}
	callContext(t, ct, "read_file", map[string]any{"path": "f", "start_line": 2, "end_line": 3})
	callContext(t, ct, "search_code", map[string]any{"query": "old"})
	callContext(t, ct, "read_file", map[string]any{"path": "f", "start_line": 9})
	callContext(t, ct, "read_file", map[string]any{"path": "a.go", "end_line": 1})
	if want := []string{"line 2", "line 3", "line 9", "line 10", "package a"}; !slices.Equal(ct.EvidenceLines(), want) {
		t.Errorf("evidence = %q, want %q", ct.EvidenceLines(), want)
	}
	read := ct.ReadFiles()
	if want := map[int]string{2: "line 2", 3: "line 3", 9: "line 9", 10: "line 10"}; len(read) != 2 || !maps.Equal(read["f"], want) ||
		!maps.Equal(read["a.go"], map[int]string{1: "package a"}) {
		t.Errorf("read = %v", read)
	}
}

func TestToolTargetIsCut(t *testing.T) {
	_, ct, _ := contextHarness(t)
	callContext(t, ct, "read_file", map[string]any{"path": strings.Repeat("ä", 500)})
	if n := len([]rune(lastCall(t, ct).Target)); n != 200 {
		t.Errorf("target of %d runes", n)
	}
}
