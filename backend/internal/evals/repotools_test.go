package evals

import (
	"context"
	"encoding/json"
	"fmt"
	"go/ast"
	"go/parser"
	"go/token"
	"slices"
	"strconv"
	"strings"
	"testing"

	"github.com/trick77/noergler/internal/diff"
	"github.com/trick77/noergler/internal/inference"
)

func numbered(n int) string {
	var b strings.Builder
	for i := 1; i <= n; i++ {
		fmt.Fprintf(&b, "line %d\n", i)
	}
	return b.String()
}

// repoCase changes a/b.go (fixtureFiles) and leaves repo alone.
func repoCase(repo ...RepoFile) Case {
	c := oneCase(seeded)[0]
	c.Repo = repo
	cases, _ := WithTools([]Case{c}, countStub)
	return cases[0]
}

func callTool(t *testing.T, tools []inference.MentionTool, name string, args map[string]any) string {
	t.Helper()
	raw, err := json.Marshal(args)
	if err != nil {
		t.Fatal(err)
	}
	i := slices.IndexFunc(tools, func(tool inference.MentionTool) bool { return tool.Name == name })
	if i < 0 {
		t.Fatalf("no tool %s", name)
	}
	return tools[i].Run(context.Background(), string(raw))
}

func TestRepoTools_ReadFile(t *testing.T) {
	rt := newRepoTools(repoCase(
		RepoFile{"x/short.go", "one\r\ntwo\nthree\n"},
		RepoFile{"x/long.txt", numbered(maxReadLines + 5)},
		RepoFile{"x/wide.txt", strings.Repeat(strings.Repeat("w", 400)+"\n", 40)},
		RepoFile{"x/huge.txt", strings.Repeat("h", maxToolResultTokens*bytesPerTokenCeiling+1)},
		RepoFile{"x/empty.txt", ""},
	))
	long := callTool(t, rt.Tools(), readFileTool, map[string]any{"path": "x/long.txt"})
	if !strings.HasPrefix(long, "x/long.txt (lines 1-400 of 405)\n1\tline 1\n") || !strings.HasSuffix(long, "\n400\tline 400\n[the file goes on at line 401]") {
		t.Errorf("400-line cap: %.60q ... %q", long, long[len(long)-50:])
	}
	// 400 bytes a line at countStub's four bytes a token: about 24 lines fit.
	wide := callTool(t, rt.Tools(), readFileTool, map[string]any{"path": "x/wide.txt"})
	if kept := len(rt.read["x/wide.txt"]); countStub(wide) > maxToolResultTokens || kept < 20 || kept >= 40 ||
		!strings.HasSuffix(wide, fmt.Sprintf("\n[cut at line %d: ask for a later range to read on]", kept+1)) {
		t.Errorf("token cut: %d tokens, %d lines recorded, ends %q", countStub(wide), kept, wide[len(wide)-60:])
	}

	for _, tt := range []struct {
		args                  map[string]any
		want, target, outcome string
	}{
		{map[string]any{"path": "/x/short.go", "start_line": 2}, "x/short.go (lines 2-3 of 3)\n2\ttwo\n3\tthree", "x/short.go:2-", toolOK},
		{map[string]any{"path": "x/short.go", "end_line": 1}, "x/short.go (lines 1-1 of 3)\n1\tone\n[the file goes on at line 2]", "x/short.go:1-1", toolOK},
		{map[string]any{"path": "x/short.go", "start_line": 9}, "the file has 3 line(s): start_line 9 is past its end", "x/short.go:9-", toolOK},
		{map[string]any{"path": "x/short.go", "start_line": 3, "end_line": 2}, "end_line is before start_line", "x/short.go:3-2", toolRefused},
		{map[string]any{"path": "x/empty.txt"}, "the file is empty", "x/empty.txt", toolOK},
		{map[string]any{"path": "x/huge.txt"}, "x/huge.txt: line 1 of 1 alone is too long to show\n[cut at line 1: ask for a range after it to read on]", "x/huge.txt", toolTruncated},
		{map[string]any{"path": "x"}, "no such file at the PR's head", "x", toolNotFound},
		{map[string]any{"path": "../x"}, badToolPath, "../x", toolRefused},
		{map[string]any{"path": 7}, badToolArguments, "", toolRefused},
		{map[string]any{"path": "a/b.go"}, "This file is shown in full in the prompt above; read it there.", "a/b.go", toolShown},
	} {
		if got := callTool(t, rt.Tools(), readFileTool, tt.args); got != tt.want {
			t.Errorf("%v = %q, want %q", tt.args, got, tt.want)
		}
		if call := rt.calls[len(rt.calls)-1]; call.Target != tt.target || call.Outcome != tt.outcome || call.Tokens != countStub(tt.want) {
			t.Errorf("%v recorded as %+v, want %s %s", tt.args, call, tt.target, tt.outcome)
		}
	}
	// What a refused, shown or cut-to-nothing read left behind.
	if got := rt.read["x/short.go"]; len(got) != 3 || got[1] != "one" || got[3] != "three" || rt.read["x/huge.txt"] != nil || rt.read["a/b.go"] != nil {
		t.Errorf("lines read = %v", rt.read)
	}
}

func TestRepoTools_ListDir(t *testing.T) {
	many := make([]RepoFile, maxDirEntries+1)
	for i := range many {
		many[i] = RepoFile{Path: fmt.Sprintf("many/f%03d", i)}
	}
	rt := newRepoTools(repoCase(append(many, RepoFile{"a/z/deep.go", "x"}, RepoFile{"go.mod", "x"})...))
	for path, want := range map[string]string{
		"":        "a/\ngo.mod\nmany/\nother/",
		"a":       "b.go\nz/",
		"a/z/":    "deep.go",
		"go.mod":  "that is a file: use read_file",
		"a/b.go":  "that is a file: use read_file",
		"nowhere": "no such directory at the PR's head",
		"a/..":    badToolPath,
	} {
		if got := callTool(t, rt.Tools(), listDirTool, map[string]any{"path": path}); got != want {
			t.Errorf("list %q = %q, want %q", path, got, want)
		}
	}
	got := callTool(t, rt.Tools(), listDirTool, map[string]any{"path": "many"})
	if lines := strings.Split(got, "\n"); len(lines) != maxDirEntries+1 || lines[maxDirEntries] != "[more entries not listed]" {
		t.Errorf("%d lines, last %q", len(lines), lines[len(lines)-1])
	}
	if last := rt.calls[len(rt.calls)-1]; last.Outcome != toolTruncated {
		t.Errorf("a cut listing recorded as %+v", last)
	}
}

// The search is the default branch's: the changed files are not in it, and
// what it returns is never something the model read.
func TestRepoTools_SearchCode(t *testing.T) {
	repo := []RepoFile{
		{"b.go", "Touch()\nTouched()\ntouch()\nx.Touch\n"},
		{"a.go", "retouch Touch_all\n\tgo Touch (y)\n"},
		{"many.txt", strings.Repeat("often\n", maxSearchLines+1)},
	}
	search := func(rt *repoTools, query string) string {
		return callTool(t, rt.Tools(), searchCodeTool, map[string]any{"query": query})
	}
	rt := newRepoTools(repoCase(repo...))
	want := searchHeading + "\na.go:2: \tgo Touch (y)\nb.go:1: Touch()\nb.go:4: x.Touch"
	if got := search(rt, `"Touch(" AND repo:other`); got != want {
		t.Errorf("search = %q, want %q", got, want)
	}
	if got := search(rt, "stmt10"); got != "no hits" {
		t.Errorf("a line of a changed file was found: %q", got)
	}
	if got := search(rt, "Touch"); got != "refused: the limit of 2 searches is reached; answer with what you have" {
		t.Errorf("third search = %q", got)
	}
	if len(rt.read) != 0 {
		t.Errorf("a hit counts as read: %v", rt.read)
	}

	rt = newRepoTools(repoCase(repo...))
	if got := search(rt, "repo:x ( )"); got != "the query names nothing to search for" || rt.searches != 0 {
		t.Errorf("empty query = %q, %d search(es) used", got, rt.searches)
	}
	got := strings.Split(search(rt, "often"), "\n")
	if len(got) != maxSearchLines+2 || got[len(got)-1] != "[more hits not listed]" {
		t.Errorf("%d lines, last %q", len(got), got[len(got)-1])
	}
}

func TestRepoTools_CallLimit(t *testing.T) {
	rt := newRepoTools(repoCase(RepoFile{"x.go", "x"}))
	for range maxContextToolCalls {
		callTool(t, rt.Tools(), listDirTool, map[string]any{"path": ""})
	}
	got := callTool(t, rt.Tools(), readFileTool, map[string]any{"path": "x.go"})
	if got != "refused: the limit of 12 tool calls is reached; answer with what you have" || len(rt.read) != 0 {
		t.Errorf("call 13 = %q, read %v", got, rt.read)
	}
	if last := rt.calls[maxContextToolCalls]; last.Target != "x.go" || last.Outcome != toolRefused {
		t.Errorf("call 13 recorded as %+v", last)
	}
}

// The tools are a copy: production's hang on a Reviewer and its Bitbucket.
// So every limit both files name is the same, the tool definitions are, and
// no text here is one production does not send.
func TestRepoTools_MatchProduction(t *testing.T) {
	prodConsts, prodTools, prodTexts := toolSource(t, "../review/contexttools.go")
	consts, tools, texts := toolSource(t, "repotools.go")
	shared := 0
	for name, value := range consts {
		if want, ok := prodConsts[name]; ok {
			shared++
			if value != want {
				t.Errorf("%s = %s, production has %s", name, value, want)
			}
		}
	}
	if shared < 18 {
		t.Errorf("only %d constants shared with production: renamed there?", shared)
	}
	if len(tools) == 0 || !slices.Equal(tools, prodTools) {
		t.Errorf("tool definitions differ:\n%q\nproduction:\n%q", tools, prodTools)
	}
	for text := range texts {
		if !prodTexts[text] {
			t.Errorf("%q is not a text of production's tools", text)
		}
	}
}

// toolSource is a tools file's constants, the literals of its Tools method in
// order, and every text a method of the tools holds.
func toolSource(t *testing.T, file string) (consts map[string]string, tools []string, texts map[string]bool) {
	t.Helper()
	f, err := parser.ParseFile(token.NewFileSet(), file, nil, 0)
	if err != nil {
		t.Fatal(err)
	}
	consts, texts = map[string]string{}, map[string]bool{}
	for _, d := range f.Decls {
		if gen, ok := d.(*ast.GenDecl); ok && gen.Tok == token.CONST {
			for _, s := range gen.Specs {
				v := s.(*ast.ValueSpec)
				if lit, ok := v.Values[0].(*ast.BasicLit); ok {
					consts[v.Names[0].Name] = lit.Value
				}
			}
		}
		fn, ok := d.(*ast.FuncDecl)
		if !ok || fn.Recv == nil || !slices.Contains([]string{"Tools", "tool", "readFile", "listDir", "searchCode"}, fn.Name.Name) {
			continue
		}
		ast.Inspect(fn.Body, func(n ast.Node) bool {
			lit, ok := n.(*ast.BasicLit)
			if !ok || lit.Kind != token.STRING {
				return true
			}
			text, _ := strconv.Unquote(lit.Value)
			if fn.Name.Name == "Tools" {
				tools = append(tools, text)
			}
			if strings.Contains(strings.TrimSpace(text), " ") {
				texts[text] = true
			}
			return true
		})
	}
	return consts, tools, texts
}

// toolReviewer answers with fixed findings after reading path, when it is
// offered the tools; it keeps the last request.
type toolReviewer struct {
	t    *testing.T
	path string
	resp inference.ParsedReview
	req  inference.ReviewRequest
}

func (r *toolReviewer) Review(_ context.Context, req inference.ReviewRequest) inference.ReviewResult {
	r.req = req
	cost := func(n int64) inference.CallCost {
		return inference.CallCost{NanoUSD: &n, PromptTokens: 100, CachedTokens: 10, CompletionTokens: 20}
	}
	rounds := []inference.CallCost{cost(1_000_000)}
	if len(req.Tools) > 0 && r.path != "" {
		callTool(r.t, req.Tools, readFileTool, map[string]any{"path": r.path})
		rounds = append(rounds, cost(2_000_000))
	}
	return inference.ReviewResult{Review: r.resp, Rounds: rounds, Cost: inference.SumCosts(rounds)}
}

// Only a case with a repo, and only on a run with the option, gets the tools
// and the prompt's block on them.
func TestRun_ToolsGoToRepoCasesOnly(t *testing.T) {
	const tmpl = "{context_tools}{files}"
	plain := oneCase(seeded)[0]
	repo := plain
	repo.Repo = []RepoFile{{"x.go", "x"}}
	on, offered := WithTools([]Case{plain, repo}, countStub)
	if offered != 1 {
		t.Errorf("offered on %d case(s), want 1", offered)
	}
	for name, tt := range map[string]struct {
		c    Case
		want bool
	}{
		"off": {repo, false}, "on": {on[1], true}, "on, no repo": {on[0], false},
	} {
		r := &toolReviewer{t: t}
		res := runOne(tt.c, r).Results[0]
		assembled := assemble(tmpl, tt.c, countStub).Prompt
		if got := strings.Contains(assembled, "## Reading more code"); got != tt.want {
			t.Errorf("%s: tools block %v, want %v", name, got, tt.want)
		}
		var names []string
		for _, tool := range r.req.Tools {
			names = append(names, tool.Name)
			if tool.Worker {
				t.Errorf("%s: %s is a worker tool", name, tool.Name)
			}
		}
		want, headroom := []string(nil), 0
		if tt.want {
			want, headroom = []string{readFileTool, listDirTool, searchCodeTool}, inference.ContextToolHeadroomTokens
		}
		if !slices.Equal(names, want) || r.req.ToolHeadroom != headroom || (res.Tools != nil) != tt.want {
			t.Errorf("%s: tools %v, headroom %d, recorded %+v", name, names, r.req.ToolHeadroom, res.Tools)
		}
	}
}

// Some rounds' tokens are not the review's.
func TestTokensOf_NeedsEveryRound(t *testing.T) {
	said, silent := inference.CallCost{CompletionTokens: 20}, inference.CallCost{}
	for name, tt := range map[string]struct {
		rounds []inference.CallCost
		err    error
		want   bool
	}{
		"every round":       {rounds: []inference.CallCost{said, said}, want: true},
		"a silent round":    {rounds: []inference.CallCost{said, silent}},
		"a round that hung": {rounds: []inference.CallCost{said}, err: context.DeadlineExceeded},
		"no round":          {},
	} {
		got := tokensOf(inference.ReviewResult{Rounds: tt.rounds, Err: tt.err, Cost: inference.SumCosts(tt.rounds)})
		if (got != nil) != tt.want || (got != nil && got.Output != 40) {
			t.Errorf("%s: tokens = %+v", name, got)
		}
	}
}

// A line read_file returned is evidence, and holds a pre-existing claim on
// its file; the same quotes without the read are dropped, as in production.
func TestRun_ReadLinesAreEvidence(t *testing.T) {
	c := repoCase(RepoFile{"store.go", "package store\n\treturn nil, nil\n"})
	f := finding("a/b.go", 11, "u is nil for a missing user")
	f.Evidence = append(f.Evidence, "return nil, nil")
	resp := inference.ParsedReview{
		Findings: []inference.ReviewFinding{f},
		PreExisting: []inference.PreExistingBug{{File: "store.go", Line: 2, Headline: "No error",
			Explanation: "A missing user is no error.", Evidence: []string{"return nil, nil"}}},
	}

	score := runOne(c, &toolReviewer{t: t, path: "store.go", resp: resp})
	r := score.Results[0]
	if score.Caught != 1 || len(r.Dropped) != 0 || len(r.PreExisting) != 1 {
		t.Errorf("read: caught %d, dropped %v, pre-existing %v (%v)", score.Caught, r.Dropped, r.PreExisting, r.PreExistingDropped)
	}
	want := ToolCall{Tool: readFileTool, Target: "store.go", Outcome: toolOK}
	if r.Tools == nil || r.Tools.Rounds != 2 || len(r.Tools.Calls) != 1 || r.Tools.Calls[0].Tool != want.Tool ||
		r.Tools.Calls[0].Target != want.Target || r.Tools.Calls[0].Outcome != want.Outcome {
		t.Errorf("tool use = %+v", r.Tools)
	}
	if r.CostNanoUSD == nil || *r.CostNanoUSD != 3_000_000 || score.CostNanoUSD == nil || *score.CostNanoUSD != 3_000_000 {
		t.Errorf("cost = %v / %v, want both rounds", r.CostNanoUSD, score.CostNanoUSD)
	}
	if r.Tokens == nil || *r.Tokens != (Tokens{Input: 200, Cached: 20, Output: 40}) {
		t.Errorf("tokens = %+v, want both rounds", r.Tokens)
	}
	score.Tools = true
	var out strings.Builder
	score.Report(&out)
	for _, line := range []string{"TOOLS  2 round(s): read_file store.go (ok)", "tools on for 1 of 1 case(s), 1 tool call(s), cost $0.0030"} {
		if !strings.Contains(out.String(), line) {
			t.Errorf("report lacks %q:\n%s", line, out.String())
		}
	}

	score = runOne(c, &toolReviewer{t: t, resp: resp})
	if r := score.Results[0]; score.Caught != 0 || len(r.Dropped) != 1 || len(r.PreExisting) != 0 {
		t.Errorf("not read: caught %d, dropped %v, pre-existing %v", score.Caught, r.Dropped, r.PreExisting)
	}
}

func TestRunSampled_CountsEveryRound(t *testing.T) {
	c := repoCase(RepoFile{"store.go", "x\n"})
	s := RunSampled(context.Background(), &toolReviewer{t: t, path: "store.go"}, "{files}", []Case{c}, countStub, MinSamples, 1, nil)
	s.Tools = true
	if cost := s.Cases[0].Samples[0].Cost.NanoUSD; cost == nil || *cost != 3_000_000 {
		t.Errorf("sample cost = %v, want both rounds", cost)
	}
	var out strings.Builder
	s.Report(&out)
	if !strings.Contains(out.String(), "c#3 2 round(s): read_file store.go (ok), $0.0030") {
		t.Errorf("report lacks the tool use:\n%s", out.String())
	}
}

func TestLoadCorpusCase_RefusesARepoTheToolsCannotServe(t *testing.T) {
	load := func(fetched bool, repo string) error {
		_, err := loadCorpusCase("corpus/c.json", fmt.Appendf(nil,
			`{"name":"c","files":[{"path":"a.go","content_fetched":%v}],"repo":[%s]}`, fetched, repo))
		return err
	}
	for repo, why := range map[string]string{
		`{"path":"a.go"}`:                 "changed by the case",
		`{"path":"b.go"},{"path":"b.go"}`: "listed twice",
		`{"path":"/b.go"}`:                "not a path",
		`{"path":""}`:                     "not a path",
	} {
		if err := load(true, repo); err == nil || !strings.Contains(err.Error(), why) {
			t.Errorf("%s: err = %v, want %q", repo, err, why)
		}
	}
	if err := load(false, `{"path":"b.go"}`); err == nil || !strings.Contains(err.Error(), "content_fetched") {
		t.Errorf("err = %v, want the unshown file refused", err)
	}
	if err := load(true, `{"path":"b.go"}`); err != nil {
		t.Errorf("a good repo refused: %v", err)
	}
}

// A repo case comes as a pair that only the first repo file tells apart: the
// prompt, tools or not, must not give away which of the two it is.
func TestCorpus_RepoCasesAreTwins(t *testing.T) {
	type twin struct {
		seeded, clean int
		deciding      map[string]bool
	}
	twins := map[string]*twin{}
	for _, c := range testCorpus(t) {
		if len(c.Repo) == 0 {
			continue
		}
		if len(c.References) > 0 {
			t.Errorf("%s: references would show the answer without the tools", c.Name)
		}
		rest, err := json.Marshal([]any{c.Files, c.Repo[0].Path, c.Repo[1:]})
		if err != nil {
			t.Fatal(err)
		}
		w := twins[string(rest)]
		if w == nil {
			w = &twin{deciding: map[string]bool{}}
			twins[string(rest)] = w
		}
		w.deciding[c.Repo[0].Content] = true
		if len(c.Expected) > 0 {
			w.seeded++
		} else {
			w.clean++
		}
		// Every shown line is quotable, so the pair rests on what is not one.
		if _, shown := diff.BuildAnchorIndex(c.Files)[c.Repo[0].Path]; shown {
			t.Errorf("%s: %s is in the prompt", c.Name, c.Repo[0].Path)
		}
	}
	if len(twins) < 3 {
		t.Errorf("%d pairs, want at least 3", len(twins))
	}
	for _, w := range twins {
		if w.seeded != 1 || w.clean != 1 || len(w.deciding) != 2 {
			t.Errorf("not a pair: %d seeded, %d clean, %d versions of the deciding file", w.seeded, w.clean, len(w.deciding))
		}
	}
}
