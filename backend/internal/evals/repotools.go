package evals

import (
	"context"
	"encoding/json"
	"fmt"
	"maps"
	"path"
	"regexp"
	"slices"
	"strings"
	"unicode"

	"github.com/trick77/noergler/internal/diff"
	"github.com/trick77/noergler/internal/inference"
	"github.com/trick77/noergler/internal/lang"
)

// The limits, texts and formats below are review.contextTools', which is
// bound to a Reviewer and its Bitbucket: a run must offer the tools
// production offers, or it measures others. TestRepoTools_MatchProduction
// reads both files and fails when they drift.
const (
	maxContextToolCalls = 12
	maxContextSearches  = 2
	maxToolResultTokens = 2500
	maxReadLines        = 400
	maxDirEntries       = 200
	maxSearchLines      = 20
	contextTextRunes    = 200
)

// bytesPerTokenCeiling is review's: length is checked before tokenizing.
const bytesPerTokenCeiling = 8

const (
	toolOK        = "ok"
	toolTruncated = "truncated"
	toolShown     = "shown"
	toolNotFound  = "not_found"
	toolRefused   = "refused"
)

const (
	readFileTool   = "read_file"
	listDirTool    = "list_dir"
	searchCodeTool = "search_code"
)

const (
	badToolArguments = "the arguments do not match the tool's schema"
	badToolPath      = "not a path in the repository: give it from the repository's root, with forward slashes and without \"..\""
	searchHeading    = "Hits from the default branch, not this PR's head: where to look only, never quote them; read the file with read_file."
)

// RepoFile is a file of the repository the PR does not change, as it stands
// at the head.
type RepoFile struct {
	Path    string `json:"path"`
	Content string `json:"content"`
}

// ToolCall is the record of one call.
type ToolCall struct {
	Tool    string // read_file, list_dir, search_code
	Target  string // the path (with :start-end when given) or the query
	Outcome string // ok, truncated, shown, not_found, refused
	Tokens  int    // size of the result handed to the model
}

func (c ToolCall) String() string { return c.Tool + " " + c.Target + " (" + c.Outcome + ")" }

// WithTools has every case that carries a `repo` reviewed with the read
// tools, and says how many those are. The rest run as before.
func WithTools(cases []Case, count inference.CountFunc) ([]Case, int) {
	out := slices.Clone(cases)
	offered := 0
	for i := range out {
		if len(out[i].Repo) > 0 {
			out[i].toolCount = count
			offered++
		}
	}
	return out, offered
}

// repoTools are the read tools of one review of one case. The review's tool
// loop runs them one after the other, so nothing is locked.
type repoTools struct {
	count inference.CountFunc
	// repo is what the PR leaves alone, in path order; shown the changed
	// files, whose content is in the prompt.
	repo  []RepoFile
	shown map[string]bool

	searches int
	calls    []ToolCall
	read     map[string]map[int]string
}

func newRepoTools(c Case) *repoTools {
	t := &repoTools{count: c.toolCount, repo: slices.Clone(c.Repo), shown: map[string]bool{}, read: map[string]map[int]string{}}
	slices.SortFunc(t.repo, func(a, b RepoFile) int { return strings.Compare(a.Path, b.Path) })
	for _, f := range c.Files {
		t.shown[f.Path] = true
	}
	return t
}

// toolAnswer is what one call came to.
type toolAnswer struct{ target, text, outcome string }

// Tools are production's three, by name, schema and description. Not worker
// tools: nothing here calls Bitbucket.
func (t *repoTools) Tools() []inference.MentionTool {
	str := func(description string) map[string]any {
		return map[string]any{"type": "string", "description": description}
	}
	line := func(description string) map[string]any {
		return map[string]any{"type": "integer", "minimum": 1, "description": description}
	}
	schema := func(required string, properties map[string]any) map[string]any {
		return map[string]any{
			"type":                 "object",
			"additionalProperties": false,
			"required":             []any{required},
			"properties":           properties,
		}
	}
	return []inference.MentionTool{
		{
			Name: readFileTool,
			Description: fmt.Sprintf("Read a text file of this pull request's repository at the PR's head commit, "+
				"with line numbers, at most %d lines a call. Use it for code the prompt does not show.", maxReadLines),
			Parameters: schema("path", map[string]any{
				"path":       str("The file's path from the repository's root."),
				"start_line": line("The first line to read; 1 when left out."),
				"end_line":   line("The last line to read, inclusive."),
			}),
			Run: t.tool(readFileTool, t.readFile),
		},
		{
			Name: listDirTool,
			Description: "List one directory of this pull request's repository at the PR's head commit. " +
				"Directories end in a slash.",
			Parameters: schema("path", map[string]any{
				"path": str("The directory's path from the repository's root; empty for the root."),
			}),
			Run: t.tool(listDirTool, t.listDir),
		},
		{
			Name: searchCodeTool,
			Description: fmt.Sprintf("Search this repository's code for a word or name, at most %d searches in all. "+
				"It searches the default branch, not the PR's head: use it to find where to look, then read "+
				"the file with read_file.", maxContextSearches),
			Parameters: schema("query", map[string]any{
				"query": str("The words or names to find."),
			}),
			Run: t.tool(searchCodeTool, t.searchCode),
		},
	}
}

// applyReads adds what the model read to a review's index, as production's
// post does: quotable as evidence, never an anchor. The index it returns is
// for the pre-existing claims, where a file read counts as a file shown.
func (t *repoTools) applyReads(idx diff.AnchorIndex) diff.AnchorIndex {
	var lines []string
	for _, file := range t.read {
		for _, text := range file {
			lines = append(lines, text)
		}
	}
	idx.AddContextLines(lines)
	return idx.WithReadLines(t.read)
}

// tool wraps one tool with the call limit and the record. run gets limited
// true past the limit: it then only names its target.
func (t *repoTools) tool(name string, run func(args string, limited bool) toolAnswer) func(context.Context, string) string {
	return func(_ context.Context, args string) string {
		limited := len(t.calls) >= maxContextToolCalls
		a := run(args, limited)
		if limited {
			a.outcome = toolRefused
			a.text = fmt.Sprintf("refused: the limit of %d tool calls is reached; answer with what you have", maxContextToolCalls)
		}
		t.calls = append(t.calls, ToolCall{Tool: name, Target: toolTarget(a.target), Outcome: a.outcome, Tokens: t.count(a.text)})
		return a.text
	}
}

func toolTarget(s string) string {
	s = strings.Map(func(c rune) rune {
		if unicode.IsControl(c) {
			return ' '
		}
		return c
	}, s)
	return lang.TruncateRunes(s, contextTextRunes)
}

func parseToolArgs(args string, into any) error {
	if strings.TrimSpace(args) == "" {
		return nil
	}
	return json.Unmarshal([]byte(args), into)
}

// cleanToolPath is a path argument from the repository's root, "" being the
// root itself; ok is false for one that is no such path.
func cleanToolPath(p string) (clean string, ok bool) {
	p = strings.TrimSpace(p)
	if strings.ContainsAny(p, "\\\x00") || slices.Contains(strings.Split(p, "/"), "..") {
		return "", false
	}
	return strings.TrimPrefix(path.Clean("/"+p), "/"), true
}

func (t *repoTools) readFile(args string, limited bool) toolAnswer {
	var in struct {
		Path  string `json:"path"`
		Start *int   `json:"start_line"`
		End   *int   `json:"end_line"`
	}
	if parseToolArgs(args, &in) != nil {
		return toolAnswer{outcome: toolRefused, text: badToolArguments}
	}
	p, ok := cleanToolPath(in.Path)
	a := toolAnswer{target: p}
	if !ok {
		a.target = in.Path
	}
	start := 1
	if in.Start != nil {
		start = max(1, *in.Start)
	}
	switch {
	case in.End != nil:
		a.target += fmt.Sprintf(":%d-%d", start, *in.End)
	case in.Start != nil:
		a.target += fmt.Sprintf(":%d-", start)
	}
	i := slices.IndexFunc(t.repo, func(f RepoFile) bool { return f.Path == p })
	switch {
	case limited:
		return a
	case !ok || p == "":
		a.outcome, a.text = toolRefused, badToolPath
		return a
	case in.End != nil && *in.End < start:
		a.outcome, a.text = toolRefused, "end_line is before start_line"
		return a
	case t.shown[p]:
		a.outcome, a.text = toolShown, "This file is shown in full in the prompt above; read it there."
		return a
	case i < 0:
		a.outcome, a.text = toolNotFound, "no such file at the PR's head"
		return a
	case t.repo[i].Content == "":
		a.outcome, a.text = toolOK, "the file is empty"
		return a
	}

	all := fileLines(t.repo[i].Content)
	if start > len(all) {
		a.outcome, a.text = toolOK, fmt.Sprintf("the file has %d line(s): start_line %d is past its end", len(all), start)
		return a
	}
	end := min(len(all), start-1+maxReadLines)
	if in.End != nil {
		end = min(end, *in.End)
	}
	lines := make([]string, 0, end-start+1)
	for n := start; n <= end; n++ {
		lines = append(lines, fmt.Sprintf("%d\t%s", n, all[n-1]))
	}
	text, kept := t.fit(lines, func(kept int) string {
		next := start + kept
		if kept == 0 {
			return fmt.Sprintf("%s: line %d of %d alone is too long to show\n[cut at line %d: ask for a range after it to read on]",
				p, next, len(all), next)
		}
		out := fmt.Sprintf("%s (lines %d-%d of %d)\n%s", p, start, next-1, len(all), strings.Join(lines[:kept], "\n"))
		switch {
		case kept < len(lines):
			out += fmt.Sprintf("\n[cut at line %d: ask for a later range to read on]", next)
		case end < len(all):
			out += fmt.Sprintf("\n[the file goes on at line %d]", next)
		}
		return out
	})
	if kept > 0 && t.read[p] == nil {
		t.read[p] = map[int]string{}
	}
	for n := start; n < start+kept; n++ {
		t.read[p][n] = all[n-1]
	}
	a.text, a.outcome = text, cutOutcome(kept < len(lines))
	return a
}

// fileLines are a file's lines, without the CR of a CRLF file.
func fileLines(content string) []string {
	lines := strings.Split(strings.TrimSuffix(content, "\n"), "\n")
	for i, l := range lines {
		lines[i] = strings.TrimSuffix(l, "\r")
	}
	return lines
}

// listDir lists the case's files, the changed ones included: the whole
// repository as far as the case knows it.
func (t *repoTools) listDir(args string, limited bool) toolAnswer {
	var in struct {
		Path string `json:"path"`
	}
	if parseToolArgs(args, &in) != nil {
		return toolAnswer{outcome: toolRefused, text: badToolArguments}
	}
	p, ok := cleanToolPath(in.Path)
	a := toolAnswer{target: p}
	switch {
	case !ok:
		a.target = in.Path
	case p == "":
		a.target = "/"
	}
	if limited {
		return a
	}
	if !ok {
		a.outcome, a.text = toolRefused, badToolPath
		return a
	}
	paths := slices.Collect(maps.Keys(t.shown))
	for _, f := range t.repo {
		paths = append(paths, f.Path)
	}
	prefix := ""
	if p != "" {
		prefix = p + "/"
	}
	var lines []string
	for _, f := range paths {
		rest, below := strings.CutPrefix(f, prefix)
		if !below {
			continue
		}
		if dir, _, nested := strings.Cut(rest, "/"); nested {
			rest = dir + "/"
		}
		lines = append(lines, rest)
	}
	slices.Sort(lines)
	lines = slices.Compact(lines)
	switch {
	case slices.Contains(paths, p):
		a.outcome, a.text = toolRefused, "that is a file: use read_file"
		return a
	case len(lines) == 0:
		a.outcome, a.text = toolNotFound, "no such directory at the PR's head"
		return a
	}
	more := len(lines) > maxDirEntries
	if more {
		lines = lines[:maxDirEntries]
	}
	text, kept := t.fit(lines, func(kept int) string {
		out := strings.Join(lines[:kept], "\n")
		if more || kept < len(lines) {
			out += "\n[more entries not listed]"
		}
		return out
	})
	a.text, a.outcome = text, cutOutcome(more || kept < len(lines))
	return a
}

// scopeModifier is a scope the model wrote into its query; production sets
// its own.
var scopeModifier = regexp.MustCompile(`(^|[\s\p{Zs}(])(?:NOT[\s\p{Zs}]+)?-?(?i:project|repo):(?:"[^"]*"|[^\s\p{Zs}()"]*)`)

// searchTerms are the words of a query without a scope, an operator or the
// punctuation around them.
func searchTerms(query string) []string {
	var terms []string
	for _, w := range strings.Fields(scopeModifier.ReplaceAllString(query, "$1")) {
		if w == "AND" || w == "OR" || w == "NOT" {
			continue
		}
		w = strings.TrimFunc(w, func(c rune) bool { return c != '_' && !unicode.IsLetter(c) && !unicode.IsDigit(c) })
		if w != "" {
			terms = append(terms, w)
		}
	}
	return terms
}

// searchCode stands for Bitbucket's index, on purpose no more than this: a
// line of `repo` is a hit when it holds any word of the query, whole and in
// that case. No ranking, no operators, no file names, no lines around a hit.
// Over `repo` only: it is the default branch, which the PR's changes are not
// on yet. Its lines are never evidence.
func (t *repoTools) searchCode(args string, limited bool) toolAnswer {
	var in struct {
		Query string `json:"query"`
	}
	if parseToolArgs(args, &in) != nil {
		return toolAnswer{outcome: toolRefused, text: badToolArguments}
	}
	terms := searchTerms(in.Query)
	a := toolAnswer{target: strings.Join(terms, " ")}
	switch {
	case limited:
		return a
	case len(terms) == 0:
		a.target = in.Query
		a.outcome, a.text = toolRefused, "the query names nothing to search for"
		return a
	case t.searches >= maxContextSearches:
		a.outcome = toolRefused
		a.text = fmt.Sprintf("refused: the limit of %d searches is reached; answer with what you have", maxContextSearches)
		return a
	}
	t.searches++
	for i, term := range terms {
		terms[i] = regexp.QuoteMeta(term)
	}
	word := regexp.MustCompile(`(?:^|[^\pL\pN_])(?:` + strings.Join(terms, "|") + `)(?:$|[^\pL\pN_])`)
	var lines []string
	for _, f := range t.repo {
		for i, l := range fileLines(f.Content) {
			if word.MatchString(l) {
				lines = append(lines, fmt.Sprintf("%s:%d: %s", f.Path, i+1, lang.TruncateRunes(l, contextTextRunes)))
			}
		}
	}
	if len(lines) == 0 {
		a.outcome, a.text = toolOK, "no hits"
		return a
	}
	more := len(lines) > maxSearchLines
	if more {
		lines = lines[:maxSearchLines]
	}
	text, kept := t.fit(lines, func(kept int) string {
		out := strings.Join(append([]string{searchHeading}, lines[:kept]...), "\n")
		if more || kept < len(lines) {
			out += "\n[more hits not listed]"
		}
		return out
	})
	a.text, a.outcome = text, cutOutcome(more || kept < len(lines))
	return a
}

func cutOutcome(cut bool) string {
	if cut {
		return toolTruncated
	}
	return toolOK
}

// fit renders as many leading lines as stay under maxToolResultTokens, and
// how many those are. render builds the whole result for that many.
func (t *repoTools) fit(lines []string, render func(kept int) string) (string, int) {
	const maxBytes = maxToolResultTokens * bytesPerTokenCeiling
	fits := func(s string) bool { return len(s) <= maxBytes && t.count(s) <= maxToolResultTokens }
	if whole := render(len(lines)); fits(whole) {
		return whole, len(lines)
	}
	// Line by line first, so the whole is not counted once per dropped line.
	kept, used := 0, 0
	for kept < len(lines) && len(lines[kept]) <= maxBytes {
		if used += t.count(lines[kept] + "\n"); used > maxToolResultTokens {
			break
		}
		kept++
	}
	for kept = min(kept, len(lines)-1); kept > 0; kept-- {
		if s := render(kept); fits(s) {
			return s, kept
		}
	}
	return render(0), 0
}
