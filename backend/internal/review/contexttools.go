package review

import (
	"context"
	"errors"
	"fmt"
	"maps"
	"net/http"
	"path"
	"regexp"
	"slices"
	"strings"
	"sync"
	"unicode"

	"github.com/trick77/noergler/internal/bitbucket"
	"github.com/trick77/noergler/internal/inference"
	"github.com/trick77/noergler/internal/lang"
	"github.com/trick77/ship/kit/logging"
)

// These bound what one review or mention can read, and so what it can cost:
// each call holds the single Bitbucket worker, and each result is paid for
// as input again in every later round. The gateway side reserves room for
// maxToolResultTokens per result (inference.ContextToolHeadroomTokens).
const (
	// maxContextToolCalls caps the calls of one contextTools value, refused
	// ones included.
	maxContextToolCalls = 12
	// maxContextSearches caps its code searches: never a burst of them
	// (user, 2026-11-20).
	maxContextSearches = 2
	// maxToolResultTokens caps one result, cut at a whole line.
	maxToolResultTokens = 2500
	// maxReadLines caps the range of one read_file.
	maxReadLines = 400
	// maxDirEntries caps the entries of one list_dir.
	maxDirEntries = 200
	// maxSearchLines caps the lines of one search_code.
	maxSearchLines = 20
)

// contextSearchFiles is how many files one search may return, one request.
const contextSearchFiles = 25

// contextTextRunes caps a search hit's text and a recorded target.
const contextTextRunes = 200

// fileMemoMax and fileMemoMaxBytes bound fileMemo by files and by content
// held: past either the memo starts over (files are read again, nothing
// more).
const (
	fileMemoMax      = 1000
	fileMemoMaxBytes = 16 << 20
)

// What a context tool call came to.
const (
	toolOK        = "ok"
	toolTruncated = "truncated"
	toolShown     = "shown"
	toolNotFound  = "not_found"
	toolRefused   = "refused"
	toolError     = "error"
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
	// searchInconclusive takes the reason.
	searchInconclusive = "inconclusive: %s. This does not show that the code has no such use."
)

// contextTools are the read tools of one review or one mention: the PR's
// repository at one commit, nothing else. Project, repo and commit are the
// webhook's, never a model argument.
//
// Its tools call Bitbucket, so they run on the review worker, and a value is
// used by one goroutine at a time: nothing in it is locked.
type contextTools struct {
	r                            *Reviewer
	prTag, project, repo, commit string
	// shown are the paths whose full content is already in the prompt.
	shown map[string]bool

	searches int
	calls    []contextToolCall
	evidence []string
	read     map[string]map[int]string
}

// contextToolCall is the record of one call.
type contextToolCall struct {
	Tool    string // read_file, list_dir, search_code
	Target  string // the path (with :start-end when given) or the query, cut to 200 runes; "(withheld)" for a secret-like one
	Outcome string // ok, truncated, shown, not_found, refused, error
	Tokens  int    // size of the result handed to the model
}

// toolAnswer is what one call came to; err is for the log only.
type toolAnswer struct {
	target, text, outcome string
	err                   error
}

func (r *Reviewer) newContextTools(prTag, project, repo, commit string, shown map[string]bool) *contextTools {
	return &contextTools{r: r, prTag: prTag, project: project, repo: repo, commit: commit,
		shown: shown, read: map[string]map[int]string{}}
}

// Tools are the three tools, all run on the worker.
func (t *contextTools) Tools() []inference.MentionTool {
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
			Run:    t.tool(readFileTool, t.readFile),
			Worker: true,
		},
		{
			Name: listDirTool,
			Description: "List one directory of this pull request's repository at the PR's head commit. " +
				"Directories end in a slash.",
			Parameters: schema("path", map[string]any{
				"path": str("The directory's path from the repository's root; empty for the root."),
			}),
			Run:    t.tool(listDirTool, t.listDir),
			Worker: true,
		},
		{
			Name: searchCodeTool,
			Description: fmt.Sprintf("Search this repository's code for a word or name, at most %d searches in all. "+
				"It searches the default branch, not the PR's head: use it to find where to look, then read "+
				"the file with read_file.", maxContextSearches),
			Parameters: schema("query", map[string]any{
				"query": str("The words or names to find."),
			}),
			Run:    t.tool(searchCodeTool, t.searchCode),
			Worker: true,
		},
	}
}

// Calls are the calls made, in order.
func (t *contextTools) Calls() []contextToolCall { return slices.Clone(t.calls) }

// EvidenceLines are the texts of the lines read_file returned, in order.
func (t *contextTools) EvidenceLines() []string { return slices.Clone(t.evidence) }

// ReadFiles are the lines read_file returned: path, line number, text.
func (t *contextTools) ReadFiles() map[string]map[int]string {
	out := make(map[string]map[int]string, len(t.read))
	for p, lines := range t.read {
		out[p] = maps.Clone(lines)
	}
	return out
}

// tool wraps one tool with what holds for every call: the call limit, the
// log line and the record. run gets limited true past the limit: it then
// only names its target.
func (t *contextTools) tool(name string, run func(ctx context.Context, args string, limited bool) toolAnswer) func(context.Context, string) string {
	return func(ctx context.Context, args string) string {
		limited := len(t.calls) >= maxContextToolCalls
		a := run(ctx, args, limited)
		if limited {
			a.outcome = toolRefused
			a.text = fmt.Sprintf("refused: the limit of %d tool calls is reached; answer with what you have", maxContextToolCalls)
		}
		target, withheld := toolTarget(a.target)
		call := contextToolCall{Tool: name, Target: target, Outcome: a.outcome, Tokens: t.r.tokens.Count(a.text)}
		t.calls = append(t.calls, call)
		msg := fmt.Sprintf("%s: tool %s %s: %s (%d tokens)", t.prTag, call.Tool, call.Target, call.Outcome, call.Tokens)
		switch {
		case a.err != nil && withheld:
			// A Bitbucket error names the path it was asked for.
			t.r.log.WarnContext(ctx, msg, logging.Err(fmt.Errorf("error text withheld (HTTP status %d)", bitbucket.Status(a.err))))
		case a.err != nil:
			t.r.log.WarnContext(ctx, msg, logging.Err(a.err))
		default:
			t.r.log.InfoContext(ctx, msg)
		}
		return a.text
	}
}

// toolTarget is a target as logged and recorded: the model's own text, so
// without control characters (a NUL does not store either) and cut, and
// withheld when it holds a secret-like token. That is judged before the cut:
// a token cut short no longer looks like one.
func toolTarget(s string) (target string, withheld bool) {
	clean := strings.Map(func(c rune) rune {
		if unicode.IsControl(c) {
			return ' '
		}
		return c
	}, s)
	if inference.HasSecret(s) || inference.HasSecret(clean) {
		return "(withheld)", true
	}
	return lang.TruncateRunes(clean, contextTextRunes), false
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

func (t *contextTools) readFile(ctx context.Context, args string, limited bool) toolAnswer {
	var in struct {
		Path  string `json:"path"`
		Start *int   `json:"start_line"`
		End   *int   `json:"end_line"`
	}
	if parseArgs(args, &in) != nil {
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
	}

	content, found, err := t.fetchFile(ctx, p)
	var tooLarge *bitbucket.ContentTooLarge
	switch {
	case errors.As(err, &tooLarge):
		a.outcome, a.text = toolRefused, "file too large to read"
		return a
	case err != nil:
		a.outcome, a.text, a.err = toolError, "could not read the file", err
		return a
	case !found:
		a.outcome, a.text = toolNotFound, "no such file at the PR's head"
		return a
	case strings.Contains(content, "\x00"):
		a.outcome, a.text = toolRefused, "binary file"
		return a
	case content == "":
		a.outcome, a.text = toolOK, "the file is empty"
		return a
	}

	all := strings.Split(strings.TrimSuffix(content, "\n"), "\n")
	if start > len(all) {
		a.outcome, a.text = toolOK, fmt.Sprintf("the file has %d line(s): start_line %d is past its end", len(all), start)
		return a
	}
	end := min(len(all), start-1+maxReadLines)
	if in.End != nil {
		end = min(end, *in.End)
	}
	texts := make([]string, 0, end-start+1)
	lines := make([]string, 0, end-start+1)
	for i := start; i <= end; i++ {
		text := strings.TrimSuffix(all[i-1], "\r")
		texts = append(texts, text)
		lines = append(lines, fmt.Sprintf("%d\t%s", i, text))
	}
	text, kept := t.fit(lines, func(kept int) string {
		next := start + kept
		if kept == 0 {
			// Asking for this line again would come back the same.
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
	for i, l := range texts[:kept] {
		t.evidence = append(t.evidence, l)
		t.read[p][start+i] = l
	}
	a.text, a.outcome = text, cutOutcome(kept < len(lines))
	return a
}

// fetchFile reads one file at the commit, through the Reviewer's memo.
// found is false for a 404; no other failure is remembered.
func (t *contextTools) fetchFile(ctx context.Context, p string) (content string, found bool, err error) {
	key := t.project + "/" + t.repo + "@" + t.commit + ":" + p
	if f, held := t.r.fileMemo.get(key); held {
		return f.content, !f.absent, nil
	}
	content, err = t.r.bitbucket.FetchFileContent(ctx, t.project, t.repo, t.commit, p)
	f := memoFile{content: content}
	switch {
	case bitbucket.Status(err) == http.StatusNotFound:
		f = memoFile{absent: true}
	case err != nil:
		return "", false, err
	}
	t.r.fileMemo.put(key, f)
	return f.content, !f.absent, nil
}

func (t *contextTools) listDir(ctx context.Context, args string, limited bool) toolAnswer {
	var in struct {
		Path string `json:"path"`
	}
	if parseArgs(args, &in) != nil {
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
	entries, more, err := t.r.bitbucket.ListDir(ctx, t.project, t.repo, t.commit, p, maxDirEntries)
	switch {
	case bitbucket.Status(err) == http.StatusNotFound:
		a.outcome, a.text = toolNotFound, "no such directory at the PR's head"
		return a
	case errors.Is(err, bitbucket.ErrNotDirectory):
		a.outcome, a.text = toolRefused, "that is a file: use read_file"
		return a
	case err != nil:
		a.outcome, a.text, a.err = toolError, "could not list the directory", err
		return a
	case len(entries) == 0:
		a.outcome, a.text = toolOK, "the directory is empty"
		return a
	}
	if len(entries) > maxDirEntries {
		entries, more = entries[:maxDirEntries], true
	}
	lines := make([]string, len(entries))
	for i, e := range entries {
		lines[i] = e.Name
		if e.Dir {
			lines[i] += "/"
		}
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

// scopeModifier is a scope the model wrote into its query, a NOT before it
// included. The scope is the code's to set. No \b: RE2's is ASCII.
var scopeModifier = regexp.MustCompile(`(^|[\s\p{Zs}(])(?:NOT[\s\p{Zs}]+)?-?(?i:project|repo):(?:"[^"]*"|[^\s\p{Zs}()"]*)`)

// searchToken is one parenthesis, or one word with the quoted phrases in it.
var searchToken = regexp.MustCompile(`[()]|(?:"[^"]*"|[^ ()"])+`)

// searchOperator reports one of the search's operators, upper case only.
func searchOperator(w string) bool { return w == "AND" || w == "OR" || w == "NOT" }

// searchTerms is the model's query without any scope and without what would
// act on the scope appended to it: an operator without an operand, an
// unclosed quote or an unbalanced parenthesis. Terms with an operator come
// back in parentheses: appended to a bare `A OR B`, the scope could bind to
// B alone.
func searchTerms(query string) string {
	q := strings.Join(strings.Fields(query), " ")
	q = scopeModifier.ReplaceAllString(q, "$1")
	if strings.Count(q, `"`)%2 != 0 {
		q = strings.ReplaceAll(q, `"`, "")
	}
	tokens := searchToken.FindAllString(q, -1)
	if !balanced(tokens) {
		tokens = slices.DeleteFunc(tokens, func(w string) bool { return w == "(" || w == ")" })
	}
	tokens = dropDangling(tokens)
	// The group around everything is set below, where it is needed.
	for len(tokens) > 1 && tokens[0] == "(" && tokens[len(tokens)-1] == ")" && balanced(tokens[1:len(tokens)-1]) {
		tokens = tokens[1 : len(tokens)-1]
	}
	var b strings.Builder
	for i, w := range tokens {
		if i > 0 && w != ")" && tokens[i-1] != "(" {
			b.WriteByte(' ')
		}
		b.WriteString(w)
	}
	switch terms := b.String(); {
	case strings.Trim(terms, ` "()`) == "":
		return ""
	case slices.ContainsFunc(tokens, searchOperator):
		return "(" + terms + ")"
	default:
		return terms
	}
}

// balanced reports whether every parenthesis has its partner.
func balanced(tokens []string) bool {
	depth := 0
	for _, w := range tokens {
		switch w {
		case "(":
			depth++
		case ")":
			if depth--; depth < 0 {
				return false
			}
		}
	}
	return depth == 0
}

// dropDangling removes operators without an operand and empty groups, which
// a removed scope leaves behind.
func dropDangling(tokens []string) []string {
	for i := 0; i < len(tokens); {
		w := tokens[i]
		first := i == 0 || tokens[i-1] == "(" || searchOperator(tokens[i-1])
		last := i == len(tokens)-1 || tokens[i+1] == ")"
		n := 0
		switch {
		case w == "(" && i+1 < len(tokens) && tokens[i+1] == ")":
			n = 2
		case searchOperator(w) && last, (w == "AND" || w == "OR") && first:
			n = 1
		}
		if n == 0 {
			i++
			continue
		}
		// What stood before may dangle now.
		tokens = slices.Delete(tokens, i, i+n)
		i = max(0, i-1)
	}
	return tokens
}

// searchCode is one code search in the PR's repository: never retried,
// never paged. Its lines are the default branch's, so never evidence.
func (t *contextTools) searchCode(ctx context.Context, args string, limited bool) toolAnswer {
	var in struct {
		Query string `json:"query"`
	}
	if parseArgs(args, &in) != nil {
		return toolAnswer{outcome: toolRefused, text: badToolArguments}
	}
	terms := searchTerms(in.Query)
	a := toolAnswer{target: terms}
	switch {
	case limited:
		return a
	case terms == "":
		a.target = in.Query
		a.outcome, a.text = toolRefused, "the query names nothing to search for"
		return a
	case t.searches >= maxContextSearches:
		a.outcome = toolRefused
		a.text = fmt.Sprintf("refused: the limit of %d searches is reached; answer with what you have", maxContextSearches)
		return a
	}
	t.searches++
	hits, more, err := t.r.bitbucket.SearchCode(ctx, terms+" project:"+t.project+" repo:"+t.repo, contextSearchFiles)
	if err != nil {
		a.outcome, a.text, a.err = toolError, "the search is not available", err
		return a
	}
	var lines []string
	dropped := false
	for _, h := range hits {
		// The query names the repository; a hit from another is the search
		// ignoring it, never this team's to read.
		if !strings.EqualFold(h.Project, t.project) || !strings.EqualFold(h.Repo, t.repo) {
			dropped = true
			continue
		}
		if len(h.Lines) == 0 {
			lines = append(lines, h.File)
		}
		for _, l := range h.Lines {
			lines = append(lines, fmt.Sprintf("%s:%d: %s", h.File, l.Line, lang.TruncateRunes(l.Text, contextTextRunes)))
		}
	}
	// "no hits" reads as "nothing uses this", so only a complete answer says it.
	switch {
	case len(lines) > 0:
	case dropped && more:
		a.outcome, a.text = toolTruncated, fmt.Sprintf(searchInconclusive, "hits outside this repository were dropped and more pages exist")
		return a
	case dropped:
		a.outcome, a.text = toolTruncated, fmt.Sprintf(searchInconclusive, "hits outside this repository were dropped")
		return a
	case more:
		a.outcome, a.text = toolTruncated, fmt.Sprintf(searchInconclusive, "more pages exist")
		return a
	default:
		a.outcome, a.text = toolOK, "no hits"
		return a
	}
	if len(lines) > maxSearchLines {
		lines, more = lines[:maxSearchLines], true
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
// how many those are. render builds the whole result for that many. Length
// is checked before tokenizing: a minified file is one line of megabytes.
func (t *contextTools) fit(lines []string, render func(kept int) string) (string, int) {
	const maxBytes = maxToolResultTokens * bytesPerTokenCeiling
	fits := func(s string) bool { return len(s) <= maxBytes && t.r.tokens.Count(s) <= maxToolResultTokens }
	if whole := render(len(lines)); fits(whole) {
		return whole, len(lines)
	}
	// Line by line first, so the whole is not counted once per dropped line.
	kept, used := 0, 0
	for kept < len(lines) && len(lines[kept]) <= maxBytes {
		if used += t.r.tokens.Count(lines[kept] + "\n"); used > maxToolResultTokens {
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

// memoFile is one file at one commit: its content, or that there is none.
type memoFile struct {
	content string
	absent  bool
}

// fileMemo is the files the read tool fetched, by
// "project/repo@commit:path". A commit never changes, so an answer holds
// for every later review or mention at it.
type fileMemo struct {
	mu    sync.Mutex
	m     map[string]memoFile
	bytes int
}

func (c *fileMemo) get(key string) (memoFile, bool) {
	c.mu.Lock()
	defer c.mu.Unlock()
	f, ok := c.m[key]
	return f, ok
}

func (c *fileMemo) put(key string, f memoFile) {
	c.mu.Lock()
	defer c.mu.Unlock()
	if old, held := c.m[key]; held {
		c.bytes -= len(old.content)
	} else if c.m == nil || len(c.m) >= fileMemoMax {
		c.m, c.bytes = map[string]memoFile{}, 0
	}
	if c.bytes+len(f.content) > fileMemoMaxBytes {
		c.m, c.bytes = map[string]memoFile{}, 0
	}
	c.bytes += len(f.content)
	c.m[key] = f
}
