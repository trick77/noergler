package review

import (
	"cmp"
	"context"
	"errors"
	"fmt"
	"net/http"
	"path"
	"slices"
	"strings"
	"sync"

	"github.com/trick77/noergler/internal/bitbucket"
	"github.com/trick77/noergler/internal/config"
	"github.com/trick77/noergler/internal/diff"
	"github.com/trick77/noergler/internal/render"
	"github.com/trick77/noergler/internal/store"
	"github.com/trick77/ship/kit/logging"
)

// An AGENTS.md below the root holds the rules of one part of a monorepo.
// The root file alone made such a rule apply to everything or nothing.
//
// Only an ancestor directory of a changed file can hold a file that applies
// to it, at any depth: a cap on depth missed a module's file below
// services/x/src/ (user, 2026-11-22). One code search names the
// directories that hold the file at all (rulesDirs), and only the
// ancestors among them are read. Without the search every ancestor is
// probed, each a Bitbucket call on the single worker, so bounded by count:
// at most nestedAgentsProbes per lookup, of the order a review already
// spends on thread checks (maxThreadChecks). None over nestedAgentsMaxBytes
// is used (it is tokenized on the worker, and a rules file that size is
// not one). How many are kept is the token limit's alone (withNested).
const (
	nestedAgentsProbes   = 50
	nestedAgentsMaxBytes = 32 << 10
)

// rulesSearchFiles is how many files the rules file search may return: a
// search holding more is no answer, the lookup probes instead.
const rulesSearchFiles = 100

// nestedMemoMax and nestedMemoMaxBytes bound nestedMemo by commits held and
// by file content held (each commit keeps its own copy): past either the
// memo starts over (probes are repeated, nothing more).
const (
	nestedMemoMax      = 1000
	nestedMemoMaxBytes = 16 << 20
)

// nestedUnlimitedTokens caps the nested files together when the team turned
// the hard token limit off (0): that switch is about the root file, and
// without a cap a wide monorepo PR could carry dozens of 32 KiB files and
// overflow the model's context. The config default.
const nestedUnlimitedTokens = 7000

// nestedAgentsMD is one AGENTS.md below the repo root.
type nestedAgentsMD struct {
	// Dir is its directory, with a trailing slash ("services/billing/").
	Dir     string
	Content string
	// Name is the team's rules file name the lookup read (AGENTS.md unless
	// the team chose another).
	Name string
}

// Path is the file's path in the repo.
func (n nestedAgentsMD) Path() string { return n.Dir + cmp.Or(n.Name, config.DefaultAgentsMDName) }

// prPaths are the paths a diff names.
func prPaths(diffs ...string) []string {
	seen := map[string]bool{}
	var out []string
	for _, d := range diffs {
		for _, fd := range diff.SplitByFile(d) {
			if p := diff.ExtractPath(fd); p != "" && !seen[p] {
				seen[p] = true
				out = append(out, p)
			}
		}
	}
	return out
}

// nestedCandidates are the directories an AGENTS.md is looked for in: every
// ancestor of a changed file below the root, at any depth. Shallow first,
// then by how many changed files sit under it, then by path, so a cut drops
// deep package directories (services/x/src/main/java/...) before any module
// root, where such files live, however many files a package holds. Path
// only, never content: the same PR probes the same directories. cut is how
// many did not fit.
func nestedCandidates(paths []string) (dirs []string, cut int) {
	dirs = nestedAncestors(paths)
	if len(dirs) > nestedAgentsProbes {
		return dirs[:nestedAgentsProbes], len(dirs) - nestedAgentsProbes
	}
	return dirs, 0
}

// nestedAncestors are the candidate directories in nestedCandidates' order,
// uncut.
func nestedAncestors(paths []string) []string {
	var dirs []string
	under := map[string]int{}
	for _, p := range paths {
		parts := strings.Split(path.Dir(p), "/")
		if parts[0] == "." {
			continue
		}
		for depth := 1; depth <= len(parts); depth++ {
			under[strings.Join(parts[:depth], "/")+"/"]++
		}
	}
	for d := range under {
		dirs = append(dirs, d)
	}
	slices.SortFunc(dirs, func(a, b string) int {
		if da, db := strings.Count(a, "/"), strings.Count(b, "/"); da != db {
			return da - db
		}
		if under[a] != under[b] {
			return under[b] - under[a]
		}
		return strings.Compare(a, b)
	})
	return dirs
}

// rulesQuery is the search for a rules file name: its stem as the term (a
// term matches file names: pathMatches, Data Center 10.2, 2026-12-14; a
// query of modifiers alone finds nothing), its extension as ext:. A stem
// that is an operator word goes as a phrase.
func rulesQuery(name, project, repo string) string {
	stem, ext := name, ""
	if i := strings.LastIndex(name, "."); i > 0 {
		stem, ext = name[:i], name[i+1:]
	}
	if stem == "AND" || stem == "OR" || stem == "NOT" {
		stem = `"` + stem + `"`
	}
	q := stem
	if ext != "" {
		q += " ext:" + ext
	}
	return q + " project:" + project + " repo:" + repo
}

// rulesDirs are the directories below the root that hold the rules file
// (name) on the default branch, by one code search, remembered per commit
// like the probes. why says why there is no answer, and then the lookup
// probes every ancestor as before: the PR goes elsewhere than the default
// branch (the search reads that branch alone), the default branch or the
// search failed, or the search holds more files than it returned. A failed
// search is not remembered; one holding more is (a nil entry), so lookups
// at the commit do not search again.
func (r *Reviewer) rulesDirs(ctx context.Context, project, repo, commit, target, name string) (dirs map[string]bool, why string) {
	over := fmt.Sprintf("the search holds over %d files", rulesSearchFiles)
	def, err := r.defaultBranch(ctx, project, repo)
	if err != nil {
		return nil, fmt.Sprintf("default branch unread: %v", err)
	}
	if target != def {
		return nil, fmt.Sprintf("the PR goes to %s, the search reads %s only", target, def)
	}
	key := project + "/" + repo + "@" + commit + ":" + name
	if dirs, held := r.nestedMemo.getDirs(key); held {
		if dirs == nil {
			return nil, over
		}
		return dirs, ""
	}
	hits, more, err := r.bitbucket.SearchCode(ctx, rulesQuery(name, project, repo), rulesSearchFiles)
	switch {
	case err != nil:
		return nil, fmt.Sprintf("search failed: %v", err)
	case more || len(hits) >= rulesSearchFiles:
		r.nestedMemo.putDirs(key, nil)
		return nil, over
	}
	dirs = map[string]bool{}
	for _, h := range hits {
		// A content match, another repository's file (the search ignoring
		// the query's scope) or the root's file is none of these.
		if !strings.EqualFold(h.Project, project) || !strings.EqualFold(h.Repo, repo) || path.Base(h.File) != name {
			continue
		}
		if d := path.Dir(h.File); d != "." {
			dirs[d+"/"] = true
		}
	}
	r.log.InfoContext(ctx, "nested rules files looked up by one search", "rules_file", name, "count", len(dirs))
	r.nestedMemo.putDirs(key, dirs)
	return dirs, ""
}

// nestedDirs are the directories a lookup reads: with the search's answer,
// the changed files' ancestors that hold the file on the default branch
// or where the PR itself adds or changes it (the search does not see the
// PR), uncut; without it, nestedCandidates. A file the PR deletes reads as
// absent at the head.
//
// target "" is a lookup for a file or two (a task check, a finding reply):
// it probes, never searches. Its paths do not name a rules file the PR
// adds elsewhere, and the index can lag or skip a file (over 512 KiB); a
// task resolved on such an answer would be missing information taken for
// a removal. Its ancestors stay under the probe cap.
func (r *Reviewer) nestedDirs(ctx context.Context, project, repo, commit, target, name string, paths []string, quiet bool) (dirs []string, cut int) {
	if target == "" {
		return nestedCandidates(paths)
	}
	held, why := r.rulesDirs(ctx, project, repo, commit, target, name)
	if why != "" {
		if !quiet && ctx.Err() == nil {
			r.log.InfoContext(ctx, "nested rules files looked up directory by directory", "rules_file", name, "reason", why)
		}
		return nestedCandidates(paths)
	}
	own := map[string]bool{}
	for _, p := range paths {
		if path.Base(p) == name {
			own[path.Dir(p)+"/"] = true
		}
	}
	for _, d := range nestedAncestors(paths) {
		if held[d] || own[d] {
			dirs = append(dirs, d)
		}
	}
	return dirs, 0
}

// nestedProbe is what one directory holds at one commit: a usable file
// (content), or none, or one over nestedAgentsMaxBytes (oversize, its
// size). Never a failed read: that is not a fact about the commit.
type nestedProbe struct {
	content  string
	oversize int
}

// nestedMemo is each commit's probes, by "project/repo@commit:name" and
// directory. The name is in the key: a team that renames its rules file
// must not get the old name's answers for the same commit. A commit never changes, so an answer holds for every later
// lookup at it (a finding reply, a Q&A, a retry) and never for another
// commit: a file added or removed is a new head, probed afresh, whether
// noergler saw the commit that did it or not.
type nestedMemo struct {
	mu    sync.Mutex
	m     map[string]map[string]nestedProbe
	bytes int
	// dirs is rulesDirs' answer by the same key, capped by nestedMemoMax
	// on its own.
	dirs map[string]map[string]bool
}

func (c *nestedMemo) getDirs(key string) (map[string]bool, bool) {
	c.mu.Lock()
	defer c.mu.Unlock()
	d, ok := c.dirs[key]
	return d, ok
}

func (c *nestedMemo) putDirs(key string, dirs map[string]bool) {
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.dirs == nil || len(c.dirs) >= nestedMemoMax {
		c.dirs = map[string]map[string]bool{}
	}
	c.dirs[key] = dirs
}

func (c *nestedMemo) get(key, dir string) (nestedProbe, bool) {
	c.mu.Lock()
	defer c.mu.Unlock()
	p, ok := c.m[key][dir]
	return p, ok
}

func (c *nestedMemo) put(key, dir string, p nestedProbe) {
	c.mu.Lock()
	defer c.mu.Unlock()
	// Starts over for a commit it does not hold past the commit cap, or for
	// content past the byte cap.
	_, held := c.m[key]
	if c.m == nil || (!held && len(c.m) >= nestedMemoMax) || c.bytes+len(p.content) > nestedMemoMaxBytes {
		c.m = map[string]map[string]nestedProbe{}
		c.bytes = 0
	}
	c.bytes += len(p.content)
	if c.m[key] == nil {
		c.m[key] = map[string]nestedProbe{}
	}
	c.m[key][dir] = p
}

// probeNested reads one directory's rules file (name) at a commit, through the
// memo. ok is false for a read that failed for a reason other than a 404:
// logged, not remembered, so the next lookup at the same commit reads
// again.
func (r *Reviewer) probeNested(ctx context.Context, project, repo, commit, dir, name string) (p nestedProbe, ok bool) {
	key := project + "/" + repo + "@" + commit + ":" + name
	if p, held := r.nestedMemo.get(key, dir); held {
		return p, true
	}
	file := dir + name
	content, err := r.bitbucket.FetchFileContent(ctx, project, repo, commit, file)
	var status *bitbucket.StatusError
	switch {
	case errors.As(err, &status) && status.Status == http.StatusNotFound:
	case err != nil:
		if ctx.Err() == nil {
			r.log.WarnContext(ctx, "nested rules file not read, reviewing without it", "rules_file", file, logging.Err(err))
		}
		return nestedProbe{}, false
	case blankRules(content):
	case len(content) > nestedAgentsMaxBytes:
		p.oversize = len(content)
	default:
		p.content = content
	}
	r.nestedMemo.put(key, dir, p)
	return p, true
}

// fetchNestedAgentsMD reads the AGENTS.md files below the root that apply to
// the changed paths, at one commit (the PR head: a file the PR adds or
// changes is the PR's own rule set). Every file found applies: each is in
// an ancestor directory of a changed file, so a file gets the whole chain
// from the root down (user, 2026-11-22), the deeper one winning where they
// differ (nestedBlock says so). In path order, a parent before its
// children. A missing file is absent; one over the byte cap is in left,
// logged. A read that fails otherwise ends the lookup, logged once:
// Bitbucket failing is rarely one file's fault, and each further probe
// would hold the shared worker. incomplete says why not every candidate was
// probed (render.LookupUnreadable over render.LookupProbeCap), "" when all
// were: never a list of paths, since most candidates hold no file. The root
// rules still hold, and the next run may read the rest.
// name is the rules file name the run took once (repoInstructions.name), so
// the root and the nested files of one run never differ in name.
// target is the PR's target ref id (refID) for a lookup over the whole
// PR's paths: the search answers for the default branch only. "" probes
// (nestedDirs).
func (r *Reviewer) fetchNestedAgentsMD(ctx context.Context, project, repo, commit, target, name string, paths []string) (found []nestedAgentsMD, left []store.AgentsMDLeft, incomplete string) {
	return r.lookupNested(ctx, project, repo, commit, target, name, paths, false)
}

// lookupNested is fetchNestedAgentsMD; quiet leaves out the lines about
// what was found, cut or left out, for a lookup that only checks a rule
// (stillMarked): they would repeat the prompt's per task and read as if
// the files went to the model. A failed read is logged either way.
func (r *Reviewer) lookupNested(ctx context.Context, project, repo, commit, target, name string, paths []string, quiet bool) (found []nestedAgentsMD, left []store.AgentsMDLeft, incomplete string) {
	if commit == "" {
		return nil, nil, ""
	}
	dirs, cut := r.nestedDirs(ctx, project, repo, commit, target, name, paths, quiet)
	if cut > 0 {
		if !quiet {
			r.log.InfoContext(ctx, "directories not probed for a rules file, over the cap",
				"count", cut, "rules_file", name, "limit", nestedAgentsProbes)
		}
		incomplete = render.LookupProbeCap
	}
probe:
	for i, dir := range dirs {
		if ctx.Err() != nil {
			return nil, nil, ""
		}
		p, ok := r.probeNested(ctx, project, repo, commit, dir, name)
		switch {
		case !ok:
			if rest := len(dirs) - i - 1; rest > 0 {
				r.log.WarnContext(ctx, "nested rules file lookup stopped, directories not probed", "rules_file", name, "count", rest)
			}
			incomplete = render.LookupUnreadable
			break probe
		case p.oversize > 0:
			if !quiet {
				r.log.WarnContext(ctx, "nested rules file left out, too large", "rules_file", dir+name,
					"size_bytes", p.oversize, "limit_bytes", nestedAgentsMaxBytes)
			}
			left = append(left, store.AgentsMDLeft{Path: dir + name, Reason: render.LeftOversize})
		case p.content != "":
			found = append(found, nestedAgentsMD{Dir: dir, Content: p.content, Name: name})
		}
	}
	slices.SortFunc(found, func(a, b nestedAgentsMD) int { return strings.Compare(a.Dir, b.Dir) })
	slices.SortFunc(left, func(a, b store.AgentsMDLeft) int { return strings.Compare(a.Path, b.Path) })
	if !quiet {
		for _, n := range found {
			r.log.InfoContext(ctx, "nested rules file loaded", "rules_file", n.Path())
		}
	}
	return found, left, incomplete
}

// nestedBlock is one nested file as the prompt carries it. The heading
// tells the model the scope and that the deeper file wins, so no prompt
// needs a line of its own for it.
func nestedBlock(n nestedAgentsMD) string {
	return fmt.Sprintf("### %s (applies to files under `%s`; where it differs from the guidelines above, it wins for them)\n\n%s",
		n.Path(), n.Dir, strings.TrimRight(n.Content, "\n"))
}

// withNested is the root AGENTS.md followed by the nested ones, each under
// a line naming the directory it applies to. A nested file that would take
// the whole over the token limit is left out, in path order, and named in
// dropped: the root decides whether a review runs, never a nested file.
// With the limit off (<= 0) the root is not counted and the nested files
// alone stay under nestedUnlimitedTokens. kept are the carried ones with
// their tokens, for the footer and the run page. Each part is counted once.
func withNested(root string, nested []nestedAgentsMD, maxTokens int, count func(string) int) (combined string, kept []store.AgentsMDFile, dropped []string) {
	var parts []string
	total, limit := 0, maxTokens
	if limit <= 0 {
		limit = nestedUnlimitedTokens
	}
	if strings.TrimSpace(root) != "" {
		parts = append(parts, strings.TrimRight(root, "\n"))
		if maxTokens > 0 {
			total = count(root)
		}
	}
	for _, n := range nested {
		block := nestedBlock(n)
		c := count(block)
		if total+c > limit {
			dropped = append(dropped, n.Path())
			continue
		}
		total += c
		parts = append(parts, block)
		kept = append(kept, store.AgentsMDFile{Path: n.Path(), Tokens: c})
	}
	return strings.Join(parts, "\n\n"), kept, dropped
}

// leftOver is the nested files left out over the token limit, as
// store.AgentsMDLeft, after the ones fetchNestedAgentsMD left out; path
// order across both.
func leftOver(left []store.AgentsMDLeft, dropped []string) []store.AgentsMDLeft {
	out := slices.Clone(left)
	for _, p := range dropped {
		out = append(out, store.AgentsMDLeft{Path: p, Reason: render.LeftTokenLimit})
	}
	slices.SortStableFunc(out, func(a, b store.AgentsMDLeft) int { return strings.Compare(a.Path, b.Path) })
	return out
}

// renderNested and renderLeft hand the run's nested facts to the footer.
func renderNested(files []store.AgentsMDFile) []render.AgentsMDFile {
	out := make([]render.AgentsMDFile, len(files))
	for i, f := range files {
		out[i] = render.AgentsMDFile{Path: f.Path, Tokens: f.Tokens}
	}
	return out
}

func renderLeft(left []store.AgentsMDLeft) []render.AgentsMDLeft {
	out := make([]render.AgentsMDLeft, len(left))
	for i, l := range left {
		out[i] = render.AgentsMDLeft{Path: l.Path, Reason: l.Reason}
	}
	return out
}

// rootTokens is the root AGENTS.md's token count for the footer: the
// prompt's own count when nothing was added to it, else counted alone.
func rootTokens(root, combined string, combinedTokens int, count func(string) int) int {
	if root == combined {
		return combinedTokens
	}
	if strings.TrimSpace(root) == "" {
		return 0
	}
	return count(root)
}
