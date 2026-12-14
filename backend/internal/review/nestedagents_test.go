package review

import (
	"context"
	"errors"
	"fmt"
	"slices"
	"strings"
	"testing"

	"github.com/trick77/noergler/internal/bitbucket"
	"github.com/trick77/noergler/internal/render"
	"github.com/trick77/noergler/internal/store"
	"github.com/trick77/noergler/internal/webhook"
)

// Candidates are every ancestor directory of a changed file below the root,
// at any depth: shallow first, then by coverage, then by path; root files
// probe nothing.
func TestNestedCandidatesEveryAncestor(t *testing.T) {
	got, cut := nestedCandidates([]string{
		"README.md",
		"services/pay/api/handler.go",
		"services/pay/api/routes.go",
		"services/pay/a/b/c/d/deep.go",
		"web/app.ts",
	})
	want := []string{
		"services/", "web/", "services/pay/", "services/pay/api/", "services/pay/a/",
		"services/pay/a/b/", "services/pay/a/b/c/", "services/pay/a/b/c/d/",
	}
	if !slices.Equal(got, want) || cut != 0 {
		t.Errorf("candidates = %v (cut %d), want %v", got, cut, want)
	}
}

// A module root with one changed file outranks deep packages with many: a
// cut never drops it.
func TestNestedCandidatesCutKeepsAThinModule(t *testing.T) {
	var paths []string
	for i := range 50 {
		pkg := fmt.Sprintf("services/a/src/main/java/com/acme/pkg%d/", i)
		paths = append(paths, pkg+"A.java", pkg+"B.java")
	}
	paths = append(paths, "services/b/x.go")
	got, cut := nestedCandidates(paths)
	if cut == 0 || !slices.Contains(got, "services/b/") {
		t.Errorf("services/b/ must be probed (cut %d): %v", cut, got)
	}
}

// Over the probe cap, the deep package directories of a Java monorepo go
// first: the parent and every module root are probed.
func TestNestedCandidatesCutKeepsModuleRoots(t *testing.T) {
	var paths []string
	modules := []string{"a", "b", "c", "d", "e", "f", "g", "h", "i"}
	for _, m := range modules {
		paths = append(paths, "services/"+m+"/src/main/java/com/acme/X.java")
	}
	got, cut := nestedCandidates(paths)
	// services/ + 9 modules x 6 directories = 55, five over the cap.
	if len(got) != nestedAgentsProbes || cut != 55-nestedAgentsProbes {
		t.Fatalf("probes %d, cut %d", len(got), cut)
	}
	if !slices.Contains(got, "services/") {
		t.Errorf("the shared parent must be probed: %v", got)
	}
	for _, m := range modules {
		if !slices.Contains(got, "services/"+m+"/") {
			t.Errorf("module root services/%s/ not probed", m)
		}
	}
	for _, m := range modules[4:] {
		if slices.Contains(got, "services/"+m+"/src/main/java/com/acme/") {
			t.Errorf("the deepest directories are the ones cut, got services/%s/.../acme/", m)
		}
	}
}

// Over the token limit the nested files go, last first; the root stays.
func TestWithNestedDropsOverTheLimit(t *testing.T) {
	nested := []nestedAgentsMD{{Dir: "a/", Content: "aaaa"}, {Dir: "b/", Content: "bbbb"}}
	count := func(s string) int { return len(s) }
	all, kept, dropped := withNested("ROOT", nested, 0, count)
	if !strings.Contains(all, "### a/AGENTS.md (applies to files under `a/`; where it differs from the guidelines above, it wins for them)\n\naaaa") || len(dropped) != 0 {
		t.Fatalf("no limit: %q, dropped %v", all, dropped)
	}
	// Without a limit the kept files still carry their tokens, heading included.
	if want := []store.AgentsMDFile{{Path: "a/AGENTS.md", Tokens: count(nestedBlock(nested[0]))},
		{Path: "b/AGENTS.md", Tokens: count(nestedBlock(nested[1]))}}; !slices.Equal(kept, want) {
		t.Errorf("kept = %v, want %v", kept, want)
	}
	// Room for the root and the first file, not the second.
	limit := count("ROOT") + count(nestedBlock(nested[0])) + 1
	limited, kept, dropped := withNested("ROOT", nested, limit, count)
	if !strings.HasPrefix(limited, "ROOT") || strings.Contains(limited, "bbbb") || !slices.Equal(dropped, []string{"b/AGENTS.md"}) {
		t.Errorf("limited = %q, dropped %v", limited, dropped)
	}
	if len(kept) != 1 || kept[0].Path != "a/AGENTS.md" {
		t.Errorf("kept = %v, want a/ only", kept)
	}
	if only, _, _ := withNested("", nested[:1], 0, count); strings.HasPrefix(only, "\n") || !strings.HasPrefix(only, "### a/") {
		t.Errorf("no root: %q", only)
	}
}

const nestedDiff = `diff --git a/services/pay/a.go b/services/pay/a.go
--- a/services/pay/a.go
+++ b/services/pay/a.go
@@ -1,1 +1,2 @@
 package a
+func new() {}
`

// A review carries the whole chain below the root: every AGENTS.md above
// the changed file, read at the PR head, parent before child.
func TestReviewCarriesTheNestedChain(t *testing.T) {
	h := newHarness(t, func(h *harness) {
		h.bb.prDiff = nestedDiff
		h.bb.files["src1:services/pay/a.go"] = "package a\nfunc new() {}\n"
		h.bb.files["src1:services/pay/AGENTS.md"] = "Money is integer cents."
		h.bb.files["src1:services/AGENTS.md"] = "Every service logs with team=."
		h.bb.files["src1:web/AGENTS.md"] = "Never used: no changed file below."
		h.bb.rulesFiles("services/pay/AGENTS.md", "services/AGENTS.md", "web/AGENTS.md")
	})

	h.r.reviewInline(context.Background(), prPayload(webhook.EventOpened), false)

	if len(h.llm.Reviews) != 1 {
		t.Fatalf("reviews = %d, want 1", len(h.llm.Reviews))
	}
	p := h.llm.Reviews[0].Prompt
	root := strings.Index(p, "Be terse.")
	parent := strings.Index(p, "### services/AGENTS.md")
	child := strings.Index(p, "### services/pay/AGENTS.md")
	if root < 0 || parent < root || child < parent {
		t.Errorf("want root, then services/, then services/pay/:\n%s", p)
	}
	if !strings.Contains(p, "Money is integer cents.") || !strings.Contains(p, "Every service logs with team=.") {
		t.Errorf("both nested files must be carried:\n%s", p)
	}
	if strings.Contains(p, "Never used") {
		t.Errorf("a file above no changed file must not be carried:\n%s", p)
	}
	var summary string
	for _, c := range h.bb.Posted {
		summary += c.Text
	}
	if !strings.Contains(summary, "Also applied: `services/AGENTS.md`, `services/pay/AGENTS.md`") {
		t.Errorf("the summary must name the applied nested files:\n%s", summary)
	}
}

// A team that keeps its rules in REVIEW.md: the root and every directory
// are read under that name, AGENTS.md beside it is not read at all, and
// the summary names the team's files.
func TestReviewReadsTheTeamsFileName(t *testing.T) {
	h := newHarness(t, func(h *harness) {
		h.bb.prDiff = nestedDiff
		h.bb.files["src1:services/pay/a.go"] = "package a\nfunc new() {}\n"
		h.bb.files["src1:REVIEW.md"] = "Root review rules."
		h.bb.files["src1:services/REVIEW.md"] = "Every service logs with team=."
		h.bb.files["src1:services/pay/AGENTS.md"] = "Agent rules, not the team's review file."
		h.bb.rulesFiles("REVIEW.md", "services/REVIEW.md", "services/pay/AGENTS.md")
	})
	h.r.SetAgentsMDName("REVIEW.md")

	h.r.reviewInline(context.Background(), prPayload(webhook.EventOpened), false)

	if len(h.llm.Reviews) != 1 {
		t.Fatalf("reviews = %d, want 1", len(h.llm.Reviews))
	}
	p := h.llm.Reviews[0].Prompt
	if !strings.Contains(p, "Root review rules.") || !strings.Contains(p, "### services/REVIEW.md") {
		t.Errorf("the root and nested REVIEW.md must be carried:\n%s", p)
	}
	if strings.Contains(p, "Be terse.") || strings.Contains(p, "Agent rules") {
		t.Errorf("an AGENTS.md must not be read for a REVIEW.md team:\n%s", p)
	}
	var summary string
	for _, c := range h.bb.Posted {
		summary += c.Text
	}
	if !strings.Contains(summary, "Also applied: `services/REVIEW.md`") {
		t.Errorf("the summary must name the team's nested file:\n%s", summary)
	}
}

// The chosen name missing is the file missing: the skip summary names it,
// whatever AGENTS.md the repo holds.
func TestReviewSkipsWithoutTheTeamsFile(t *testing.T) {
	h := newHarness(t, nil)
	h.r.SetAgentsMDName("REVIEW.md")

	h.r.reviewInline(context.Background(), prPayload(webhook.EventOpened), false)

	if len(h.llm.Reviews) != 0 {
		t.Error("review ran without the team's REVIEW.md")
	}
	if len(h.bb.Posted) != 1 || !strings.Contains(h.bb.Posted[0].Text, "no `REVIEW.md` found") {
		t.Errorf("expected the REVIEW.md summary, got %+v", h.bb.Posted)
	}
}

// A rename is a new name to look for at the same commit: the memo never
// answers with the old name's files.
func TestFetchNestedMemoByName(t *testing.T) {
	h := newHarness(t, func(h *harness) {
		h.bb.files["c1:services/AGENTS.md"] = "agents"
		h.bb.files["c1:services/REVIEW.md"] = "review"
	})
	ctx := context.Background()
	paths := []string{"services/a.go"}
	if got, _, _ := h.r.fetchNestedAgentsMD(ctx, "P", "R", "c1", "", "t", "AGENTS.md", paths); len(got) != 1 || got[0].Content != "agents" {
		t.Fatalf("AGENTS.md lookup: %+v", got)
	}
	got, _, _ := h.r.fetchNestedAgentsMD(ctx, "P", "R", "c1", "", "t", "REVIEW.md", paths)
	if len(got) != 1 || got[0].Content != "review" || got[0].Path() != "services/REVIEW.md" {
		t.Errorf("REVIEW.md lookup at the same commit: %+v", got)
	}
}

// With the limit off the nested files alone stay under
// nestedUnlimitedTokens, whatever the root's size.
func TestWithNestedUnlimitedStillCapsNested(t *testing.T) {
	big := strings.Repeat("x", nestedUnlimitedTokens/2)
	nested := []nestedAgentsMD{{Dir: "a/", Content: big}, {Dir: "b/", Content: big}, {Dir: "c/", Content: big}}
	count := func(s string) int { return len(s) }
	_, _, dropped := withNested(strings.Repeat("r", 3*nestedUnlimitedTokens), nested, 0, count)
	if !slices.Equal(dropped, []string{"b/AGENTS.md", "c/AGENTS.md"}) {
		t.Errorf("dropped %v, want b/ and c/", dropped)
	}
}

// The memo key is the commit: another commit is probed afresh.
func TestFetchNestedMemoByCommit(t *testing.T) {
	h := newHarness(t, nil)
	look := func(commit string) int {
		found, _, _ := h.r.fetchNestedAgentsMD(context.Background(), "P", "R", commit, "", "t", "AGENTS.md", []string{"services/pay/a.go"})
		return len(found)
	}
	h.bb.files["c1:services/pay/AGENTS.md"] = "pay rules"
	h.bb.files["c2:services/AGENTS.md"] = "shared"
	h.bb.files["c2:services/pay/AGENTS.md"] = "pay rules"
	if n1, n2 := look("c1"), look("c2"); n1 != 1 || n2 != 2 {
		t.Errorf("c1 found %d, c2 found %d, want 1 and 2", n1, n2)
	}
}

// The first failed read ends the lookup, and a cut-short lookup says so.
func TestFetchNestedStopsOnFirstError(t *testing.T) {
	h := newHarness(t, nil)
	h.bb.fileErr["c1:services/AGENTS.md"] = &bitbucket.StatusError{Method: "GET", Path: "/raw/services/AGENTS.md", Status: 503}
	h.bb.files["c1:services/pay/AGENTS.md"] = "pay rules"
	got, _, incomplete := h.r.fetchNestedAgentsMD(context.Background(), "P", "R", "c1", "", "t", "AGENTS.md", []string{"services/pay/api/a.go"})
	if len(got) != 0 || incomplete == "" {
		t.Errorf("found %v, incomplete %q after a failed read", got, incomplete)
	}
	deep := strings.Repeat("d/", nestedAgentsProbes+1) + "x.go"
	if _, _, incomplete := h.r.fetchNestedAgentsMD(context.Background(), "P", "R", "c2", "", "t", "AGENTS.md", []string{deep}); incomplete != render.LookupProbeCap {
		t.Errorf("incomplete %q, want probe_cap", incomplete)
	}
}

// A failed read is not a fact about the commit: never remembered, so the
// next lookup at the same commit reads again and finds the file.
func TestFetchNestedErrorNotRemembered(t *testing.T) {
	h := newHarness(t, nil)
	ctx := context.Background()
	key := "c1:services/AGENTS.md"
	h.bb.fileErr[key] = &bitbucket.StatusError{Method: "GET", Path: "/raw/services/AGENTS.md", Status: 500}
	got, left, incomplete := h.r.fetchNestedAgentsMD(ctx, "P", "R", "c1", "", "t", "AGENTS.md", []string{"services/a.go"})
	if len(got) != 0 || len(left) != 0 || incomplete != render.LookupUnreadable {
		t.Fatalf("first lookup: %v, left %v, incomplete %q: want none, no path named, the lookup unreadable", got, left, incomplete)
	}
	delete(h.bb.fileErr, key)
	h.bb.files[key] = "shared"
	if got, _, incomplete := h.r.fetchNestedAgentsMD(ctx, "P", "R", "c1", "", "t", "AGENTS.md", []string{"services/a.go"}); len(got) != 1 || incomplete != "" {
		t.Errorf("second lookup: %v, incomplete %q, want the file", got, incomplete)
	}
}

const master = "refs/heads/master"

// deepJavaPaths are 120 files in 60 packages below services/x/: over the
// probe cap.
func deepJavaPaths() []string {
	var paths []string
	for i := range 60 {
		pkg := fmt.Sprintf("services/x/src/main/java/com/acme/pkg%d/", i)
		paths = append(paths, pkg+"A.java", pkg+"B.java")
	}
	return paths
}

// With the search, only the ancestors that hold the file are read: one
// search, one read, no cut, whatever the depth. Content matches, look-alike
// names, other repositories and the root's file are no candidates.
func TestNestedLookupBySearch(t *testing.T) {
	h := newHarness(t, nil)
	h.bb.files["c1:services/x/AGENTS.md"] = "x rules"
	h.bb.rulesFiles("AGENTS.md", "services/x/AGENTS.md", "services/x/XAGENTS.md", "docs/agents-notes.md", "web/AGENTS.md")
	h.bb.rulesHits = append(h.bb.rulesHits, bitbucket.CodeHit{Project: "OTHER", Repo: "my-repo", File: "services/AGENTS.md"})

	got, _, incomplete := h.r.fetchNestedAgentsMD(context.Background(), "PROJ", "my-repo", "c1", master, "t", "AGENTS.md", deepJavaPaths())

	if len(got) != 1 || got[0].Path() != "services/x/AGENTS.md" || incomplete != "" {
		t.Errorf("found %+v, incomplete %q: want services/x/AGENTS.md, complete", got, incomplete)
	}
	if !slices.Equal(h.bb.RulesSearches, []string{"AGENTS ext:md project:PROJ repo:my-repo"}) {
		t.Errorf("searches = %q", h.bb.RulesSearches)
	}
	if !slices.Equal(h.bb.FileReads, []string{"c1:services/x/AGENTS.md"}) {
		t.Errorf("reads = %q, want the one file", h.bb.FileReads)
	}
}

// The search reads the default branch: a file the PR itself adds is read
// from the PR's paths, one it deletes reads as absent at the head.
func TestNestedLookupReadsThePRsOwnFile(t *testing.T) {
	h := newHarness(t, nil)
	h.bb.files["c1:lib/y/AGENTS.md"] = "y rules"
	h.bb.rulesFiles("lib/z/AGENTS.md")
	paths := []string{"lib/y/AGENTS.md", "lib/y/a.go", "lib/z/AGENTS.md", "lib/z/b.go"}

	got, _, incomplete := h.r.fetchNestedAgentsMD(context.Background(), "PROJ", "my-repo", "c1", master, "t", "AGENTS.md", paths)

	if len(got) != 1 || got[0].Path() != "lib/y/AGENTS.md" || incomplete != "" {
		t.Errorf("found %+v, incomplete %q: want the PR's lib/y/AGENTS.md only", got, incomplete)
	}
}

// No answer from the search is a lookup directory by directory, as without
// it: capped, the cut said.
func TestNestedLookupFallsBackToProbing(t *testing.T) {
	full := make([]bitbucket.CodeHit, rulesSearchFiles)
	for i := range full {
		full[i] = bitbucket.CodeHit{Project: "PROJ", Repo: "my-repo", File: fmt.Sprintf("m%d/AGENTS.md", i)}
	}
	for name, c := range map[string]struct {
		tweak    func(*harness)
		target   string
		searches int
	}{
		"search failed":         {func(h *harness) { h.bb.rulesErr = errors.New("search is unavailable") }, master, 1},
		"more files":            {func(h *harness) { h.bb.rulesMore = true }, master, 1},
		"limit reached":         {func(h *harness) { h.bb.rulesHits = full }, master, 1},
		"not the default":       {func(*harness) {}, "refs/heads/release", 0},
		"target unknown":        {func(*harness) {}, "", 0},
		"default branch unread": {func(h *harness) { h.bb.defaultBranchErr = errors.New("down") }, master, 0},
	} {
		t.Run(name, func(t *testing.T) {
			h := newHarness(t, nil)
			c.tweak(h)
			_, _, incomplete := h.r.fetchNestedAgentsMD(context.Background(), "PROJ", "my-repo", "c1", c.target, "t", "AGENTS.md", deepJavaPaths())
			if incomplete != render.LookupProbeCap || len(h.bb.FileReads) != nestedAgentsProbes {
				t.Errorf("incomplete %q, %d reads: want probe_cap after %d", incomplete, len(h.bb.FileReads), nestedAgentsProbes)
			}
			if len(h.bb.RulesSearches) != c.searches {
				t.Errorf("searches = %q, want %d", h.bb.RulesSearches, c.searches)
			}
		})
	}
}

// The search's answer holds for the commit: a later lookup at it (a reply,
// a task check) searches again never; a failed search is not remembered.
func TestNestedLookupSearchOncePerCommit(t *testing.T) {
	h := newHarness(t, nil)
	h.bb.rulesErr = errors.New("search is unavailable")
	look := func(commit string) {
		h.r.fetchNestedAgentsMD(context.Background(), "PROJ", "my-repo", commit, master, "t", "AGENTS.md", []string{"services/a.go"})
	}
	look("c1")
	h.bb.rulesErr = nil
	look("c1")
	look("c1")
	look("c2")
	if len(h.bb.RulesSearches) != 3 {
		t.Errorf("searches = %d, want 3: failed c1, c1 once, c2", len(h.bb.RulesSearches))
	}
	// A search holding more is remembered too: probed again, never
	// searched again.
	h.bb.rulesMore = true
	look("c3")
	look("c3")
	if len(h.bb.RulesSearches) != 4 {
		t.Errorf("searches = %d, want 4: c3 once", len(h.bb.RulesSearches))
	}
}

func TestRulesQuery(t *testing.T) {
	for name, want := range map[string]string{
		"AGENTS.md": "AGENTS ext:md project:P repo:R",
		"REVIEW.md": "REVIEW ext:md project:P repo:R",
		"RULES":     "RULES project:P repo:R",
		"NOT.md":    `"NOT" ext:md project:P repo:R`,
	} {
		if got := rulesQuery(name, "P", "R"); got != want {
			t.Errorf("rulesQuery(%q) = %q, want %q", name, got, want)
		}
	}
}
