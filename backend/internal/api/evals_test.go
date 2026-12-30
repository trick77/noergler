package api

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"strings"
	"testing"

	"github.com/trick77/noergler/internal/evals"
	"github.com/trick77/noergler/internal/prompts"
	"github.com/trick77/noergler/internal/store"
)

func getEvals[T any](t *testing.T, h *dashHarness, path string) T {
	t.Helper()
	w := h.get(t, path)
	if w.Code != http.StatusOK {
		t.Fatalf("GET %s: %d %s", path, w.Code, w.Body)
	}
	var out T
	if err := json.Unmarshal(w.Body.Bytes(), &out); err != nil {
		t.Fatal(err)
	}
	return out
}

// keptRun is a run made on this instance on the release's corpus and prompt.
func keptRun(name, extra string) store.EvalRun {
	return store.EvalRun{Name: name, Report: fmt.Appendf(nil,
		`{"Model":"m","Effort":"high","Corpus":%q,"Prompt":%q%s,"Results":[{"Case":"gone-case","Outcome":"ok"}]}`,
		evals.CorpusVersion(), evals.PromptVersion(prompts.Review), extra)}
}

func shipped(t *testing.T) []evals.StoredRun {
	t.Helper()
	runs, err := evals.ShippedRuns()
	if err != nil {
		t.Fatal(err)
	}
	return runs
}

func TestEvals_ListsShippedAndInstanceRuns(t *testing.T) {
	h := newDashHarness(t)
	h.st.evalRuns = []store.EvalRun{
		keptRun("2020-01-01-m-high.json", ""),
		keptRun("2020-01-02-m-high.json", `,"Partial":true`),
		{Name: "2020-01-03-m-high.json", Report: []byte("{")},
		{Name: "2020-01-04-other-high.json", Report: shipped(t)[0].Raw},
	}
	got := getEvals[evalsBody](t, h, "/api/dashboard/evals")
	if want := len(shipped(t)) + 2; len(got.Runs) != want {
		t.Errorf("%d runs, want %d: the shipped ones and two of the kept", len(got.Runs), want)
	}
	// Older than every shipped run, but the only whole one on this release.
	if got.Default != "2020-01-01-m-high" {
		t.Errorf("default %q", got.Default)
	}
	if len(got.Unreadable) != 1 || got.Unreadable[0].Name != "2020-01-03-m-high.json" || got.Unreadable[0].Reason == "" {
		t.Errorf("unreadable %+v", got.Unreadable)
	}
	for _, r := range got.Runs {
		if (r.Origin == evalInstance) != strings.HasPrefix(r.ID, "2020-") {
			t.Errorf("%s is %s", r.ID, r.Origin)
		}
	}
}

func TestEvals_DefaultIsTheNewestWhenNoneIsOnTheRelease(t *testing.T) {
	runs := []evalRunBody{{ID: "two cases", Partial: true}}
	if got := defaultEvalRun(runs); got != "two cases" {
		t.Errorf("default %q of a partial run alone", got)
	}
	runs = append(runs, evalRunBody{ID: "new"}, evalRunBody{ID: "old"})
	if got := defaultEvalRun(runs); got != "new" {
		t.Errorf("default %q, want the newest whole run", got)
	}
	runs = append(runs, evalRunBody{ID: "incomplete", Origin: evalInstance, OnRelease: true, Tally: evalTallyBody{Incomplete: 1}},
		evalRunBody{ID: "trial", Origin: evalInstance, OnRelease: true, trial: true},
		evalRunBody{ID: "shipped", Origin: evalShipped, OnRelease: true})
	if got := defaultEvalRun(runs); got != "shipped" {
		t.Errorf("default %q, want the shipped run on the release", got)
	}
	if got := defaultEvalRun(nil); got != "" {
		t.Errorf("default of none %q", got)
	}
}

// The page's groups hold every case once and add up to the run's figures.
func TestEvals_GroupsAddUp(t *testing.T) {
	h := newDashHarness(t)
	for _, run := range shipped(t) {
		got := getEvals[evalDetailBody](t, h, "/api/dashboard/evals/"+run.ID)
		cases, seeded, caught := 0, 0, 0
		for _, g := range got.Groups {
			if g.Tally.Cases != len(g.Cases) {
				t.Errorf("%s, %s: %d cases, tally %d", run.ID, g.Kind, len(g.Cases), g.Tally.Cases)
			}
			cases += len(g.Cases)
			for _, c := range g.Cases {
				seeded, caught = seeded+c.Seeded, caught+c.Caught
				if len(c.Expected) != c.Seeded {
					t.Errorf("%s, %s: %d expectations for %d seeded", run.ID, c.Name, len(c.Expected), c.Seeded)
				}
			}
		}
		if y := got.Run.Tally; cases != y.Cases || seeded != y.Seeded || caught != y.Caught {
			t.Errorf("%s: cases add up to %d, %d of %d; the run says %+v", run.ID, cases, caught, seeded, y)
		}
	}
}

func TestEvals_CaseShowsCodeWithMarksOrThatItIsGone(t *testing.T) {
	h := newDashHarness(t)
	h.st.evalRuns = []store.EvalRun{{Name: "2020-01-01-m-high.json",
		Report: []byte(`{"Model":"m","Effort":"high","Results":[{"Case":"gone-case","Outcome":"ok"},{"Case":"nil-deref","Outcome":"timed_out"}]}`)}}
	got := getEvals[evalDetailBody](t, h, "/api/dashboard/evals/2020-01-01-m-high")
	seen := map[string]evalCaseBody{}
	for _, g := range got.Groups {
		for _, c := range g.Cases {
			seen[c.Name] = c
		}
	}
	if c := seen["gone-case"]; c.InCorpus || len(c.Files) != 0 || c.Deviates {
		t.Errorf("gone-case: %+v", c)
	}
	c := seen["nil-deref"]
	if !c.InCorpus || c.Description == "" || len(c.Files) == 0 || c.Incomplete == "" || !c.Deviates {
		t.Fatalf("nil-deref: %+v", c)
	}
	marks := 0
	for _, f := range c.Files {
		marks += len(f.Marks)
	}
	if marks == 0 && !c.Files[0].IsDiff {
		t.Error("nil-deref shows its code without the seeded lines")
	}
	if got.Run.CorpusState != evalNotRecorded || got.Run.OnRelease || got.Run.Seconds != nil || got.Run.CostUSD != nil {
		t.Errorf("what the run did not record reads as recorded: %+v", got.Run)
	}
}

// Code the run's model never saw is not shown beside its findings.
func TestEvals_ChangedCaseShowsNoCode(t *testing.T) {
	h := newDashHarness(t)
	got := getEvals[evalDetailBody](t, h, "/api/dashboard/evals/2026-11-23-mimo-v2.6-pro-high-run2")
	changed := map[string]bool{}
	for _, g := range got.Groups {
		for _, c := range g.Cases {
			if c.Changed != (len(c.Files) == 0 && c.InCorpus) {
				t.Errorf("%s: changed %v with %d files", c.Name, c.Changed, len(c.Files))
			}
			changed[c.Name] = c.Changed
		}
	}
	if !changed["edge-early-return-skips-check"] || changed["nil-deref"] {
		t.Errorf("changed: %v", changed)
	}
}

// The download is the kept bytes, and a name a release ships for another run
// still reaches the instance's own.
func TestEvals_DownloadIsByteIdentical(t *testing.T) {
	h := newDashHarness(t)
	ship := shipped(t)[0]
	mine := append(bytes.Clone(ship.Raw), '\n')
	h.st.evalRuns = []store.EvalRun{{Name: ship.ID + ".json", Report: mine}}
	for id, want := range map[string][]byte{ship.ID: ship.Raw, ship.ID + "@instance": mine} {
		w := h.get(t, "/api/dashboard/evals/"+id+"/run.json")
		if w.Code != http.StatusOK || !bytes.Equal(w.Body.Bytes(), want) {
			t.Errorf("%s: %d, %d bytes, want %d", id, w.Code, w.Body.Len(), len(want))
		}
		if cd := w.Header().Get("Content-Disposition"); cd != "attachment; filename="+ship.ID+".json" {
			t.Errorf("%s: Content-Disposition %q", id, cd)
		}
	}
}

func TestEvals_UnknownRunAndFailingStore(t *testing.T) {
	h := newDashHarness(t)
	for _, path := range []string{"/api/dashboard/evals/nope", "/api/dashboard/evals/nope/run.json"} {
		if w := h.get(t, path); w.Code != http.StatusNotFound {
			t.Errorf("%s: %d", path, w.Code)
		}
	}
	h.st.err = errors.New("password=hunter2")
	w := h.get(t, "/api/dashboard/evals")
	if w.Code != http.StatusInternalServerError || strings.Contains(w.Body.String(), "hunter2") {
		t.Errorf("%d %s", w.Code, w.Body)
	}
}
