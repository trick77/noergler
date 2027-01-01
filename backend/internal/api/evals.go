package api

import (
	"bytes"
	"context"
	"fmt"
	"mime"
	"net/http"
	"slices"
	"strings"
	"sync"
	"time"

	"github.com/trick77/ship/kit/httpx"

	"github.com/trick77/noergler/internal/diff"
	"github.com/trick77/noergler/internal/evals"
	"github.com/trick77/noergler/internal/prompts"
)

// The evals page: the runs the release ships with and those made on this
// instance. It starts none. Every figure is evals.Tally's, never counted here
// or in the browser. The shipped runs load on the first request, so a broken
// file fails these routes and never the boot.

// Where a run comes from.
const (
	evalShipped  = "shipped"
	evalInstance = "instance"
)

// How a run's corpus or prompt compares with the release's.
const (
	evalCurrent     = "current"
	evalOther       = "other"
	evalNotRecorded = "not_recorded"
)

type evalsBody struct {
	// Corpus and Prompt are the fingerprints this release ships.
	Corpus string `json:"corpus"`
	Prompt string `json:"prompt"`
	// Default is the run to show when none is asked for, "" without any.
	Default    string               `json:"default"`
	Runs       []evalRunBody        `json:"runs"`
	Unreadable []evalUnreadableBody `json:"unreadable"`
}

// evalUnreadableBody is a run kept on this instance that does not load: paid
// for, so it is named rather than left out.
type evalUnreadableBody struct {
	Name   string `json:"name"`
	Reason string `json:"reason"`
}

type evalRunBody struct {
	ID     string `json:"id"`
	Origin string `json:"origin"`
	Date   string `json:"date"`
	Number int    `json:"number"`
	// KeptAt is null on a shipped run made elsewhere: its file has the day
	// alone.
	KeptAt *string `json:"kept_at"`
	Model  string  `json:"model"`
	Effort string  `json:"effort"`
	// Version, Corpus and Prompt are "" on runs that did not record them.
	Version     string `json:"version"`
	Corpus      string `json:"corpus"`
	CorpusState string `json:"corpus_state"`
	Prompt      string `json:"prompt"`
	PromptState string `json:"prompt_state"`
	// OnRelease: a whole run of exactly what this release ships.
	OnRelease bool `json:"on_release"`
	// Selection: it ran only some of its corpus' cases, by choice (Partial) or
	// because the model takes no images (RunInfo.Blind). The latter is still all the model can
	// run, so it counts as whole for OnRelease and the default.
	Selection bool `json:"selection"`
	Partial   bool `json:"-"`
	Draft     bool `json:"draft"`
	// Trial: at a model or level its team is not on. For the default run alone.
	Trial bool `json:"-"`
	Tools bool `json:"tools"`
	// Seconds is null on runs that did not record it, CostUSD when a call
	// went unpriced.
	Seconds *float64 `json:"seconds"`
	CostUSD *string  `json:"cost_usd"`
	// Per case, so runs of different size compare. Six decimals: a case costs
	// a fraction of a cent. Output is null on runs that did not record tokens.
	CostPerCaseUSD *string       `json:"cost_per_case_usd"`
	OutputPerCase  *int64        `json:"output_per_case"`
	Tally          evalTallyBody `json:"tally"`
}

type evalTallyBody struct {
	Cases         int `json:"cases"`
	Deviating     int `json:"deviating"`
	Seeded        int `json:"seeded"`
	Caught        int `json:"caught"`
	Extra         int `json:"extra"`
	ControlExtra  int `json:"control_extra"`
	Controls      int `json:"controls"`
	ControlsClean int `json:"controls_clean"`
	FalseTasks    int `json:"false_tasks"`
	FalseFixed    int `json:"false_fixed"`
	Repeated      int `json:"repeated"`
	Dropped       int `json:"dropped"`
	Incomplete    int `json:"incomplete"`
}

type evalDetailBody struct {
	Run    evalRunBody     `json:"run"`
	Groups []evalGroupBody `json:"groups"`
}

type evalGroupBody struct {
	Kind  string         `json:"kind"`
	Tally evalTallyBody  `json:"tally"`
	Cases []evalCaseBody `json:"cases"`
}

// evalCaseBody is a case as the run left it. Description and Files are the
// shipped corpus', empty when it no longer has the case (InCorpus).
type evalCaseBody struct {
	Name        string             `json:"name"`
	InCorpus    bool               `json:"in_corpus"`
	Description string             `json:"description"`
	Control     bool               `json:"control"`
	Deviates    bool               `json:"deviates"`
	Incomplete  string             `json:"incomplete"`
	Seeded      int                `json:"seeded"`
	Caught      int                `json:"caught"`
	Extra       int                `json:"extra"`
	FalseTasks  int                `json:"false_tasks"`
	FalseFixed  []string           `json:"false_fixed"`
	Repeated    []string           `json:"repeated"`
	Expected    []evalExpectedBody `json:"expected"`
	Findings    []evalFindingBody  `json:"findings"`
	Dropped     []evalDroppedBody  `json:"dropped"`
	Files       []evalFileBody     `json:"files"`
	// Changed: the run names files the shipped case does not have, so Files
	// is left empty rather than show code the model never saw.
	Changed bool `json:"changed"`
}

type evalExpectedBody struct {
	ID string `json:"id"`
	// File and Lines are empty where the expectation has no place: an earlier
	// finding the push fixes, a screenshot without lines.
	File  string `json:"file"`
	Lines []int  `json:"lines"`
	Why   string `json:"why"`
	Found bool   `json:"found"`
	// Miss is why the closest candidate did not count, on a miss.
	Miss string `json:"miss"`
}

type evalFindingBody struct {
	File     string `json:"file"`
	Line     int    `json:"line"`
	Severity string `json:"severity"`
	Headline string `json:"headline"`
	Comment  string `json:"comment"`
	// Expected: it is the finding a seeded bug was matched to.
	Expected bool `json:"expected"`
}

type evalDroppedBody struct {
	File     string `json:"file"`
	Line     int    `json:"line"`
	Headline string `json:"headline"`
	Reason   string `json:"reason"`
}

// evalFileBody is a file of the case: its content, or its diff when the case
// shows the model no more than that.
type evalFileBody struct {
	Path   string `json:"path"`
	Text   string `json:"text"`
	IsDiff bool   `json:"is_diff"`
	// Marks are the inclusive line windows of the seeded bugs, none on a diff.
	Marks [][2]int `json:"marks"`
}

// evalCorpus is the shipped corpus by case name.
var evalCorpus = sync.OnceValues(func() (map[string]evals.Case, error) {
	cases, err := evals.LoadCorpus()
	if err != nil {
		return nil, err
	}
	out := make(map[string]evals.Case, len(cases))
	for _, c := range cases {
		out[c.Name] = c
	}
	return out, nil
})

// evalRun is a run and where it comes from.
type evalRun struct {
	evals.StoredRun
	origin string
}

// evalRuns are all runs, newest first, and the kept ones that do not load. A
// kept run whose bytes the release ships is that shipped run, listed once.
func (d Deps) evalRuns(ctx context.Context) ([]evalRun, []evalUnreadableBody, error) {
	shipped, err := evals.ShippedRuns()
	if err != nil {
		return nil, nil, fmt.Errorf("shipped runs: %w", err)
	}
	kept, err := d.DashboardStore.EvalRuns(ctx)
	if err != nil {
		return nil, nil, fmt.Errorf("EvalRuns: %w", err)
	}
	all := slices.Clone(shipped)
	origin := make(map[string]string, len(shipped)+len(kept))
	for _, r := range shipped {
		origin[r.ID] = evalShipped
	}
	unreadable := []evalUnreadableBody{}
	for _, k := range kept {
		// all starts with the shipped runs, in their order. The instance still
		// knows when it made this one.
		if i := slices.IndexFunc(shipped, func(s evals.StoredRun) bool { return bytes.Equal(s.Raw, k.Report) }); i >= 0 {
			all[i].KeptAt = k.CreatedAt
			continue
		}
		run, err := evals.ParseRun(k.Name, k.Report)
		if err != nil {
			unreadable = append(unreadable, evalUnreadableBody{Name: k.Name, Reason: err.Error()})
			continue
		}
		// A later release may ship another run under the same name.
		if origin[run.ID] != "" {
			run.ID += "@" + evalInstance
		}
		origin[run.ID] = evalInstance
		run.KeptAt = k.CreatedAt
		all = append(all, run)
	}
	evals.SortRuns(all)
	out := make([]evalRun, len(all))
	for i, r := range all {
		out[i] = evalRun{StoredRun: r, origin: origin[r.ID]}
	}
	return out, unreadable, nil
}

// evalsList serves every run's figures.
func (d Deps) evalsList(w http.ResponseWriter, r *http.Request) {
	runs, unreadable, err := d.evalRuns(r.Context())
	if err != nil {
		httpx.ServerError(w, r, fmt.Errorf("dashboard: evals: %w", err), "could not read the eval runs")
		return
	}
	corpus, err := evalCorpus()
	if err != nil {
		httpx.ServerError(w, r, fmt.Errorf("dashboard: evals: corpus: %w", err), "could not read the eval corpus")
		return
	}
	body := evalsBody{
		Corpus: evals.CorpusVersion(), Prompt: evals.PromptVersion(prompts.Review),
		Runs: make([]evalRunBody, 0, len(runs)), Unreadable: unreadable,
	}
	for _, run := range runs {
		body.Runs = append(body.Runs, newEvalRunBody(run, len(corpus)))
	}
	body.Default = defaultEvalRun(body.Runs)
	httpx.WriteJSON(w, http.StatusOK, body)
}

// defaultEvalRun is the run that says most about what is deployed: the newest
// complete one on the release's corpus and prompt, made here before shipped,
// else the newest complete one, else the newest of all. A trial of a model or
// level its team is not on says nothing about that, however new.
func defaultEvalRun(runs []evalRunBody) string {
	whole := func(r evalRunBody) bool { return !r.Partial && !r.Draft && !r.Trial && r.Tally.Incomplete == 0 }
	for _, good := range []func(evalRunBody) bool{
		func(r evalRunBody) bool { return whole(r) && r.OnRelease && r.Origin == evalInstance },
		func(r evalRunBody) bool { return whole(r) && r.OnRelease },
		whole,
		func(evalRunBody) bool { return true },
	} {
		if i := slices.IndexFunc(runs, good); i >= 0 {
			return runs[i].ID
		}
	}
	return ""
}

// findEvalRun answers the request's run, or writes the error itself.
func (d Deps) findEvalRun(w http.ResponseWriter, r *http.Request) (evalRun, bool) {
	runs, _, err := d.evalRuns(r.Context())
	if err != nil {
		httpx.ServerError(w, r, fmt.Errorf("dashboard: evals: %w", err), "could not read the eval runs")
		return evalRun{}, false
	}
	i := slices.IndexFunc(runs, func(run evalRun) bool { return run.ID == r.PathValue("id") })
	if i < 0 {
		httpx.WriteError(w, http.StatusNotFound, "no such eval run")
		return evalRun{}, false
	}
	return runs[i], true
}

// evalsRun serves one run with its cases.
func (d Deps) evalsRun(w http.ResponseWriter, r *http.Request) {
	run, ok := d.findEvalRun(w, r)
	if !ok {
		return
	}
	corpus, err := evalCorpus()
	if err != nil {
		httpx.ServerError(w, r, fmt.Errorf("dashboard: evals: corpus: %w", err), "could not read the eval corpus")
		return
	}
	body := evalDetailBody{Run: newEvalRunBody(run, len(corpus)), Groups: []evalGroupBody{}}
	for _, kind := range evals.Kinds {
		var results []evals.Result
		for _, res := range run.Results {
			if res.Kind() == kind {
				results = append(results, res)
			}
		}
		if len(results) == 0 {
			continue
		}
		g := evalGroupBody{Kind: string(kind), Tally: evalTallyBody(evals.TallyOf(results))}
		for _, res := range results {
			known, ok := corpus[res.Case]
			g.Cases = append(g.Cases, newEvalCaseBody(res, known, ok))
		}
		body.Groups = append(body.Groups, g)
	}
	httpx.WriteJSON(w, http.StatusOK, body)
}

// evalsRunFile serves the report as recorded, byte for byte: committed to
// results/ it is recognised as this run.
func (d Deps) evalsRunFile(w http.ResponseWriter, r *http.Request) {
	run, ok := d.findEvalRun(w, r)
	if !ok {
		return
	}
	name := strings.TrimSuffix(run.ID, "@"+evalInstance) + ".json"
	w.Header().Set("Content-Type", "application/json")
	w.Header().Set("Content-Disposition", mime.FormatMediaType("attachment", map[string]string{"filename": name}))
	_, _ = w.Write(run.Raw)
}

func evalState(recorded, shipped string) string {
	switch recorded {
	case "":
		return evalNotRecorded
	case shipped:
		return evalCurrent
	}
	return evalOther
}

// newEvalRunBody is a run's figures; cases is the size of the shipped corpus.
func newEvalRunBody(r evalRun, cases int) evalRunBody {
	b := evalRunBody{
		ID: r.ID, Origin: r.origin, Date: r.Date.Format(time.DateOnly), Number: r.Number,
		Model: r.Model, Effort: r.Effort, Version: r.Version,
		Corpus: r.Corpus, CorpusState: evalState(r.Corpus, evals.CorpusVersion()),
		Prompt: r.Prompt, PromptState: evalState(r.Prompt, evals.PromptVersion(prompts.Review)),
		Partial: r.Partial, Draft: r.Draft, Trial: r.Trial, Tools: r.Tools,
		CostUSD: usd(r.CostNanoUSD), CostPerCaseUSD: usd6(r.CostPerCase()), OutputPerCase: r.OutputPerCase(),
		Tally: evalTallyBody(r.Tally()),
	}
	// Up to 0.3.99 a run did not record Blind: its size tells, as long as its
	// corpus is the shipped one.
	b.Selection = r.Partial || r.Blind > 0 || (b.CorpusState == evalCurrent && b.Tally.Cases < cases)
	b.OnRelease = b.CorpusState == evalCurrent && b.PromptState == evalCurrent && !b.Partial && !b.Draft
	if r.Seconds > 0 {
		b.Seconds = &r.Seconds
	}
	if !r.KeptAt.IsZero() {
		at := r.KeptAt.UTC().Format(time.RFC3339)
		b.KeptAt = &at
	}
	return b
}

// newEvalCaseBody is a result beside its case, known only when ok.
func newEvalCaseBody(r evals.Result, known evals.Case, ok bool) evalCaseBody {
	b := evalCaseBody{
		Name: r.Case, InCorpus: ok, Description: known.Description,
		Control: r.Control(), Deviates: r.Deviates(), Incomplete: r.Incomplete(),
		Seeded: r.Expected(), Caught: r.Found(), Extra: r.Extra, FalseTasks: r.FalseTasks,
		FalseFixed: orEmpty(r.FalseFixed), Repeated: orEmpty(r.Repeated),
		Expected: []evalExpectedBody{}, Findings: []evalFindingBody{}, Dropped: []evalDroppedBody{}, Files: []evalFileBody{},
	}
	matched := map[int]bool{}
	for _, m := range r.Matches {
		if m.Found {
			matched[m.Finding] = true
		}
		b.Expected = append(b.Expected, evalExpectedBody{ID: m.Expected.ID, File: m.Expected.File,
			Lines: m.Expected.Lines[:], Why: m.Expected.Why, Found: m.Found, Miss: missText(m.Found, m.Why)})
	}
	for _, m := range r.VisualMatches {
		b.Expected = append(b.Expected, evalExpectedBody{ID: m.Expected.ID, File: m.Expected.Path,
			Lines: []int{}, Why: m.Expected.Why, Found: m.Found, Miss: missText(m.Found, m.Why)})
	}
	for _, m := range r.FixedMatches {
		b.Expected = append(b.Expected, evalExpectedBody{ID: m.Expected.ID,
			Lines: []int{}, Why: m.Expected.Why, Found: m.Found, Miss: missText(m.Found, m.Why)})
	}
	for i, f := range r.Findings {
		b.Findings = append(b.Findings, evalFindingBody{File: f.File, Line: f.Line, Severity: f.Severity,
			Headline: deref(f.Headline), Comment: f.Comment, Expected: matched[i]})
	}
	for _, x := range r.Dropped {
		b.Dropped = append(b.Dropped, evalDroppedBody{File: x.Finding.File, Line: x.Finding.Line,
			Headline: deref(x.Finding.Headline), Reason: string(x.Reason)})
	}
	if b.Changed = ok && caseChanged(r, known); b.Changed {
		return b
	}
	for _, f := range known.Files {
		file := evalFileBody{Path: f.Path, Text: f.Content, Marks: [][2]int{}}
		if !f.ContentFetched {
			file.Text, file.IsDiff = f.Diff, true
		} else {
			for _, e := range known.Expected {
				if e.File == f.Path {
					file.Marks = append(file.Marks, e.Lines)
				}
			}
		}
		b.Files = append(b.Files, file)
	}
	return b
}

// caseChanged reports whether the run's case was about other files than the
// shipped one. A kept finding is always on a file the prompt showed.
func caseChanged(r evals.Result, known evals.Case) bool {
	has := func(path string) bool {
		return slices.ContainsFunc(known.Files, func(f diff.FileReviewData) bool { return f.Path == path })
	}
	for _, m := range r.Matches {
		if !has(m.Expected.File) {
			return true
		}
	}
	for _, f := range r.Findings {
		if !has(f.File) {
			return true
		}
	}
	return false
}

func missText(found bool, why string) string {
	if found {
		return ""
	}
	return why
}

func orEmpty(s []string) []string {
	if s == nil {
		return []string{}
	}
	return s
}
