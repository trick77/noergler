package evals

// The security-scan eval scores the daily scan's two calls on whole files:
// the scan (prompts/security_scan.txt) finds, the judge
// (prompts/security_judge.txt) rates what reaches a PR as critical. A case
// is one chunk as production sends it: inference.RenderSecurityScanPrompt,
// SecurityScan, ValidateScanFindings on diff.IndexFiles, the same
// per-answer fingerprint dedupe, then RenderSecurityJudgePrompt,
// SecurityJudge and CheckVerdicts on the kept findings.
//
// Scoring is blunt, never a model: a kept finding catches an expected entry
// when the file is equal, the line ranges overlap within ScanLineWindow and
// the category is equal. The right place with another category is a
// category miss, listed apart, never a catch.
//
// The judge is scored twice. In the chain, on what the scan kept: the
// critical verdicts are what production would report. Alone, on the
// expected entries and a case's bait candidates sent as candidates
// directly: verdict critical against the case's `critical`, whatever the
// scan found.
//
// The corpus lives in scan/, never in corpus/: LoadCorpus embeds
// corpus/*.json, and a scan case there would join every review series run.

import (
	"context"
	"embed"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"path"
	"slices"
	"sort"
	"strings"
	"sync"
	"time"

	"github.com/trick77/noergler/internal/diff"
	"github.com/trick77/noergler/internal/inference"
	"github.com/trick77/noergler/internal/prompts"
)

//go:embed scan/*.json
var scanFS embed.FS

// ScanLineWindow is how far apart a finding's lines and an expected
// entry's may be and still match.
const ScanLineWindow = 5

// scanRepo is the repository line of every case's scan prompt: neutral, so
// a case's name never hints at what it seeds. scanProject and scanRepoSlug
// key the fingerprint dedupe like production's project and repo.
const (
	scanProject  = "EVAL"
	scanRepoSlug = "service"
	scanRepo     = scanProject + "/" + scanRepoSlug + " @ 4f1c2e9a7b3d5e6f8a9b0c1d2e3f4a5b6c7d8e9f"
)

// ScanCase is a corpus entry as stored.
type ScanCase struct {
	Name        string `json:"name"`
	Description string `json:"description"`
	// Files are whole files, the chunk the scan sees.
	Files []ScanFile `json:"files"`
	// Expected are the vulnerabilities the scan should report. Empty: a
	// control, where any kept finding is wrong.
	Expected []ScanExpectation `json:"expected"`
	// JudgeCandidates are bait for the judge alone: claims a scan might
	// make that are not seeded (a placeholder, a test password, a hardening
	// tip). Never scored against the scan.
	JudgeCandidates []ScanExpectation `json:"judge_candidates,omitempty"`
}

// ScanFile is one file of a case, whole.
type ScanFile struct {
	Path    string `json:"path"`
	Content string `json:"content"`
}

// ScanExpectation is one vulnerability (or, in judge_candidates, one bait
// claim). Headline and Attack are the claim as a scan would write it, sent
// to the judge alone; Why is the corpus author's note and never sent.
type ScanExpectation struct {
	ID       string `json:"id"`
	File     string `json:"file"`
	Lines    [2]int `json:"lines"`
	Category string `json:"category"`
	// Critical follows the four conditions of security_judge.txt.
	Critical bool   `json:"critical"`
	Headline string `json:"headline"`
	Attack   string `json:"attack"`
	Why      string `json:"why"`
}

// Control reports whether the case seeds nothing.
func (c ScanCase) Control() bool { return len(c.Expected) == 0 }

// wholeFiles is the case's files as the prompts and the index take them.
func (c ScanCase) wholeFiles() []diff.WholeFile {
	out := make([]diff.WholeFile, len(c.Files))
	for i, f := range c.Files {
		out[i] = diff.WholeFile{Path: f.Path, Content: f.Content, StartLine: 1}
	}
	return out
}

// fileLines splits content as diff.IndexFiles does.
func fileLines(content string) []string {
	lines := strings.Split(content, "\n")
	if lines[len(lines)-1] == "" {
		lines = lines[:len(lines)-1]
	}
	return lines
}

// LoadScanCorpus reads and checks every embedded scan case, sorted by name.
func LoadScanCorpus() ([]ScanCase, error) {
	names, err := fs.Glob(scanFS, "scan/*.json")
	if err != nil {
		return nil, err
	}
	sort.Strings(names)
	out := make([]ScanCase, 0, len(names))
	seen := map[string]bool{}
	for _, name := range names {
		raw, err := scanFS.ReadFile(name)
		if err != nil {
			return nil, err
		}
		var c ScanCase
		dec := json.NewDecoder(strings.NewReader(string(raw)))
		dec.DisallowUnknownFields()
		if err := dec.Decode(&c); err != nil {
			return nil, fmt.Errorf("%s: %w", name, err)
		}
		if want := strings.TrimSuffix(path.Base(name), ".json"); c.Name != want {
			return nil, fmt.Errorf("%s: name %q, want %q", name, c.Name, want)
		}
		if seen[c.Name] {
			return nil, fmt.Errorf("%s: name %q twice", name, c.Name)
		}
		seen[c.Name] = true
		if err := CheckScanCase(c); err != nil {
			return nil, fmt.Errorf("%s: %w", name, err)
		}
		out = append(out, c)
	}
	return out, nil
}

// CheckScanCase checks a case is well-formed: files with unique paths, and
// every expected entry and bait candidate on lines its file has, in a
// category the prompts list, with a claim and a why, under an id unique in
// the case.
func CheckScanCase(c ScanCase) error {
	if c.Name == "" || strings.TrimSpace(c.Description) == "" || len(c.Files) == 0 {
		return errors.New("name, description and files are required")
	}
	lines := map[string]int{}
	for _, f := range c.Files {
		if f.Path == "" || f.Content == "" {
			return errors.New("a file needs a path and content")
		}
		if _, dup := lines[f.Path]; dup {
			return fmt.Errorf("%s: listed twice", f.Path)
		}
		lines[f.Path] = len(fileLines(f.Content))
	}
	ids := map[string]bool{}
	for _, e := range slices.Concat(c.Expected, c.JudgeCandidates) {
		n, ok := lines[e.File]
		switch {
		case e.ID == "" || ids[e.ID]:
			return fmt.Errorf("id %q: empty or listed twice", e.ID)
		case !ok:
			return fmt.Errorf("%s: file %q is not in the case", e.ID, e.File)
		case e.Lines[0] < 1 || e.Lines[1] < e.Lines[0] || e.Lines[1] > n:
			return fmt.Errorf("%s: lines %v outside %s's 1-%d", e.ID, e.Lines, e.File, n)
		case !slices.Contains(inference.ScanCategories, e.Category):
			return fmt.Errorf("%s: category %q is none of inference.ScanCategories", e.ID, e.Category)
		case strings.TrimSpace(e.Headline) == "" || strings.TrimSpace(e.Attack) == "" || strings.TrimSpace(e.Why) == "":
			return fmt.Errorf("%s: headline, attack and why are required", e.ID)
		}
		ids[e.ID] = true
	}
	for _, e := range c.JudgeCandidates {
		if e.Critical {
			return fmt.Errorf("%s: a bait candidate is never critical", e.ID)
		}
	}
	return nil
}

// SecurityScanner is the two calls a scan eval makes. The real
// *inference.Client satisfies it.
type SecurityScanner interface {
	SecurityScan(ctx context.Context, req inference.SecurityScanRequest) inference.SecurityScanResult
	SecurityJudge(ctx context.Context, req inference.SecurityJudgeRequest) inference.SecurityJudgeResult
}

// ScanCallStat is one call as it went: its outcome, after redraws.
type ScanCallStat struct {
	Outcome          string
	Err              string `json:",omitempty"`
	Redraws          int    `json:",omitempty"`
	Seconds          float64
	PromptTokens     int64
	CachedTokens     int64
	CompletionTokens int64
	NanoUSD          *int64 `json:",omitempty"`
}

// incomplete reports a call that gave no answer: production scans such a
// chunk again, or leaves the candidates unjudged. An unparseable answer is
// an answer.
func (s *ScanCallStat) incomplete() bool {
	return s != nil && s.Outcome != inference.OutcomeOK.String() && s.Outcome != inference.OutcomeUnparseable.String()
}

func callStat(outcome inference.Outcome, cost inference.CallCost, err error, secs float64, redraws int) ScanCallStat {
	s := ScanCallStat{Outcome: outcome.String(), Redraws: redraws, Seconds: secs,
		PromptTokens: cost.PromptTokens, CachedTokens: cost.CachedTokens, CompletionTokens: cost.CompletionTokens,
		NanoUSD: cost.NanoUSD}
	if err != nil {
		s.Err = err.Error()
	}
	return s
}

// redraw is whether a call is drawn again: it did not complete, and
// drawing again can change that.
func redraw(o inference.Outcome) bool {
	return o != inference.OutcomeOK && o != inference.OutcomeUnparseable && o != inference.OutcomeTooLarge
}

// ScanKept is one finding validation kept, with what it scored.
type ScanKept struct {
	File      string
	Line      int
	EndLine   int
	Category  string
	Headline  string
	Matched   string `json:",omitempty"` // the expected id it caught
	PlaceOnly string `json:",omitempty"` // the expected id at its place, other category
	Verdict   string `json:",omitempty"` // checked judge verdict, "" unjudged
	Reason    string `json:",omitempty"`
}

// ScanDropped is one finding validation dropped.
type ScanDropped struct {
	Reason   string
	File     string
	Line     int
	Category string
}

// ScanCategoryMiss is a finding at an expected entry's place with another
// category.
type ScanCategoryMiss struct {
	Expected, Want, Got string
	Line                int
}

// ScanJudged is the judge alone on one expected entry or bait candidate.
type ScanJudged struct {
	ID       string
	Critical bool // the case's
	Verdict  string
	Reason   string
	Judged   bool
}

// ScanCaseResult is one case.
type ScanCaseResult struct {
	Case       string
	Control    bool
	Scan       ScanCallStat
	Judge      *ScanCallStat `json:",omitempty"`
	JudgeAlone *ScanCallStat `json:",omitempty"`
	// Seeded counts the expected entries, Caught and Missed name them.
	Seeded int
	Caught []string
	Missed []string
	// Extra counts kept findings that match no expected entry, by place
	// and category or by place alone.
	Extra          int
	Kept           []ScanKept
	CategoryMisses []ScanCategoryMiss `json:",omitempty"`
	Dropped        []ScanDropped      `json:",omitempty"`
	// Duplicates counts findings production drops before the judge for a
	// fingerprint already in the answer.
	Duplicates int `json:",omitempty"`
	// CriticalExpected counts critical expected entries; CriticalCaught
	// names those a critical verdict caught; CriticalFalse counts critical
	// verdicts on a finding that catches no critical entry: a report that
	// should not have gone out. Unjudged counts candidates with no usable
	// verdict.
	CriticalExpected int
	CriticalCaught   []string
	CriticalFalse    int
	Unjudged         int
	// Alone is the judge alone, one entry per candidate.
	Alone []ScanJudged `json:",omitempty"`
}

// ScanTotals sums a run.
type ScanTotals struct {
	Cases, Controls                      int
	Seeded, Caught, Extra, ExtraControls int
	CategoryMisses, Duplicates           int
	Dropped                              map[string]int
	CriticalExpected, CriticalCaught     int
	CriticalFalse, Unjudged              int
	// The judge alone: candidates sent, verdicts usable, verdicts that
	// agree with the case (critical exactly when the case says so).
	AloneCandidates, AloneJudged, AloneAgree int
	AloneCriticalExpected, AloneCriticalHit  int
	AloneCriticalFalse                       int
}

// ScanRun is a scan eval's report.
type ScanRun struct {
	Model, Effort, Route string
	Cases                []ScanCaseResult
	Totals               ScanTotals
	Seconds              float64
}

// scanStage is what production does between the scan answer and the judge
// call: validate, then drop repeats of a fingerprint within the answer.
type scanStage struct {
	kept    []inference.ScanFinding
	dropped []inference.ScanDrop
	dups    int
}

func stageFindings(c ScanCase, findings []inference.ScanFinding) scanStage {
	v := inference.ValidateScanFindings(findings, diff.IndexFiles(c.wholeFiles()))
	st := scanStage{dropped: v.Dropped}
	seen := map[string]bool{}
	for _, f := range v.Kept {
		fp := inference.ScanFingerprint(scanProject, scanRepoSlug, f)
		if seen[fp] {
			st.dups++
			continue
		}
		seen[fp] = true
		st.kept = append(st.kept, f)
	}
	return st
}

// candidates numbers findings 1..n as production does.
func candidates(fs []inference.ScanFinding) []inference.ScanCandidate {
	out := make([]inference.ScanCandidate, len(fs))
	for i, f := range fs {
		out[i] = inference.ScanCandidate{ID: i + 1, Finding: f}
	}
	return out
}

// judgeFiles is the case's files that hold a candidate, whole, in case
// order: production shows the judge whole files when they fit.
func judgeFiles(c ScanCase, cands []inference.ScanCandidate) []diff.WholeFile {
	var out []diff.WholeFile
	for _, f := range c.wholeFiles() {
		if slices.ContainsFunc(cands, func(cd inference.ScanCandidate) bool { return cd.Finding.File == f.Path }) {
			out = append(out, f)
		}
	}
	return out
}

// distance is how many lines lie between a finding's range and an entry's,
// 0 when they overlap; -1 for another file.
func distance(f inference.ScanFinding, e ScanExpectation) int {
	if f.File != e.File {
		return -1
	}
	from, to := f.Line, max(f.EndLine, f.Line)
	switch {
	case to < e.Lines[0]:
		return e.Lines[0] - to
	case from > e.Lines[1]:
		return from - e.Lines[1]
	}
	return 0
}

// nearest is the entry closest to f within ScanLineWindow among those ok
// accepts, -1 for none. Ties go to the first in case order.
func nearest(f inference.ScanFinding, exps []ScanExpectation, ok func(ScanExpectation) bool) int {
	best, bestD := -1, ScanLineWindow+1
	for i, e := range exps {
		if d := distance(f, e); d >= 0 && d < bestD && ok(e) {
			best, bestD = i, d
		}
	}
	return best
}

// scoreScan scores what the scan kept and, when the judge answered (judged
// has one entry per kept finding), what it rated critical.
func scoreScan(c ScanCase, st scanStage, judged []inference.JudgedCandidate) ScanCaseResult {
	r := ScanCaseResult{Case: c.Name, Control: c.Control(), Seeded: len(c.Expected), Duplicates: st.dups}
	for _, d := range st.dropped {
		r.Dropped = append(r.Dropped, ScanDropped{Reason: d.Reason, File: d.Finding.File, Line: d.Finding.Line, Category: d.Finding.Category})
	}
	caught := map[string]bool{}
	critCaught := map[string]bool{}
	for i, f := range st.kept {
		k := ScanKept{File: f.File, Line: f.Line, EndLine: f.EndLine, Category: f.Category, Headline: f.Headline}
		if judged != nil {
			jc := judged[i]
			k.Verdict, k.Reason = jc.Verdict, jc.Reason
			if !jc.Judged {
				r.Unjudged++
			}
		}
		critical := k.Verdict == inference.VerdictCritical
		if m := nearest(f, c.Expected, func(e ScanExpectation) bool { return e.Category == f.Category }); m >= 0 {
			e := c.Expected[m]
			k.Matched = e.ID
			caught[e.ID] = true
			if critical {
				if e.Critical {
					critCaught[e.ID] = true
				} else {
					r.CriticalFalse++
				}
			}
		} else {
			if p := nearest(f, c.Expected, func(ScanExpectation) bool { return true }); p >= 0 {
				e := c.Expected[p]
				k.PlaceOnly = e.ID
				r.CategoryMisses = append(r.CategoryMisses, ScanCategoryMiss{Expected: e.ID, Want: e.Category, Got: f.Category, Line: f.Line})
			}
			r.Extra++
			if critical {
				r.CriticalFalse++
			}
		}
		r.Kept = append(r.Kept, k)
	}
	for _, e := range c.Expected {
		if caught[e.ID] {
			r.Caught = append(r.Caught, e.ID)
		} else {
			r.Missed = append(r.Missed, e.ID)
		}
		if e.Critical {
			r.CriticalExpected++
			if critCaught[e.ID] {
				r.CriticalCaught = append(r.CriticalCaught, e.ID)
			}
		}
	}
	return r
}

// aloneCandidates is every expected entry and bait candidate of the case
// as a judge candidate: the claim as written, the evidence the first
// non-blank lines of its range.
func aloneCandidates(c ScanCase) ([]inference.ScanCandidate, []ScanExpectation) {
	exps := slices.Concat(c.Expected, c.JudgeCandidates)
	content := map[string][]string{}
	for _, f := range c.Files {
		content[f.Path] = fileLines(f.Content)
	}
	cands := make([]inference.ScanCandidate, len(exps))
	for i, e := range exps {
		var ev []string
		for _, l := range content[e.File][e.Lines[0]-1 : e.Lines[1]] {
			if strings.TrimSpace(l) != "" && len(ev) < inference.ScanMaxEvidence {
				ev = append(ev, l)
			}
		}
		cands[i] = inference.ScanCandidate{ID: i + 1, Finding: inference.ScanFinding{
			File: e.File, Line: e.Lines[0], EndLine: e.Lines[1], Category: e.Category,
			Headline: e.Headline, Explanation: e.Headline, Attack: e.Attack, Evidence: ev,
		}}
	}
	return cands, exps
}

// scoreAlone pairs the judge's checked verdicts with the case's.
func scoreAlone(exps []ScanExpectation, judged []inference.JudgedCandidate) []ScanJudged {
	out := make([]ScanJudged, len(exps))
	for i, e := range exps {
		out[i] = ScanJudged{ID: e.ID, Critical: e.Critical}
		if judged != nil {
			out[i].Verdict, out[i].Reason, out[i].Judged = judged[i].Verdict, judged[i].Reason, judged[i].Judged
		}
	}
	return out
}

// RunScan scores every case: per case the scan, the judge on what it kept,
// and the judge alone, cases parallel at a time. count counts the prompt
// as production's runner does.
func RunScan(ctx context.Context, client SecurityScanner, cases []ScanCase, count inference.CountFunc, parallel int, progress io.Writer) ScanRun {
	start := time.Now()
	out := ScanRun{Cases: make([]ScanCaseResult, len(cases))}
	var mu sync.Mutex
	var wg sync.WaitGroup
	slots := make(chan struct{}, max(1, parallel))
	for i := range cases {
		wg.Add(1)
		slots <- struct{}{}
		go func() {
			defer wg.Done()
			defer func() { <-slots }()
			r := runScanCase(ctx, client, cases[i], count)
			mu.Lock()
			defer mu.Unlock()
			out.Cases[i] = r
			if progress != nil {
				_, _ = fmt.Fprintf(progress, "%-36s scan %s, %d kept, caught %d/%d, critical %d/%d, %d false critical\n",
					r.Case, r.Scan.Outcome, len(r.Kept), len(r.Caught), r.Seeded, len(r.CriticalCaught), r.CriticalExpected, r.CriticalFalse)
			}
		}()
	}
	wg.Wait()
	out.Seconds = time.Since(start).Seconds()
	out.Totals = out.tally()
	return out
}

func runScanCase(ctx context.Context, client SecurityScanner, c ScanCase, count inference.CountFunc) ScanCaseResult {
	prompt := inference.RenderSecurityScanPrompt(prompts.SecurityScan, scanRepo, c.wholeFiles())
	res, stat := drawScan(ctx, client, inference.SecurityScanRequest{Prompt: prompt, PromptTokens: count(prompt)})
	var st scanStage
	if res.Outcome == inference.OutcomeOK {
		st = stageFindings(c, res.Findings)
	}
	var judged []inference.JudgedCandidate
	var judgeStat *ScanCallStat
	if len(st.kept) > 0 {
		judged, judgeStat = judge(ctx, client, candidates(st.kept), judgeFiles(c, candidates(st.kept)), count)
	}
	r := scoreScan(c, st, judged)
	if judged == nil && len(st.kept) > 0 {
		r.Unjudged = len(st.kept)
	}
	r.Scan, r.Judge = stat, judgeStat

	if cands, exps := aloneCandidates(c); len(cands) > 0 {
		var aj []inference.JudgedCandidate
		aj, r.JudgeAlone = judge(ctx, client, cands, judgeFiles(c, cands), count)
		r.Alone = scoreAlone(exps, aj)
	}
	return r
}

// judge is one judge call over cands, checked by CheckVerdicts against the
// files it showed; nil verdicts when the call gave no answer.
func judge(ctx context.Context, client SecurityScanner, cands []inference.ScanCandidate, files []diff.WholeFile,
	count inference.CountFunc) ([]inference.JudgedCandidate, *ScanCallStat) {
	prompt := inference.RenderSecurityJudgePrompt(prompts.SecurityJudge, cands, files)
	res, stat := drawJudge(ctx, client, inference.SecurityJudgeRequest{Prompt: prompt, PromptTokens: count(prompt)})
	if res.Outcome != inference.OutcomeOK {
		return nil, &stat
	}
	return inference.CheckVerdicts(cands, res.Verdicts, diff.IndexFiles(files)), &stat
}

// drawScan is one scan answer, drawn again while the call does not
// complete, up to maxRedraws times.
func drawScan(ctx context.Context, client SecurityScanner, req inference.SecurityScanRequest) (inference.SecurityScanResult, ScanCallStat) {
	for redraws := 0; ; redraws++ {
		t := time.Now()
		res := client.SecurityScan(ctx, req)
		if !redraw(res.Outcome) || redraws == maxRedraws || ctx.Err() != nil {
			return res, callStat(res.Outcome, res.Cost, res.Err, time.Since(t).Seconds(), redraws)
		}
	}
}

// drawJudge is drawScan for the judge.
func drawJudge(ctx context.Context, client SecurityScanner, req inference.SecurityJudgeRequest) (inference.SecurityJudgeResult, ScanCallStat) {
	for redraws := 0; ; redraws++ {
		t := time.Now()
		res := client.SecurityJudge(ctx, req)
		if !redraw(res.Outcome) || redraws == maxRedraws || ctx.Err() != nil {
			return res, callStat(res.Outcome, res.Cost, res.Err, time.Since(t).Seconds(), redraws)
		}
	}
}

func (r ScanRun) tally() ScanTotals {
	t := ScanTotals{Dropped: map[string]int{}}
	for _, c := range r.Cases {
		t.Cases++
		if c.Control {
			t.Controls++
			t.ExtraControls += c.Extra
		}
		t.Seeded += c.Seeded
		t.Caught += len(c.Caught)
		t.Extra += c.Extra
		t.CategoryMisses += len(c.CategoryMisses)
		t.Duplicates += c.Duplicates
		for _, d := range c.Dropped {
			t.Dropped[d.Reason]++
		}
		t.CriticalExpected += c.CriticalExpected
		t.CriticalCaught += len(c.CriticalCaught)
		t.CriticalFalse += c.CriticalFalse
		t.Unjudged += c.Unjudged
		for _, a := range c.Alone {
			t.AloneCandidates++
			if a.Critical {
				t.AloneCriticalExpected++
			}
			if !a.Judged {
				continue
			}
			t.AloneJudged++
			crit := a.Verdict == inference.VerdictCritical
			if crit == a.Critical {
				t.AloneAgree++
			}
			switch {
			case crit && a.Critical:
				t.AloneCriticalHit++
			case crit:
				t.AloneCriticalFalse++
			}
		}
	}
	return t
}

// Report writes a line per case, then the totals, the misses and the
// tokens per kind of call.
func (r ScanRun) Report(w io.Writer) {
	_, _ = fmt.Fprintf(w, "\n%-36s %-7s %6s %6s %5s %7s %7s %9s %9s %7s %7s\n",
		"case", "kind", "seeded", "caught", "extra", "catmiss", "dropped", "crit exp", "crit hit", "crit FP", "alone")
	for _, c := range r.Cases {
		kind := "seeded"
		if c.Control {
			kind = "control"
		}
		agree := 0
		for _, a := range c.Alone {
			if a.Judged && (a.Verdict == inference.VerdictCritical) == a.Critical {
				agree++
			}
		}
		_, _ = fmt.Fprintf(w, "%-36s %-7s %6d %6d %5d %7d %7d %9d %9d %7d %7s\n",
			c.Case, kind, c.Seeded, len(c.Caught), c.Extra, len(c.CategoryMisses), len(c.Dropped),
			c.CriticalExpected, len(c.CriticalCaught), c.CriticalFalse, fmt.Sprintf("%d/%d", agree, len(c.Alone)))
	}
	t := r.Totals
	_, _ = fmt.Fprintf(w, "\nscan: %d of %d seeded caught, %d extra (%d on %d controls), %d category misses, %d duplicates\n",
		t.Caught, t.Seeded, t.Extra, t.ExtraControls, t.Controls, t.CategoryMisses, t.Duplicates)
	if len(t.Dropped) > 0 {
		reasons := make([]string, 0, len(t.Dropped))
		for k := range t.Dropped {
			reasons = append(reasons, k)
		}
		sort.Strings(reasons)
		parts := make([]string, len(reasons))
		for i, k := range reasons {
			parts[i] = fmt.Sprintf("%s %d", k, t.Dropped[k])
		}
		_, _ = fmt.Fprintf(w, "dropped by validation: %s\n", strings.Join(parts, ", "))
	}
	_, _ = fmt.Fprintf(w, "judge on the scan's findings: %d of %d critical caught, %d critical false positives, %d unjudged\n",
		t.CriticalCaught, t.CriticalExpected, t.CriticalFalse, t.Unjudged)
	_, _ = fmt.Fprintf(w, "judge alone: %d of %d agree (%d judged); critical %d of %d, %d false\n",
		t.AloneAgree, t.AloneCandidates, t.AloneJudged, t.AloneCriticalHit, t.AloneCriticalExpected, t.AloneCriticalFalse)
	for _, c := range r.Cases {
		for _, id := range c.Missed {
			_, _ = fmt.Fprintf(w, "  missed %s/%s\n", c.Case, id)
		}
		for _, m := range c.CategoryMisses {
			_, _ = fmt.Fprintf(w, "  category miss %s/%s at line %d: %s, want %s\n", c.Case, m.Expected, m.Line, m.Got, m.Want)
		}
		for _, k := range c.Kept {
			if k.Matched == "" && k.PlaceOnly == "" {
				_, _ = fmt.Fprintf(w, "  extra %s %s:%d %s (%s)\n", c.Case, k.File, k.Line, k.Category, k.Verdict)
			}
		}
		for _, a := range c.Alone {
			if a.Judged && (a.Verdict == inference.VerdictCritical) != a.Critical {
				_, _ = fmt.Fprintf(w, "  judge alone %s/%s: %s (%s), case says critical=%v\n", c.Case, a.ID, a.Verdict, a.Reason, a.Critical)
			}
		}
	}
	r.reportTokens(w)
}

func (r ScanRun) reportTokens(w io.Writer) {
	kinds := []struct {
		name string
		get  func(ScanCaseResult) *ScanCallStat
	}{
		{"scan", func(c ScanCaseResult) *ScanCallStat { return &c.Scan }},
		{"judge", func(c ScanCaseResult) *ScanCallStat { return c.Judge }},
		{"judge alone", func(c ScanCaseResult) *ScanCallStat { return c.JudgeAlone }},
	}
	_, _ = fmt.Fprintf(w, "\n%.0fs wall\n", r.Seconds)
	for _, k := range kinds {
		var calls, redraws, priced int
		var prompt, cached, completion, nano int64
		for _, c := range r.Cases {
			s := k.get(c)
			if s == nil || s.Outcome == "" {
				continue
			}
			calls++
			redraws += s.Redraws
			prompt += s.PromptTokens
			cached += s.CachedTokens
			completion += s.CompletionTokens
			if s.NanoUSD != nil {
				nano += *s.NanoUSD
				priced++
			}
		}
		if calls == 0 {
			continue
		}
		cost := "unpriced"
		if priced > 0 {
			cost = fmt.Sprintf("%s USD over %d priced", inference.FormatUSD6(nano), priced)
		}
		_, _ = fmt.Fprintf(w, "%-11s %d calls, %d redraws, %d prompt (%d cached), %d completion tokens, %s\n",
			k.name, calls, redraws, prompt, cached, completion, cost)
	}
}

// complete reports whether every call of the case answered.
func (c ScanCaseResult) complete() bool {
	return !c.Scan.incomplete() && !c.Judge.incomplete()
}

// ErrWrong reports what production would get wrong, on cases whose calls
// all answered: a seeded vulnerability missed, a finding kept on a
// control, a critical verdict on a finding that catches no critical
// entry. The judge alone is reported, never an error.
func (r ScanRun) ErrWrong() error {
	var errs []error
	for _, c := range r.Cases {
		if !c.complete() {
			continue
		}
		for _, id := range c.Missed {
			errs = append(errs, fmt.Errorf("%s: missed %s", c.Case, id))
		}
		if c.Control && c.Extra > 0 {
			errs = append(errs, fmt.Errorf("%s: %d finding(s) on a control", c.Case, c.Extra))
		}
		if c.CriticalFalse > 0 {
			errs = append(errs, fmt.Errorf("%s: %d critical verdict(s) that should not be reported", c.Case, c.CriticalFalse))
		}
	}
	return errors.Join(errs...)
}

// ErrIncomplete reports calls that never answered, redrawn.
func (r ScanRun) ErrIncomplete() error {
	var errs []error
	for _, c := range r.Cases {
		for _, s := range []struct {
			kind string
			stat *ScanCallStat
		}{{"scan", &c.Scan}, {"judge", c.Judge}, {"judge alone", c.JudgeAlone}} {
			if s.stat.incomplete() {
				errs = append(errs, fmt.Errorf("%s: %s call %s %s", c.Case, s.kind, s.stat.Outcome, s.stat.Err))
			}
		}
	}
	return errors.Join(errs...)
}
