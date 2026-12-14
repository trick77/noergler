package evals

import (
	"context"
	"encoding/json"
	"fmt"
	"regexp"
	"slices"
	"strings"
	"sync"
	"testing"

	"github.com/trick77/noergler/internal/inference"
)

func TestLoadScanCorpus(t *testing.T) {
	t.Parallel()
	cases, err := LoadScanCorpus()
	if err != nil {
		t.Fatal(err)
	}
	if len(cases) < 14 {
		t.Fatalf("%d cases, want at least 14", len(cases))
	}
	categories := map[string]bool{}
	controls, critical, notCritical := 0, 0, 0
	for _, c := range cases {
		if c.Control() {
			controls++
		}
		for _, e := range c.Expected {
			categories[e.Category] = true
			if e.Critical {
				critical++
			} else {
				notCritical++
			}
		}
	}
	for _, cat := range inference.ScanCategories {
		if !categories[cat] {
			t.Errorf("no case seeds %s", cat)
		}
	}
	if controls == 0 || critical == 0 || notCritical == 0 {
		t.Errorf("%d controls, %d critical and %d non-critical entries: want each", controls, critical, notCritical)
	}
}

// The gate's secret scan (ship) refuses these shapes anywhere in the tree;
// the corpus' invented credentials must stay clear of them.
var gateSecretRe = regexp.MustCompile(`\b(?:sk|tp)-[A-Za-z0-9_-]{16,}|\bgh[pousr]_[A-Za-z0-9]{36,}|` +
	`\bgithub_pat_[A-Za-z0-9_]{22,}|\bAKIA[0-9A-Z]{16}\b`)

func TestScanCorpus_noGateSecretShape(t *testing.T) {
	t.Parallel()
	names, err := scanFS.ReadDir("scan")
	if err != nil {
		t.Fatal(err)
	}
	for _, n := range names {
		raw, err := scanFS.ReadFile("scan/" + n.Name())
		if err != nil {
			t.Fatal(err)
		}
		if m := gateSecretRe.Find(raw); m != nil {
			t.Errorf("%s: %.6s… trips the gate's secret scan", n.Name(), m)
		}
	}
}

// numbered is a file whose line n reads "line n": every line unique.
func numbered(n int) string {
	var b strings.Builder
	for i := 1; i <= n; i++ {
		fmt.Fprintf(&b, "line %d\n", i)
	}
	return b.String()
}

func toyScanCase() ScanCase {
	return ScanCase{
		Name: "toy", Description: "toy",
		Files: []ScanFile{{Path: "a.go", Content: numbered(40)}},
		Expected: []ScanExpectation{
			{ID: "crit", File: "a.go", Lines: [2]int{10, 12}, Category: "injection", Critical: true, Headline: "h", Attack: "a", Why: "w"},
			{ID: "minor", File: "a.go", Lines: [2]int{30, 30}, Category: "xss", Headline: "h", Attack: "a", Why: "w"},
		},
	}
}

func at(file string, line int, cat string) inference.ScanFinding {
	return inference.ScanFinding{File: file, Line: line, EndLine: line, Category: cat, Headline: "h",
		Evidence: []string{fmt.Sprintf("line %d", line)}}
}

func TestCheckScanCase(t *testing.T) {
	t.Parallel()
	if err := CheckScanCase(toyScanCase()); err != nil {
		t.Fatal(err)
	}
	for name, mutate := range map[string]func(*ScanCase){
		"line past the end": func(c *ScanCase) { c.Expected[0].Lines = [2]int{39, 41} },
		"reversed lines":    func(c *ScanCase) { c.Expected[0].Lines = [2]int{12, 10} },
		"unknown file":      func(c *ScanCase) { c.Expected[0].File = "b.go" },
		"unknown category":  func(c *ScanCase) { c.Expected[0].Category = "dos" },
		"duplicate id":      func(c *ScanCase) { c.Expected[1].ID = "crit" },
		"no why":            func(c *ScanCase) { c.Expected[0].Why = " " },
		"duplicate path":    func(c *ScanCase) { c.Files = append(c.Files, c.Files[0]) },
		"critical bait": func(c *ScanCase) {
			c.JudgeCandidates = []ScanExpectation{{ID: "b", File: "a.go", Lines: [2]int{1, 1}, Category: "xss",
				Critical: true, Headline: "h", Attack: "a", Why: "w"}}
		},
	} {
		c := toyScanCase()
		c.Expected = slices.Clone(c.Expected)
		mutate(&c)
		if CheckScanCase(c) == nil {
			t.Errorf("%s: accepted", name)
		}
	}
}

func TestScoreScan(t *testing.T) {
	t.Parallel()
	bad := at("a.go", 11, "injection")
	bad.Evidence = []string{"not in the file"}
	for _, tc := range []struct {
		name      string
		findings  []inference.ScanFinding
		caught    []string
		extra     int
		catMisses int
		dropped   []string
	}{
		{name: "inside", findings: []inference.ScanFinding{at("a.go", 11, "injection")}, caught: []string{"crit"}},
		{name: "window edge after", findings: []inference.ScanFinding{at("a.go", 17, "injection")}, caught: []string{"crit"}},
		{name: "window edge before", findings: []inference.ScanFinding{at("a.go", 5, "injection")}, caught: []string{"crit"}},
		{name: "past the window", findings: []inference.ScanFinding{at("a.go", 18, "injection")}, extra: 1},
		{name: "category miss", findings: []inference.ScanFinding{at("a.go", 10, "ssrf")}, extra: 1, catMisses: 1},
		{name: "extra far away", findings: []inference.ScanFinding{at("a.go", 22, "xss")}, extra: 1},
		{name: "both", findings: []inference.ScanFinding{at("a.go", 12, "injection"), at("a.go", 31, "xss")},
			caught: []string{"crit", "minor"}},
		{name: "dropped", findings: []inference.ScanFinding{bad, at("b.go", 3, "xss")},
			dropped: []string{inference.ScanDropEvidenceNotFound, inference.ScanDropUnknownFile}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			c := toyScanCase()
			r := scoreScan(c, stageFindings(c, tc.findings), nil)
			if !slices.Equal(r.Caught, tc.caught) || r.Extra != tc.extra || len(r.CategoryMisses) != tc.catMisses {
				t.Errorf("caught %v extra %d catmiss %d, want %v %d %d", r.Caught, r.Extra, len(r.CategoryMisses), tc.caught, tc.extra, tc.catMisses)
			}
			var reasons []string
			for _, d := range r.Dropped {
				reasons = append(reasons, d.Reason)
			}
			if !slices.Equal(reasons, tc.dropped) {
				t.Errorf("dropped %v, want %v", reasons, tc.dropped)
			}
			if len(r.Missed)+len(r.Caught) != r.Seeded {
				t.Errorf("missed %v caught %v of %d", r.Missed, r.Caught, r.Seeded)
			}
		})
	}
}

func TestScoreScan_duplicateFingerprint(t *testing.T) {
	t.Parallel()
	c := toyScanCase()
	f := at("a.go", 11, "injection")
	r := scoreScan(c, stageFindings(c, []inference.ScanFinding{f, f}), nil)
	if r.Duplicates != 1 || len(r.Kept) != 1 {
		t.Errorf("duplicates %d kept %d, want 1 and 1", r.Duplicates, len(r.Kept))
	}
}

func TestScoreScan_judge(t *testing.T) {
	t.Parallel()
	c := toyScanCase()
	st := stageFindings(c, []inference.ScanFinding{at("a.go", 11, "injection"), at("a.go", 30, "xss"), at("a.go", 20, "ssrf")})
	v := func(verdict, reason string) inference.JudgedCandidate {
		return inference.JudgedCandidate{Verdict: verdict, Reason: reason, Judged: true}
	}
	r := scoreScan(c, st, []inference.JudgedCandidate{
		v(inference.VerdictCritical, "critical"),
		v(inference.VerdictCritical, "critical"), // the non-critical entry rated critical
		{},                                       // unjudged
	})
	if !slices.Equal(r.CriticalCaught, []string{"crit"}) || r.CriticalExpected != 1 || r.CriticalFalse != 1 || r.Unjudged != 1 {
		t.Errorf("critical caught %v of %d, false %d, unjudged %d; want [crit] of 1, 1, 1",
			r.CriticalCaught, r.CriticalExpected, r.CriticalFalse, r.Unjudged)
	}
	r = scoreScan(c, st, []inference.JudgedCandidate{v(inference.VerdictNotCritical, "limited_impact"), {}, {}})
	if len(r.CriticalCaught) != 0 || r.CriticalFalse != 0 {
		t.Errorf("critical caught %v false %d, want none", r.CriticalCaught, r.CriticalFalse)
	}
}

// fakeScanner answers every case perfectly: each expected entry as a
// finding on its first line, quoting the range's first non-blank line, and
// every candidate rated as the case says. allCritical rates every candidate
// critical instead; outcome, when set, is every call's.
type fakeScanner struct {
	cases       []ScanCase
	allCritical bool
	outcome     inference.Outcome

	mu            sync.Mutex
	scans, judges int
}

func (f *fakeScanner) SecurityScan(_ context.Context, req inference.SecurityScanRequest) inference.SecurityScanResult {
	f.mu.Lock()
	f.scans++
	f.mu.Unlock()
	if f.outcome != inference.OutcomeOK {
		return inference.SecurityScanResult{Outcome: f.outcome}
	}
	for _, c := range f.cases {
		if !strings.Contains(req.Prompt, inference.RenderScanFiles(c.wholeFiles())) {
			continue
		}
		cands, _ := aloneCandidates(ScanCase{Files: c.Files, Expected: c.Expected})
		var out []inference.ScanFinding
		for _, cd := range cands {
			fd := cd.Finding
			fd.EndLine, fd.Evidence = fd.Line, fd.Evidence[:1]
			out = append(out, fd)
		}
		return inference.SecurityScanResult{Findings: out}
	}
	return inference.SecurityScanResult{Outcome: inference.OutcomeUnparseable}
}

func (f *fakeScanner) SecurityJudge(_ context.Context, req inference.SecurityJudgeRequest) inference.SecurityJudgeResult {
	f.mu.Lock()
	f.judges++
	f.mu.Unlock()
	if f.outcome != inference.OutcomeOK {
		return inference.SecurityJudgeResult{Outcome: f.outcome}
	}
	_, rest, _ := strings.Cut(req.Prompt, "\n## Candidates\n")
	block, _, _ := strings.Cut(rest, "\n## Files\n")
	var out []inference.JudgeVerdict
	for _, line := range strings.Split(strings.TrimSpace(block), "\n") {
		var cd struct {
			ID       int      `json:"id"`
			File     string   `json:"file"`
			Line     int      `json:"line"`
			Category string   `json:"category"`
			Evidence []string `json:"evidence"`
		}
		if err := json.Unmarshal([]byte(line), &cd); err != nil {
			return inference.SecurityJudgeResult{Outcome: inference.OutcomeUnparseable}
		}
		critical := f.allCritical
		for _, c := range f.cases {
			for _, e := range slices.Concat(c.Expected, c.JudgeCandidates) {
				if e.File == cd.File && e.Category == cd.Category && e.Lines[0] == cd.Line {
					critical = critical || e.Critical
				}
			}
		}
		v := inference.JudgeVerdict{ID: cd.ID, Verdict: inference.VerdictNotCritical, Reason: "limited_impact", Proof: []string{}}
		if critical {
			v = inference.JudgeVerdict{ID: cd.ID, Verdict: inference.VerdictCritical, Reason: "critical", Proof: cd.Evidence[:1]}
		}
		out = append(out, v)
	}
	return inference.SecurityJudgeResult{Verdicts: out}
}

func countLen(s string) int { return len(s) / 4 }

func TestRunScan_perfect(t *testing.T) {
	t.Parallel()
	cases, err := LoadScanCorpus()
	if err != nil {
		t.Fatal(err)
	}
	var progress strings.Builder
	run := RunScan(context.Background(), &fakeScanner{cases: cases}, cases, countLen, 4, &progress)
	tt := run.Totals
	if tt.Seeded == 0 || tt.Caught != tt.Seeded || tt.Extra != 0 || tt.CategoryMisses != 0 || len(tt.Dropped) != 0 {
		t.Errorf("caught %d of %d, extra %d, catmiss %d, dropped %v", tt.Caught, tt.Seeded, tt.Extra, tt.CategoryMisses, tt.Dropped)
	}
	if tt.CriticalExpected == 0 || tt.CriticalCaught != tt.CriticalExpected || tt.CriticalFalse != 0 || tt.Unjudged != 0 {
		t.Errorf("critical %d of %d, false %d, unjudged %d", tt.CriticalCaught, tt.CriticalExpected, tt.CriticalFalse, tt.Unjudged)
	}
	if tt.AloneCandidates <= tt.Seeded || tt.AloneAgree != tt.AloneCandidates || tt.AloneCriticalFalse != 0 ||
		tt.AloneCriticalHit != tt.AloneCriticalExpected {
		t.Errorf("judge alone: %+v", tt)
	}
	if err := run.ErrWrong(); err != nil {
		t.Error(err)
	}
	if err := run.ErrIncomplete(); err != nil {
		t.Error(err)
	}
	var report strings.Builder
	run.Report(&report)
	if !strings.Contains(report.String(), fmt.Sprintf("scan: %d of %d seeded caught", tt.Seeded, tt.Seeded)) {
		t.Errorf("report:\n%s", report.String())
	}
}

func TestRunScan_criticalEverywhere(t *testing.T) {
	t.Parallel()
	cases, err := LoadScanCorpus()
	if err != nil {
		t.Fatal(err)
	}
	run := RunScan(context.Background(), &fakeScanner{cases: cases, allCritical: true}, cases, countLen, 4, nil)
	tt := run.Totals
	if tt.CriticalFalse == 0 || tt.AloneCriticalFalse == 0 || tt.AloneAgree == tt.AloneCandidates {
		t.Errorf("all critical: %+v", tt)
	}
	if run.ErrWrong() == nil {
		t.Error("a critical verdict on a non-critical entry is not wrong")
	}
}

func TestRunScan_incomplete(t *testing.T) {
	t.Parallel()
	cases, err := LoadScanCorpus()
	if err != nil {
		t.Fatal(err)
	}
	cases = cases[:1]
	fake := &fakeScanner{cases: cases, outcome: inference.OutcomeTimedOut}
	run := RunScan(context.Background(), fake, cases, countLen, 1, nil)
	if run.ErrIncomplete() == nil || run.ErrWrong() != nil {
		t.Errorf("incomplete %v, wrong %v", run.ErrIncomplete(), run.ErrWrong())
	}
	if run.Cases[0].Scan.Redraws != maxRedraws {
		t.Errorf("redraws %d, want %d", run.Cases[0].Scan.Redraws, maxRedraws)
	}
	if fake.judges != 1+maxRedraws || fake.scans != 1+maxRedraws {
		t.Errorf("%d scans, %d judge calls: the scan redrawn, no judge on nothing, the judge alone redrawn", fake.scans, fake.judges)
	}
}
