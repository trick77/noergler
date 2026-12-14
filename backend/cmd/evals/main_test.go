package main

import (
	"context"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/trick77/noergler/internal/diff"
	"github.com/trick77/noergler/internal/evals"
	"github.com/trick77/noergler/internal/inference"
)

// The orchestration is worth testing on its own terms: the exit code CI reads
// is decided here, and a run that could not happen must not read as a prompt
// regression.
//
// Every run() past its flag checks loads the corpus, which decodes and
// compares every screenshot: about a second under -race. Keep run() calls
// few; helpers read the corpus once through testCorpus.

var loadedCorpus = sync.OnceValues(evals.LoadCorpus)

func testCorpus(t *testing.T) []evals.Case {
	t.Helper()
	cases, err := loadedCorpus()
	if err != nil {
		t.Fatal(err)
	}
	return cases
}

type stubClient struct {
	findings []inference.ReviewFinding
	// owner[i] is a snippet unique to the case findings[i] belongs to. Empty
	// means "answer on every case", which is what the hand-built stubs want.
	owner   []string
	outcome inference.Outcome
	// visual is the line answered for each screenshot path the call sends;
	// hidden the paths answered as not visible.
	visual map[string]string
	hidden map[string]bool
	// fixed[i] is answered on the case fixedOwner[i] marks, like owner.
	fixed      []inference.FixedClaim
	fixedOwner []string
}

// Review answers only the findings belonging to the case being reviewed.
// A stub that returned every finding for every case would report eight
// findings on each clean control, which is the invention ErrInvented exists
// to fail - and it would fail on the stub's own sloppiness rather than on
// anything the orchestration did.
//
// Keyed on the case's own diff, not on the file path: unchecked-error and
// wrong-error-wrapped are both on internal/store/claims.go, so a path match
// hands each of them the other's finding as Extra.
func (s stubClient) Review(_ context.Context, req inference.ReviewRequest) inference.ReviewResult {
	var out []inference.ReviewFinding
	for i, f := range s.findings {
		mark := ""
		if i < len(s.owner) {
			mark = s.owner[i]
		}
		if mark == "" || strings.Contains(req.Prompt, mark) {
			out = append(out, f)
		}
	}
	var visual []inference.VisualChange
	for _, img := range req.Images {
		if line, ok := s.visual[img.Path]; ok {
			visual = append(visual, inference.VisualChange{ID: img.ID, Change: line, Invisible: s.hidden[img.Path]})
		}
	}
	var fixed []inference.FixedClaim
	for i, c := range s.fixed {
		if strings.Contains(req.Prompt, s.fixedOwner[i]) {
			fixed = append(fixed, c)
		}
	}
	return inference.ReviewResult{
		Outcome: s.outcome,
		Review:  inference.ParsedReview{Findings: out, Visual: visual, Fixed: fixed, Summary: inference.NewReviewSummary()},
	}
}

// perfectFindings answers every seeded bug in the corpus exactly: the first
// line of each expected window, with the expectation's first keyword as the
// comment. Derived from the corpus rather than written out, because a
// hardcoded list silently stops being a clean sweep the moment a case is
// added, and the failure reads as a broken orchestration instead of a stale
// fixture.
func perfectFindings(t *testing.T) (stubClient, int) {
	t.Helper()
	var s stubClient
	seeded := 0
	for _, c := range testCorpus(t) {
		// The case's own diff as the prompt renders it, which is unique per
		// case. A path would not be: two cases share claims.go.
		mark := ""
		if len(c.Files) > 0 {
			mark = diff.NumberDiff(c.Files[0].Diff)
		}
		// Two cases may share a diff and differ in the unchanged caller
		// alone: that line, as the prompt shows it, tells them apart.
		if len(c.References) > 0 {
			mark = c.References[0].Text
		}
		for _, e := range c.Expected {
			seeded++
			line, text := firstShownLine(t, c, e)
			f := inference.ReviewFinding{
				File: e.File, Line: line, Severity: "issue",
				Comment: e.Keywords[0], Evidence: []string{text},
			}
			// A blocking expectation is caught only by a task for its rule.
			if e.Blocking != "" {
				rule, conf := e.Blocking, inference.BlockingMinConfidence
				f.BlockingRule, f.Confidence = &rule, &conf
			}
			s.findings = append(s.findings, f)
			s.owner = append(s.owner, mark)
		}
		// One line per path, carrying every case's first keyword for it:
		// cases share a baseline path, and a perfect line satisfies each.
		for _, e := range c.ExpectedVisual {
			seeded++
			if s.visual == nil {
				s.visual, s.hidden = map[string]string{}, map[string]bool{}
			}
			if e.Hidden {
				s.visual[e.Path] += "no visible difference; "
				s.hidden[e.Path] = true
				continue
			}
			s.visual[e.Path] += e.Keywords[0] + "; "
		}
		// A fix claimed by the first line the push adds: a changed line of
		// the file, which is what production's ValidateFixed asks for.
		for _, e := range c.ExpectedFixed {
			seeded++
			s.fixed = append(s.fixed, inference.FixedClaim{ID: e.ID, Evidence: []string{firstAddedLine(t, c, fixedFile(t, c, e.ID))}})
			s.fixedOwner = append(s.fixedOwner, mark)
		}
	}
	return s, seeded
}

// fixedFile is the file of the earlier finding an expected fix names: a
// claim must quote a changed line of that file, not of any.
func fixedFile(t *testing.T, c evals.Case, id string) string {
	t.Helper()
	for _, p := range c.PreviouslyPosted {
		if inference.FixedIDPrefix+strconv.FormatInt(p.ID, 10) == id {
			return p.FilePath
		}
	}
	t.Fatalf("%s: expected fix %s names no earlier finding", c.Name, id)
	return ""
}

// firstAddedLine is the first non-blank line the case adds to path.
func firstAddedLine(t *testing.T, c evals.Case, path string) string {
	t.Helper()
	for _, f := range c.Files {
		if f.Path != path {
			continue
		}
		_, hunks := diff.ParseHunks(f.Diff)
		for _, h := range hunks {
			for _, l := range h.BodyLines {
				if strings.HasPrefix(l, "+") && strings.TrimSpace(l[1:]) != "" {
					return l[1:]
				}
			}
		}
	}
	t.Fatalf("%s: the push adds no line to %s", c.Name, path)
	return ""
}

// firstShownLine is the first non-blank new-side line of the expected window
// the case's diff shows, with its text: the anchor and evidence a correct
// finding carries, so it survives inference.ValidateFindings.
func firstShownLine(t *testing.T, c evals.Case, e evals.Expected) (int, string) {
	t.Helper()
	for _, f := range c.Files {
		if f.Path != e.File {
			continue
		}
		_, hunks := diff.ParseHunks(f.Diff)
		for _, h := range hunks {
			n := h.NewStart
			for _, l := range h.BodyLines {
				if l != "" && l[0] != '+' && l[0] != ' ' {
					continue // removed line or `\ No newline`: not in the new file
				}
				text := strings.TrimPrefix(strings.TrimPrefix(l, "+"), " ")
				if n >= e.Lines[0] && n <= e.Lines[1] && strings.TrimSpace(text) != "" {
					return n, text
				}
				n++
			}
		}
	}
	t.Fatalf("%s: no shown line in %s:%d-%d", c.Name, e.File, e.Lines[0], e.Lines[1])
	return 0, ""
}

// smallCorpus is a plain seeded bug, a blocking one, a fix of an earlier
// finding and a clean control: every kind of expectation the orchestration
// counts, scores or consolidates. The whole corpus costs a prompt assembly
// (token counting) per case per run; one test runs all of it, so the stub
// stays a clean sweep over every case.
const smallCorpus = "nil-deref,blocking-pii-log,incremental-fixed,clean-refactor"

// smallCases is the corpus cut to smallCorpus, as run selects it.
func smallCases(t *testing.T) []evals.Case {
	t.Helper()
	cases, err := selectCases(testCorpus(t), smallCorpus)
	if err != nil {
		t.Fatal(err)
	}
	return cases
}

// smallOptions is baseOptions cut to smallCorpus.
func smallOptions(t *testing.T, client evals.Reviewer) options {
	t.Helper()
	opt := baseOptions(t, client)
	opt.only = smallCorpus
	return opt
}

func baseOptions(t *testing.T, client evals.Reviewer) options {
	t.Helper()
	return options{
		// Empty = the compiled-in template: an eval that scores a toy prompt
		// says nothing about the one that ships.
		promptPath: "",
		effort:     "some-level",
		timeout:    time.Minute,
		getenv: func(k string) string {
			return map[string]string{"EVAL_BASE_URL": "https://example/v1", "EVAL_API_KEY": "k", "EVAL_MODEL": "some-model"}[k]
		},
		stdout: &strings.Builder{},
		newClient: func(evals.Settings, string) (evals.Reviewer, error) {
			return client, nil
		},
	}
}

// The -json report is the committed artifact, so it has to be written and
// to carry the score. Over the whole corpus: every case must be winnable,
// and a clean sweep is exit 0, not a miss.
func TestRun_WritesTheJSONReport(t *testing.T) {
	t.Parallel()
	client, seeded := perfectFindings(t)
	opt := baseOptions(t, client)
	opt.jsonOut = filepath.Join(t.TempDir(), "run.json")
	if missed, err := run(context.Background(), opt); err != nil || missed {
		t.Fatalf("run = (%v, %v), want (false, nil) on a clean sweep", missed, err)
	}
	blob, err := os.ReadFile(opt.jsonOut)
	if err != nil {
		t.Fatal(err)
	}
	var score evals.Score
	if err := json.Unmarshal(blob, &score); err != nil {
		t.Fatal(err)
	}
	// A perfect review invents nothing. This also pins the stub: keyed on
	// the path instead of the case, the two claims.go cases would each
	// receive the other's finding and Extra would read 2.
	if score.Seeded != seeded || score.Caught != seeded || score.Extra != 0 {
		t.Errorf("report says caught %d of %d, extra %d; want %d of %d, 0",
			score.Caught, score.Seeded, score.Extra, seeded, seeded)
	}
}

// labelledClient is a reviewer that reports the label a started client has:
// the model plus the level llmwire actually sent.
type labelledClient struct {
	stubClient
	label string
}

func (c labelledClient) Label() string { return c.label }

// A miss is exit 1: the one signal CI gates on. The header names the level
// that was sent, so two runs on one model at different resolved levels can
// be told apart.
func TestRun_MissedBugReportsMissed(t *testing.T) {
	t.Parallel()
	opt := smallOptions(t, labelledClient{label: "some-model-resolved"})
	missed, err := run(context.Background(), opt)
	if err == nil || !missed || !strings.Contains(err.Error(), "missed") {
		t.Fatalf("run = (%v, %v), want exit 1 naming the miss", missed, err)
	}
	seeded := 0
	for _, c := range smallCases(t) {
		seeded += len(c.Expected) + len(c.ExpectedVisual) + len(c.ExpectedFixed)
	}
	out := opt.stdout.(*strings.Builder).String()
	for _, want := range []string{"model some-model-resolved via", "MISS", fmt.Sprintf("seeded %d", seeded)} {
		if !strings.Contains(out, want) {
			t.Errorf("stdout does not mention %q:\n%s", want, out)
		}
	}
}

// A case that never completed is exit 2, not 1: it is not a prompt result.
func TestRun_IncompleteRunIsNotAPromptRegression(t *testing.T) {
	t.Parallel()
	opt := baseOptions(t, stubClient{outcome: inference.OutcomeTimedOut})
	opt.only = "nil-deref"
	missed, err := run(context.Background(), opt)
	if err == nil || missed || !strings.Contains(err.Error(), "did not complete") {
		t.Fatalf("run = (%v, %v), want exit 2 naming the incomplete run", missed, err)
	}
}

// A gateway that cannot be reached is exit 2, and the builder's error must
// survive: "not listed by the gateway for this key" is what told us the
// alias was wrong.
func TestRun_ClientBuilderErrorSurvives(t *testing.T) {
	t.Parallel()
	opt := baseOptions(t, stubClient{})
	opt.newClient = func(evals.Settings, string) (evals.Reviewer, error) {
		return nil, errNotServed
	}
	missed, err := run(context.Background(), opt)
	if err == nil || missed || !strings.Contains(err.Error(), "not listed by the gateway") {
		t.Fatalf("run = (%v, %v), want the builder's message kept", missed, err)
	}
}

var errNotServed = errorString("gateway unreachable or profile not served: " +
	"model is not listed by the gateway for this key")

type errorString string

func (e errorString) Error() string { return string(e) }

// An invented finding on a clean control is exit 1, the same code a miss
// gets: both mean the prompt got worse. Covers the errors.Join wiring, which
// TestRun_MissedBugReportsMissed only reaches through ErrMissed.
func TestRun_InventedFindingOnACleanControlIsExitOne(t *testing.T) {
	t.Parallel()
	// One well-formed finding: a real file and a line its diff shows,
	// quoted. A stray finding on a file the case never showed would not do:
	// ValidateFindings drops it before scoring, as production drops it
	// before posting.
	cases, err := selectCases(testCorpus(t), "clean-refactor")
	if err != nil {
		t.Fatal(err)
	}
	f := cases[0].Files[0]
	line, text := firstShownLine(t, cases[0], evals.Expected{File: f.Path, Lines: [2]int{1, 1 << 20}})
	opt := baseOptions(t, stubClient{findings: []inference.ReviewFinding{{
		File: f.Path, Line: line, Severity: "suggestion", Comment: "invented", Evidence: []string{text},
	}}})
	opt.only = "clean-refactor"
	missed, err := run(context.Background(), opt)
	if err == nil || !missed || !strings.Contains(err.Error(), "invented finding(s)") {
		t.Fatalf("run = (%v, %v), want exit 1 naming the invention", missed, err)
	}
}

// -conflicts, -compliance and -scan each have their own corpus and scorer:
// two at once is refused before any client is built.
func TestRun_ModesAreExclusive(t *testing.T) {
	t.Parallel()
	for _, set := range []func(*options){
		func(o *options) { o.conflicts, o.compliance = true, true },
		func(o *options) { o.conflicts, o.scan = true, true },
		func(o *options) { o.compliance, o.scan = true, true },
	} {
		opt := baseOptions(t, stubClient{})
		opt.newClient = func(evals.Settings, string) (evals.Reviewer, error) {
			t.Error("client built for a refused run")
			return nil, errNotServed
		}
		set(&opt)
		if missed, err := run(context.Background(), opt); missed || err == nil || !strings.Contains(err.Error(), "separate runs") {
			t.Errorf("run = (%v, %v), want the modes refused", missed, err)
		}
	}
}

// scanStub answers the scan with findings (none by default) and rates
// nothing critical.
type scanStub struct {
	stubClient
	findings []inference.ScanFinding
}

func (s scanStub) SecurityScan(context.Context, inference.SecurityScanRequest) inference.SecurityScanResult {
	return inference.SecurityScanResult{Findings: s.findings}
}

func (s scanStub) SecurityJudge(context.Context, inference.SecurityJudgeRequest) inference.SecurityJudgeResult {
	return inference.SecurityJudgeResult{Verdicts: []inference.JudgeVerdict{}}
}

func TestRunScan(t *testing.T) {
	t.Parallel()
	opt := baseOptions(t, scanStub{})
	opt.scan, opt.only = true, "control-clean-go,control-java-parameterised"
	opt.jsonOut = filepath.Join(t.TempDir(), "scan.json")
	if missed, err := run(context.Background(), opt); missed || err != nil {
		t.Fatalf("clean controls: missed %v, err %v", missed, err)
	}
	out := opt.stdout.(*strings.Builder).String()
	if !strings.Contains(out, "2 scan case(s)") || !strings.Contains(out, "judge alone:") || !strings.Contains(out, "wrote "+opt.jsonOut) {
		t.Errorf("report:\n%s", out)
	}
	var report evals.ScanRun
	blob, err := os.ReadFile(opt.jsonOut)
	if err != nil {
		t.Fatal(err)
	}
	if err := json.Unmarshal(blob, &report); err != nil || len(report.Cases) != 2 || report.Model != "some-model" {
		t.Errorf("json: %v, %+v", err, report)
	}

	// Nothing found where a vulnerability is seeded: exit 1.
	opt = baseOptions(t, scanStub{})
	opt.scan, opt.only = true, "go-search-sqli"
	if missed, err := run(context.Background(), opt); !missed || err == nil || !strings.Contains(err.Error(), "missed") {
		t.Errorf("a miss: missed %v, err %v", missed, err)
	}

	// A client without the scan calls, and flags -scan does not take.
	opt = baseOptions(t, stubClient{})
	opt.scan = true
	if _, err := run(context.Background(), opt); err == nil || !strings.Contains(err.Error(), "security scan") {
		t.Errorf("no scan calls: err %v", err)
	}
	for _, set := range []func(*options){
		func(o *options) { o.promptPath = "draft.txt" },
		func(o *options) { o.samples = 3 },
		func(o *options) { o.mix = "a.json,b.json" },
	} {
		opt = baseOptions(t, scanStub{})
		opt.scan = true
		set(&opt)
		if missed, err := run(context.Background(), opt); missed || err == nil {
			t.Errorf("refused flag: missed %v, err %v", missed, err)
		}
	}
}

// -cases with a name the corpus does not have is an error: a typo must not
// quietly run a smaller corpus and report its score as the answer.
func TestSelectCases_UnknownNameIsAnError(t *testing.T) {
	t.Parallel()
	if _, err := selectCases(testCorpus(t), "nil-deref,no-such-case"); err == nil || !strings.Contains(err.Error(), "no-such-case") {
		t.Errorf("err = %v, want the unknown case named", err)
	}
}
