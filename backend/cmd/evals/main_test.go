package main

import (
	"context"
	"encoding/json"
	"flag"
	"fmt"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"testing"
	"time"

	"github.com/trick77/noergler/internal/diff"
	"github.com/trick77/noergler/internal/evals"
	"github.com/trick77/noergler/internal/inference"
)

// The orchestration is worth testing on its own terms: the exit code CI reads
// is decided here, and a run that could not happen must not read as a prompt
// regression.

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
	cases, err := evals.LoadCorpus()
	if err != nil {
		t.Fatal(err)
	}
	var s stubClient
	seeded := 0
	for _, c := range cases {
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

func env(extra map[string]string) func(string) string {
	base := map[string]string{
		"EVAL_BASE_URL": "https://example/v1",
		"EVAL_API_KEY":  "k",
		"EVAL_MODEL":    "some-model",
	}
	for k, v := range extra {
		base[k] = v
	}
	return func(k string) string { return base[k] }
}

// smallCorpus is a plain seeded bug, a blocking one, a fix of an earlier
// finding and a clean control: every kind of expectation the orchestration
// counts, scores or consolidates. The whole corpus costs a
// prompt assembly (token counting) per case per run, ~2 min under -race.
// TestRun_WritesTheJSONReport keeps it, so the stub stays a clean sweep over
// every case; so does the -mix test, which always scores all of it.
const smallCorpus = "nil-deref,blocking-pii-log,incremental-fixed,clean-refactor"

// smallCases is the corpus cut to smallCorpus, as run selects it.
func smallCases(t *testing.T) []evals.Case {
	t.Helper()
	cases, err := evals.LoadCorpus()
	if err != nil {
		t.Fatal(err)
	}
	if cases, err = selectCases(cases, smallCorpus); err != nil {
		t.Fatal(err)
	}
	return cases
}

// smallSeeded counts what perfectFindings counts, on smallCorpus only.
func smallSeeded(t *testing.T) int {
	t.Helper()
	seeded := 0
	for _, c := range smallCases(t) {
		seeded += len(c.Expected) + len(c.ExpectedVisual) + len(c.ExpectedFixed)
	}
	return seeded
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
		getenv:     env(nil),
		stdout:     &strings.Builder{},
		newClient: func(evals.Settings, string) (evals.Reviewer, error) {
			return client, nil
		},
	}
}

// An explicit empty -effort is set; an absent one is not. That difference is
// the balanced level against the series level.
func TestWasSet(t *testing.T) {
	t.Parallel()
	for _, tc := range []struct {
		args []string
		want bool
	}{
		{nil, false},
		{[]string{"-json", "x"}, false},
		{[]string{"-effort", ""}, true},
		{[]string{"-effort=high"}, true},
	} {
		fs := flag.NewFlagSet("evals", flag.ContinueOnError)
		fs.String("effort", "", "")
		fs.String("json", "", "")
		if err := fs.Parse(tc.args); err != nil {
			t.Fatal(err)
		}
		if got := wasSet(fs, "effort"); got != tc.want {
			t.Errorf("wasSet(%q) = %v, want %v", tc.args, got, tc.want)
		}
	}
}

// Every seeded bug caught: exit 0, no error, and missed must be false or a
// green run would be reported as a regression.
func TestRun_CleanSweepIsNotAMiss(t *testing.T) {
	t.Parallel()
	// The corpus' own seeded bugs, answered exactly.
	client, _ := perfectFindings(t)
	missed, err := run(context.Background(), smallOptions(t, client))
	if err != nil || missed {
		t.Fatalf("run = (%v, %v), want (false, nil) on a clean sweep", missed, err)
	}
}

// A miss is exit 1: the one signal CI gates on.
func TestRun_MissedBugReportsMissed(t *testing.T) {
	t.Parallel()
	missed, err := run(context.Background(), smallOptions(t, stubClient{}))
	if err == nil {
		t.Fatal("want an error when every seeded bug is missed")
	}
	if !missed {
		t.Error("missed = false on a missed bug; CI would read a regression as exit 2")
	}
	if !strings.Contains(err.Error(), "missed") {
		t.Errorf("error = %q, want it to say what was missed", err)
	}
}

// A case that never completed is exit 2, not 1: it is not a prompt result.
func TestRun_IncompleteRunIsNotAPromptRegression(t *testing.T) {
	t.Parallel()
	client := stubClient{outcome: inference.OutcomeTimedOut}
	missed, err := run(context.Background(), smallOptions(t, client))
	if err == nil {
		t.Fatal("want an error when a case did not complete")
	}
	if missed {
		t.Error("missed = true on a timed-out run; that is exit 2, not a regression")
	}
	if !strings.Contains(err.Error(), "did not complete") {
		t.Errorf("error = %q, want it to name the incomplete run", err)
	}
}

func TestRun_MissingCredentialsNamesThem(t *testing.T) {
	t.Parallel()
	opt := baseOptions(t, stubClient{})
	opt.getenv = func(string) string { return "" }
	missed, err := run(context.Background(), opt)
	if err == nil || missed {
		t.Fatalf("run = (%v, %v), want a plain error naming the variables", missed, err)
	}
	for _, want := range []string{"EVAL_BASE_URL", "EVAL_API_KEY"} {
		if !strings.Contains(err.Error(), want) {
			t.Errorf("error %q does not name %s", err, want)
		}
	}
}

func TestRun_UnreadablePromptIsNotAMiss(t *testing.T) {
	t.Parallel()
	opt := baseOptions(t, stubClient{})
	opt.promptPath = filepath.Join(t.TempDir(), "absent.txt")
	missed, err := run(context.Background(), opt)
	if err == nil || missed {
		t.Fatalf("run = (%v, %v), want a plain error", missed, err)
	}
	if !strings.Contains(err.Error(), "read prompt") {
		t.Errorf("error = %q, want it to name the prompt", err)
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
	if err == nil || missed {
		t.Fatalf("run = (%v, %v), want the builder's error", missed, err)
	}
	if !strings.Contains(err.Error(), "not listed by the gateway") {
		t.Errorf("error = %q, want the builder's message kept", err)
	}
}

// The -json report is the committed artifact, so it has to be written and
// to carry the score.
func TestRun_WritesTheJSONReport(t *testing.T) {
	t.Parallel()
	client, seeded := perfectFindings(t)
	opt := baseOptions(t, client)
	opt.jsonOut = filepath.Join(t.TempDir(), "run.json")
	if _, err := run(context.Background(), opt); err != nil {
		t.Fatal(err)
	}
	blob, err := os.ReadFile(opt.jsonOut)
	if err != nil {
		t.Fatal(err)
	}
	var score evals.Score
	if err := json.Unmarshal(blob, &score); err != nil {
		t.Fatal(err)
	}
	if score.Seeded != seeded || score.Caught != seeded {
		t.Errorf("report says caught %d of %d, want %d of %d",
			score.Caught, score.Seeded, seeded, seeded)
	}
	// A perfect review invents nothing. This also pins the stub: keyed on
	// the path instead of the case, the two claims.go cases would each
	// receive the other's finding and this would read 2.
	if score.Extra != 0 {
		t.Errorf("extra = %d, want 0 on a perfect review", score.Extra)
	}
	// The stdout total too, on the corpus that has visual expectations.
	if out := opt.stdout.(*strings.Builder).String(); !strings.Contains(out, "wrote ") ||
		!strings.Contains(out, fmt.Sprintf("seeded %d", seeded)) {
		t.Errorf("stdout does not mention the report and seeded %d:\n%s", seeded, out)
	}
}

// An invented finding on a clean control is exit 1, the same code a miss
// gets: both mean the prompt got worse. Covers the errors.Join wiring, which
// TestRun_MissedBugReportsMissed only reaches through ErrMissed.
func TestRun_InventedFindingOnACleanControlIsExitOne(t *testing.T) {
	t.Parallel()
	client, _ := perfectFindings(t)
	// One well-formed finding on a clean control: a real file and a line its
	// diff shows, quoted. A stray finding on a file the case never showed
	// would not do: ValidateFindings drops it before scoring, as production
	// drops it before posting.
	cases, err := evals.LoadCorpus()
	if err != nil {
		t.Fatal(err)
	}
	for _, c := range cases {
		if c.Name != "clean-refactor" {
			continue
		}
		f := c.Files[0]
		line, text := firstShownLine(t, c, evals.Expected{File: f.Path, Lines: [2]int{1, 1 << 20}})
		client.findings = append(client.findings, inference.ReviewFinding{
			File: f.Path, Line: line, Severity: "suggestion",
			Comment: "invented", Evidence: []string{text},
		})
		client.owner = append(client.owner, diff.NumberDiff(f.Diff))
	}
	missed, err := run(context.Background(), smallOptions(t, client))
	if err == nil {
		t.Fatal("want an error when a clean control gets a finding")
	}
	if !missed {
		t.Error("missed = false, want true: invention shares exit 1 with a miss")
	}
	if !strings.Contains(err.Error(), "invented finding(s)") {
		t.Errorf("error does not name the invention: %v", err)
	}
}

func TestRun_ReportsEveryCaseOnStdout(t *testing.T) {
	t.Parallel()
	opt := smallOptions(t, stubClient{})
	if _, err := run(context.Background(), opt); err == nil {
		t.Fatal("want the missed-bug error")
	}
	out := opt.stdout.(*strings.Builder).String()
	for _, want := range []string{"some-model", "effort some-level", "MISS",
		fmt.Sprintf("seeded %d", smallSeeded(t))} {
		if !strings.Contains(out, want) {
			t.Errorf("stdout does not mention %q:\n%s", want, out)
		}
	}
}

var errNotServed = errorString("gateway unreachable or profile not served: " +
	"model is not listed by the gateway for this key")

type errorString string

func (e errorString) Error() string { return string(e) }

// labelledClient is a reviewer that reports the label a started client has:
// the model plus the level llmwire actually sent.
type labelledClient struct {
	stubClient
	label string
}

func (c labelledClient) Label() string { return c.label }

// The header names the level that was sent, so two runs on one model at
// different resolved levels can be told apart.
func TestRun_HeaderNamesTheLevelSent(t *testing.T) {
	t.Parallel()
	opt := smallOptions(t, labelledClient{label: "some-model-resolved"})
	opt.effort = ""
	_, _ = run(context.Background(), opt)
	out := opt.stdout.(*strings.Builder).String()
	if !strings.Contains(out, "model some-model-resolved via") {
		t.Errorf("stdout does not name the resolved label:\n%s", out)
	}
}

// -questions with a mode that would drop or misapply the brief is refused.
func TestRun_QuestionsOnlyWithAPlainOrSampledRun(t *testing.T) {
	t.Parallel()
	opt := baseOptions(t, stubClient{})
	opt.questionsPath, opt.confirm = "../../internal/evals/briefs/questions.txt", "run.json"
	if _, err := run(context.Background(), opt); err == nil || !strings.Contains(err.Error(), "-questions") {
		t.Errorf("err = %v, want -questions refused beside -confirm", err)
	}
}
