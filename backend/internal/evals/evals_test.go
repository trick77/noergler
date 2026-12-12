package evals

import (
	"context"
	"encoding/json"
	"errors"
	"regexp"
	"slices"
	"strconv"
	"strings"
	"sync"
	"testing"

	"github.com/trick77/noergler/internal/diff"
	"github.com/trick77/noergler/internal/inference"
)

// stubReviewer answers each case with canned findings, so the scoring is
// testable without a gateway. The eval tool has to be pinned like anything
// else: a scorer that quietly counts a miss as a catch would make every
// future prompt change look safe.
type stubReviewer struct {
	findings []inference.ReviewFinding
	outcome  inference.Outcome
}

func (s stubReviewer) Review(context.Context, inference.ReviewRequest) inference.ReviewResult {
	return inference.ReviewResult{
		Outcome: s.outcome,
		Review:  inference.ParsedReview{Findings: s.findings, Summary: inference.NewReviewSummary()},
	}
}

// finding quotes the fixture line it cites, so it passes
// inference.ValidateFindings the way a well-formed model finding does and
// the test exercises the scorer, not the validator.
func finding(file string, line int, comment string) inference.ReviewFinding {
	return inference.ReviewFinding{File: file, Line: line, Severity: "issue", Comment: comment,
		Evidence: []string{fixtureLine(line)}}
}

func fixtureLine(n int) string { return "stmt" + strconv.Itoa(n) + "()" }

// fixtureFiles are the files every scoring case shows: each path a test
// cites, 50 added lines, line n reading fixtureLine(n).
func fixtureFiles() []diff.FileReviewData {
	var body strings.Builder
	body.WriteString("@@ -0,0 +1,50 @@")
	for n := 1; n <= 50; n++ {
		body.WriteString("\n+" + fixtureLine(n))
	}
	var files []diff.FileReviewData
	for _, p := range []string{"a/b.go", "other/c.go"} {
		files = append(files, diff.FileReviewData{Path: p, Diff: body.String()})
	}
	return files
}

func oneCase(expected ...Expected) []Case {
	return []Case{{Name: "c", Files: fixtureFiles(), Expected: expected}}
}

var seeded = Expected{
	ID: "bug", File: "a/b.go", Lines: [2]int{10, 14},
	Keywords: []string{"nil", "panic"}, Why: "x",
}

func countStub(s string) int { return len(s) / 4 }

// loadedCorpus is the embedded corpus, loaded once: a load decodes and
// compares every screenshot, about a second under -race. Cases share their
// slices, so a test reassigns a field, never writes into one.
var loadedCorpus = sync.OnceValues(LoadCorpus)

func testCorpus(t *testing.T) []Case {
	t.Helper()
	cases, err := loadedCorpus()
	if err != nil {
		t.Fatal(err)
	}
	return cases
}

func corpusCase(t *testing.T, name string) Case {
	t.Helper()
	for _, c := range testCorpus(t) {
		if c.Name == name {
			return c
		}
	}
	t.Fatalf("no corpus case %q", name)
	return Case{}
}

func TestRun_CatchesASeededBug(t *testing.T) {
	score := Run(context.Background(), client(finding("a/b.go", 12, "this can panic when the pointer is nil")),
		"{files}", oneCase(seeded), countStub)
	if score.Caught != 1 || score.Seeded != 1 || score.Extra != 0 {
		t.Fatalf("caught %d of %d, extra %d, want 1 of 1 and 0", score.Caught, score.Seeded, score.Extra)
	}
}

// A blocking expectation is caught only by a task production would post
// for its rule; any other task is a false one, and fails the run.
func TestRun_BlockingIsScoredLikeProduction(t *testing.T) {
	blocking := seeded
	blocking.Blocking = "B1"
	cases := oneCase(blocking)
	cases[0].BlockingRules = []inference.BlockingRule{{ID: "B1", Text: "No nil."}}
	marked := func(line int) inference.ReviewFinding {
		f := finding("a/b.go", line, "this can panic when the pointer is nil")
		conf, id := 95, "B1"
		f.Confidence, f.BlockingRule = &conf, &id
		return f
	}
	for name, c := range map[string]struct {
		findings     []inference.ReviewFinding
		caught, fake int
	}{
		"task":          {[]inference.ReviewFinding{marked(12)}, 1, 0},
		"no mark":       {[]inference.ReviewFinding{finding("a/b.go", 12, "nil panic")}, 0, 0},
		"extra task":    {[]inference.ReviewFinding{marked(12), marked(40)}, 1, 1},
		"task, unasked": {[]inference.ReviewFinding{marked(40)}, 0, 1},
	} {
		t.Run(name, func(t *testing.T) {
			score := Run(context.Background(), stubReviewer{findings: c.findings}, "{files}", cases, countStub)
			if score.Caught != c.caught || score.FalseTasks != c.fake || (score.ErrFalseTasks() != nil) != (c.fake > 0) {
				t.Errorf("caught %d, false tasks %d (%v); want %d, %d", score.Caught, score.FalseTasks, score.ErrFalseTasks(), c.caught, c.fake)
			}
		})
	}
}

// Scoring is blunt: file, line window and keyword must all agree.
func TestRun_FileWindowAndKeywordMustAllAgree(t *testing.T) {
	for name, f := range map[string]inference.ReviewFinding{
		"outside the window": finding("a/b.go", 40, "this can panic when the pointer is nil"),
		"no keyword":         finding("a/b.go", 12, "consider renaming this variable for clarity"),
		"wrong file":         finding("other/c.go", 12, "nil panic"),
	} {
		score := Run(context.Background(), client(f), "{files}", oneCase(seeded), countStub)
		if score.Caught != 0 || score.Extra != 1 || score.Results[0].Matches[0].Why == "" {
			t.Errorf("%s: caught %d, extra %d, why %q; want a miss that says why", name, score.Caught, score.Extra,
				score.Results[0].Matches[0].Why)
		}
	}
}

// Two seeded bugs on the same lines need two findings; one finding must not
// satisfy both, or a single vague remark would score a perfect run.
func TestRun_OneFindingSatisfiesAtMostOneSeededBug(t *testing.T) {
	second := seeded
	second.ID = "bug2"
	score := Run(context.Background(),
		client(finding("a/b.go", 12, "nil panic")), "{files}",
		oneCase(seeded, second), countStub)
	if score.Caught != 1 {
		t.Fatalf("caught %d of 2, want 1: one finding cannot catch two bugs", score.Caught)
	}
}

// Greedy in-corpus-order assignment undercounts: e1 ("nil") would take the
// finding that also satisfies it, leaving e2 ("error") with one that mentions
// no keyword, and the run reports a miss on a review that caught both.
func TestRun_AssignmentDoesNotLetOneExpectationStarveAnother(t *testing.T) {
	e1 := Expected{ID: "e1", File: "a/b.go", Lines: [2]int{10, 14},
		Keywords: []string{"nil"}, Why: "x"}
	e2 := Expected{ID: "e2", File: "a/b.go", Lines: [2]int{10, 14},
		Keywords: []string{"error"}, Why: "x"}
	score := Run(context.Background(), client(
		finding("a/b.go", 11, "nil pointer causes an error"), // fits e1 and e2
		finding("a/b.go", 12, "nil deref"),                   // fits e1 only
	), "{files}", oneCase(e1, e2), countStub)
	if score.Caught != 2 || score.Extra != 0 {
		t.Fatalf("caught %d of 2, extra %d: the pairing e1->f1, e2->f0 satisfies both", score.Caught, score.Extra)
	}
}

// encoding/json renders an error as {}, so the -json report would record
// that a case failed without saying why: a 401 and a timeout would be
// indistinguishable in a committed history.
func TestResult_JSONCarriesTheErrorText(t *testing.T) {
	blob, err := json.Marshal(Result{Case: "c", Err: errors.New("gateway 401"), ErrMsg: "gateway 401"})
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(string(blob), "gateway 401") || strings.Contains(string(blob), `"Err":`) {
		t.Errorf("JSON = %s, want the error text and no bare error field", blob)
	}
}

func envOf(m map[string]string) func(string) string {
	return func(k string) string { return m[k] }
}

// The default model is the series file's, never one written in code: a run
// on a model nobody chose cannot be compared with the series it lands in.
func TestResolveSettings_ModelDefaultsToTheSeries(t *testing.T) {
	series := DefaultSeries()
	if series.Model == "" || series.Effort == "" {
		t.Fatalf("series = %+v, want both fields", series)
	}
	env := map[string]string{"EVAL_BASE_URL": "https://x/v1", "EVAL_API_KEY": "k"}
	s, err := ResolveSettings(envOf(env), 0)
	if err != nil || s.Model != series.Model {
		t.Fatalf("model = %q, err = %v, want the series model %q", s.Model, err, series.Model)
	}
	env["EVAL_MODEL"] = "m"
	if s, _ := ResolveSettings(envOf(env), 0); s.Model != "m" {
		t.Errorf("EVAL_MODEL set: model = %q, want m", s.Model)
	}
}

// The series level belongs to the series model. A passed -effort always
// wins, and an explicit empty one is the balanced level, not the series'.
func TestSeries_EffortFor(t *testing.T) {
	s := Series{Model: "pro", Effort: "high"}
	for _, tc := range []struct {
		model, flag string
		set         bool
		want        string
	}{
		{"pro", "", false, "high"},
		{"pro", "low", true, "low"},
		{"pro", "", true, ""},
		{"flash", "", false, ""},
	} {
		if got := s.EffortFor(tc.model, tc.flag, tc.set); got != tc.want {
			t.Errorf("EffortFor(%q, %q, %v) = %q, want %q", tc.model, tc.flag, tc.set, got, tc.want)
		}
	}
}

func TestResolveSettings_NamesEveryMissingVariable(t *testing.T) {
	_, err := ResolveSettings(envOf(nil), 0)
	if err == nil {
		t.Fatal("want an error when nothing is set")
	}
	for _, want := range []string{"EVAL_BASE_URL", "EVAL_API_KEY"} {
		if !strings.Contains(err.Error(), want) {
			t.Errorf("error %q does not name %s", err, want)
		}
	}
}

// No gateway and a vendor key: the vendor route, the key handed to llmwire
// and nothing of the gateway's. A half gateway stays an error, vendor key
// or not: it is a typo, never a request for the vendor.
func TestResolveSettings_VendorRouteWithoutAGateway(t *testing.T) {
	s, err := ResolveSettings(envOf(map[string]string{"LLMWIRE_MIMO_API_KEY": "k"}), 0)
	if err != nil {
		t.Fatal(err)
	}
	env := GatewayEnv(s)
	if s.Route() != "vendor" || env["LLMWIRE_MIMO_API_KEY"] != "k" || len(env) != 1 {
		t.Errorf("route %q, env keys %d: want vendor and the mimo key alone", s.Route(), len(env))
	}
	if _, err := ResolveSettings(envOf(map[string]string{"LLMWIRE_MIMO_API_KEY": "k", "EVAL_BASE_URL": "https://gw"}), 0); err == nil ||
		!strings.Contains(err.Error(), "unset EVAL_BASE_URL and EVAL_API_KEY") {
		t.Errorf("a gateway URL without its key must still fail, saying what blocks the vendor key: %v", err)
	}
	if _, err := ResolveSettings(envOf(map[string]string{"LLMWIRE_MIMO_API_KEY": "k", "EVAL_ALIAS": "x"}), 0); err == nil {
		t.Error("EVAL_ALIAS on the vendor route must fail, never be dropped silently")
	}
}

// resolveWindow's advice is to set OPENAI_CONTEXT_WINDOW; honouring it here
// is what makes that followable rather than a permanent failure. The flag
// wins: an operator who passed it meant it.
func TestResolveSettings_ContextWindowFromFlagThenEnv(t *testing.T) {
	env := envOf(map[string]string{"EVAL_BASE_URL": "u", "EVAL_API_KEY": "k", "EVAL_MODEL": "m",
		"OPENAI_CONTEXT_WINDOW": "2000000"})
	if s, err := ResolveSettings(env, 0); err != nil || s.ContextWindow != 2_000_000 {
		t.Fatalf("env: window = %d, err = %v", s.ContextWindow, err)
	}
	if s, err := ResolveSettings(env, 1_000_000); err != nil || s.ContextWindow != 1_000_000 {
		t.Fatalf("flag over env: window = %d, err = %v", s.ContextWindow, err)
	}
}

// The alias must default to the model's own id. An invented one only works
// on a LiteLLM instance configured with that name: a real run against a
// plain OpenAI-compatible host failed Startup with "not listed by the
// gateway for this key" while listing the model under its real name.
func TestGatewayEnv_AliasDefaultsToTheModelName(t *testing.T) {
	env := GatewayEnv(Settings{BaseURL: "https://x/v1", APIKey: "k", Model: "m"})
	if got := env["LLMWIRE_LITELLM_MODELS"]; got != "m=m" {
		t.Errorf("MODELS = %q, want m=m: the endpoint serves the model under its own name", got)
	}
}

// A gateway failure must not read as a prompt result in either direction.
func TestScore_IncompleteCaseIsNotAPromptResult(t *testing.T) {
	// The dangerous direction: a case with nothing seeded fails, and
	// caught == seeded == 0 would otherwise be a pass.
	s := Score{Results: []Result{{Case: "clean", ErrMsg: "gateway 503"}}}
	if s.ErrMissed() != nil {
		t.Error("ErrMissed fires on a case that seeded nothing; that is why ErrIncomplete exists")
	}
	if err := s.ErrIncomplete(); err == nil || !strings.Contains(err.Error(), "gateway 503") {
		t.Errorf("ErrIncomplete = %v, want it to name the failure", err)
	}
	// A non-OK outcome counts too, even without an error value.
	s = Score{Results: []Result{{Case: "c", Outcome: inference.OutcomeTimedOut.String()}}}
	if s.ErrIncomplete() == nil {
		t.Error("a timed-out case is not a prompt result")
	}
}

func TestScore_ReportNamesMissesAndWhyTheyMatter(t *testing.T) {
	s := Score{Seeded: 1, Results: []Result{{
		Case: "c", Outcome: inference.OutcomeOK.String(),
		Matches: []Match{{Expected: Expected{ID: "bug", Why: "it panics"},
			Finding: -1, Why: "no finding on a/b.go"}},
	}}}
	var buf strings.Builder
	s.Report(&buf)
	for _, want := range []string{"MISS", "bug", "no finding on a/b.go", "it panics"} {
		if !strings.Contains(buf.String(), want) {
			t.Errorf("report does not mention %q:\n%s", want, buf.String())
		}
	}
}

// A byte-identical repeat pins nothing new, so it is not invention. The
// fixture is the real pair from run2's lock-not-released, optional pointer
// fields included: findingKey dereferences them, and comparing the pointers
// instead would make every finding unique and collapse nothing.
func TestRun_ByteIdenticalDuplicateIsNotExtra(t *testing.T) {
	conf, head, sugg := 100, "Deadlock on unknown team", "r.mu.Unlock()"
	dup := inference.ReviewFinding{
		File: "a/b.go", Line: 11, Severity: "issue",
		Comment:    "the early return leaves the mutex held, a nil guard would panic",
		Confidence: &conf, Headline: &head, Suggestion: &sugg,
		Evidence: []string{fixtureLine(11)},
	}
	score := Run(context.Background(), client(dup, dup), "{files}", oneCase(seeded), countStub)
	r := score.Results[0]
	// The raw list is the record of what the model said, so it keeps both.
	if score.Caught != 1 || score.Extra != 0 || r.Duplicates != 1 || len(r.Findings) != 2 {
		t.Errorf("caught %d, extra %d, duplicates %d, findings %d; want 1, 0, 1, 2",
			score.Caught, score.Extra, r.Duplicates, len(r.Findings))
	}
}

// Two DISTINCT findings on one expectation stay Extra. Separating "second
// honest finding about the same bug" from "unrelated remark that lands in the
// window" needs semantics, which the bluntness rule rules out.
func TestRun_SecondDistinctFindingOnOneExpectationIsExtra(t *testing.T) {
	score := Run(context.Background(), client(
		finding("a/b.go", 11, "nil deref here"),
		finding("a/b.go", 12, "this will panic too"),
	), "{files}", oneCase(seeded), countStub)
	if score.Caught != 1 || score.Extra != 1 || score.Results[0].Duplicates != 0 {
		t.Errorf("caught %d, extra %d, duplicates %d; want 1, 1, 0", score.Caught, score.Extra, score.Results[0].Duplicates)
	}
}

// The clean controls are the false-positive floor, and until ErrInvented they
// reached no exit code: a run inventing a finding on every one of them exited 0.
func TestScore_InventedFindingOnACleanControlFails(t *testing.T) {
	score := Run(context.Background(), client(finding("a/b.go", 3, "nit")), "{files}", oneCase(), countStub)
	err := score.ErrInvented()
	if err == nil || !strings.Contains(err.Error(), "c: 1") {
		t.Fatalf("ErrInvented = %v, want the case and count named", err)
	}
	if score.ErrMissed() != nil {
		t.Errorf("ErrMissed should stay nil: nothing was seeded to miss")
	}
}

// A corpus file is read strictly: a misspelt key, a blocking id the case's
// AGENTS.md does not mark and data after the object refuse to load instead
// of quietly changing what the case asks.
func TestLoadCorpusCase_Refuses(t *testing.T) {
	cases := map[string]struct{ raw, why string }{
		"misspelt key":     {`{"name":"c","expected_visuals":[]}`, "unknown field"},
		"unknown blocking": {`{"name":"c","agents_md":"- [blocking] no float money\n","expected":[{"id":"E1","file":"a.go","lines":[1,2],"keywords":["x"],"blocking":"B2"}]}`, `expected "E1": blocking "B2"`},
		"data after it":    {`{"name":"c"}{"name":"c","expected":[]}`, "data after"},
	}
	for name, c := range cases {
		if _, err := loadCorpusCase("corpus/c.json", []byte(c.raw)); err == nil || !strings.Contains(err.Error(), c.why) {
			t.Errorf("%s: err = %v, want a refusal saying %q", name, err, c.why)
		}
	}
	ok := `{"name":"c","agents_md":"- [blocking] no float money\n","expected":[{"file":"a.go","lines":[1,2],"keywords":["x"],"blocking":"B1"}]}`
	if _, err := loadCorpusCase("corpus/c.json", []byte(ok)); err != nil {
		t.Errorf("a known blocking id refused: %v", err)
	}
}

// The corpus ships with the binary, so a broken case file is a build-time
// asset problem rather than something only a live run would surface. A
// window outside the file makes a case unwinnable.
func TestLoadCorpus_EveryCaseIsUsable(t *testing.T) {
	cases := testCorpus(t)
	var clean int
	for _, c := range cases {
		if len(c.Files) == 0 {
			t.Errorf("%s has no files", c.Name)
		}
		if len(c.Expected) == 0 {
			clean++
		}
		for _, e := range c.Expected {
			if e.ID == "" || e.File == "" || len(e.Keywords) == 0 || e.Why == "" {
				t.Errorf("%s: expected %q is missing id, file, keywords or why", c.Name, e.ID)
			}
			if e.Lines[0] <= 0 || e.Lines[1] < e.Lines[0] {
				t.Errorf("%s: expected %q has line window %v", c.Name, e.ID, e.Lines)
			}
			i := slices.IndexFunc(c.Files, func(f diff.FileReviewData) bool { return samePath(e.File, f.Path) })
			if i < 0 {
				t.Errorf("%s: expected %q points at %s, which the case does not contain", c.Name, e.ID, e.File)
				continue
			}
			if n := len(strings.Split(strings.TrimRight(c.Files[i].Content, "\n"), "\n")); e.Lines[1] > n {
				t.Errorf("%s: %q window %v ends past %s, which has %d lines", c.Name, e.ID, e.Lines, e.File, n)
			}
		}
	}
	if clean == 0 {
		t.Error("no case without expected findings: without one, " +
			"'caught every seeded bug' is satisfied by reporting everything")
	}
}

// A fabricated hunk header makes a case unwinnable. The review prompt asks
// for the line in the NEW version and the file content is rendered
// unnumbered, so the model anchors off the header: a header claiming a start
// the content does not have scores a correct finding outside the window, and
// the eval reports a prompt regression that is really a corpus bug. This
// caught exactly that in both original cases.
func TestCorpus_HunkHeadersAgreeWithContent(t *testing.T) {
	header := regexp.MustCompile(`^@@ -\d+(?:,\d+)? \+(\d+)(?:,(\d+))? @@`)
	for _, c := range testCorpus(t) {
		for _, f := range c.Files {
			lines := strings.Split(strings.TrimRight(f.Diff, "\n"), "\n")
			if header.FindStringSubmatch(lines[0]) == nil {
				t.Errorf("%s: %s has no hunk header: %q", c.Name, f.Path, lines[0])
				continue
			}
			// Split per hunk: a later @@ left in the previous hunk's body
			// would be compared against content and fail a valid case.
			var hunks [][]string
			for _, l := range lines {
				if strings.HasPrefix(l, "@@") {
					hunks = append(hunks, nil)
				}
				hunks[len(hunks)-1] = append(hunks[len(hunks)-1], l)
			}
			content := strings.Split(f.Content, "\n")
			for _, h := range hunks {
				m := header.FindStringSubmatch(h[0])
				if m == nil {
					t.Errorf("%s: %s has a malformed hunk header: %q", c.Name, f.Path, h[0])
					continue
				}
				start, _ := strconv.Atoi(m[1])

				// The hunk's whole new side must sit at `start` in the
				// content. Comparing only the first line would pass on a hunk
				// whose body diverges later, and a blank context line matches
				// anywhere.
				var newSide []string
				for _, l := range h[1:] {
					if strings.HasPrefix(l, "-") {
						continue
					}
					// Strip exactly one marker byte, not "+" then " ": a line
					// added as "+ foo" would otherwise lose its real leading
					// space and never match the content.
					if l == "" {
						newSide = append(newSide, "")
						continue
					}
					newSide = append(newSide, l[1:])
				}
				newCount := len(newSide)
				if start < 1 || start+newCount-1 > len(content) {
					t.Errorf("%s: %s hunk claims new lines %d-%d, content has %d",
						c.Name, f.Path, start, start+newCount-1, len(content))
					continue
				}
				if got := content[start-1 : start-1+newCount]; !slices.Equal(got, newSide) {
					t.Errorf("%s: %s header says new line %d, but content there is\n%q\nnot the hunk's new side\n%q",
						c.Name, f.Path, start, got, newSide)
				}
				if m[2] != "" {
					if want, _ := strconv.Atoi(m[2]); want != newCount {
						t.Errorf("%s: %s header counts %d new-side lines, hunk body has %d",
							c.Name, f.Path, want, newCount)
					}
				}
			}
		}
	}
}

func client(f ...inference.ReviewFinding) stubReviewer { return stubReviewer{findings: f} }
