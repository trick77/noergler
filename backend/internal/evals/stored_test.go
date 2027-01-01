package evals

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"maps"
	"os"
	"regexp"
	"strings"
	"testing"
	"time"

	"github.com/trick77/toolkit/llmwire"

	"github.com/trick77/noergler/internal/inference"
)

func shippedRuns(t *testing.T) []StoredRun {
	t.Helper()
	runs, err := ShippedRuns()
	if err != nil {
		t.Fatal(err)
	}
	return runs
}

// Every committed series run is embedded, loads, and has its README row: a
// run that breaks one of the three would be missing from the page unseen.
func TestShippedRuns_EveryFileLoadsAndHasARow(t *testing.T) {
	t.Parallel()
	files, err := os.ReadDir("results")
	if err != nil {
		t.Fatal(err)
	}
	want := 0
	for _, f := range files {
		if strings.HasSuffix(f.Name(), ".json") {
			want++
		}
	}
	if got := len(shippedRuns(t)); got != want || want == 0 {
		t.Errorf("%d runs loaded of %d files", got, want)
	}
	readme, err := os.ReadFile("results/README.md")
	if err != nil {
		t.Fatal(err)
	}
	if rows := len(regexp.MustCompile(`(?m)^\| 20\d\d-`).FindAll(readme, -1)); rows != want {
		t.Errorf("results/README.md has %d run rows for %d files", rows, want)
	}
}

// A shipped run is partial exactly where its README row says "N of M": the page
// tells full runs from selections by it, and the old files do not say.
func TestShippedRuns_PartialAsTheREADMESays(t *testing.T) {
	t.Parallel()
	readme, err := os.ReadFile("results/README.md")
	if err != nil {
		t.Fatal(err)
	}
	row := regexp.MustCompile(`(?m)^\| (20\d\d-\d\d-\d\d) \| ([^|]+) \| ([^|]+) \| (\d+) of \d+ `)
	want, got := map[string]int{}, map[string]int{}
	for _, m := range row.FindAllStringSubmatch(string(readme), -1) {
		want[strings.Join(m[1:], " ")]++
	}
	listed := 0
	for _, r := range shippedRuns(t) {
		if r.Partial {
			got[fmt.Sprintf("%s %s %s %d", r.Date.Format(time.DateOnly), r.Model, r.Effort, len(r.Results))]++
		}
		if oldSelections[r.ID] {
			listed++
		}
	}
	if len(want) == 0 || !maps.Equal(got, want) {
		t.Errorf("partial runs %v, the README says %v", got, want)
	}
	if listed != len(oldSelections) {
		t.Errorf("%d of %d old selections name a shipped run", listed, len(oldSelections))
	}
}

func TestShippedRuns_NewestFirstByNumber(t *testing.T) {
	t.Parallel()
	runs := shippedRuns(t)
	at := map[string]int{}
	for i, r := range runs {
		at[r.ID] = i
		if i > 0 && r.Date.After(runs[i-1].Date) {
			t.Errorf("%s stands after the older %s", r.ID, runs[i-1].ID)
		}
	}
	const day = "2026-11-19-mimo-v2.6-pro-high"
	first, second, tenth := at[day], at[day+"-run2"], at[day+"-run10"]
	if tenth >= second || second >= first {
		t.Errorf("run10 at %d, run2 at %d, the first at %d: want them in that order", tenth, second, first)
	}
}

// A model's first run of the day stands over another model's fourth when it
// was made later; the day's shipped runs follow, by number.
func TestSortRuns_NewestFirstAcrossModels(t *testing.T) {
	t.Parallel()
	day := time.Date(2027, 1, 1, 0, 0, 0, 0, time.UTC)
	kept := func(id string, number, hour int) StoredRun {
		return StoredRun{ID: id, Date: day, Number: number, KeptAt: day.Add(time.Duration(hour) * time.Hour)}
	}
	runs := []StoredRun{
		{ID: "shipped-run2", Date: day, Number: 2},
		kept("a", 1, 7), kept("a-run4", 4, 10), kept("a-run2", 2, 8), kept("b", 1, 11), kept("a-run3", 3, 9),
		{ID: "shipped-run10", Date: day, Number: 10},
		{ID: "next-day", Date: day.AddDate(0, 0, 1), Number: 1},
	}
	SortRuns(runs)
	var got []string
	for _, r := range runs {
		got = append(got, r.ID)
	}
	if want := "next-day b a-run4 a-run3 a-run2 a shipped-run10 shipped-run2"; strings.Join(got, " ") != want {
		t.Errorf("order %v, want %s", got, want)
	}
}

// A committed run holds no address: it goes to a public repository.
func TestShippedRuns_RouteIsNoAddress(t *testing.T) {
	t.Parallel()
	for _, r := range shippedRuns(t) {
		if r.Route != "" && r.Route != "vendor" && r.Route != "gateway" {
			t.Errorf("%s: route %q", r.ID, r.Route)
		}
	}
}

func TestParseRun_Names(t *testing.T) {
	t.Parallel()
	const old = `{"Results":[{"Case":"clean-x","Outcome":"ok"}]}`
	const recorded = `{"Model":"zai/glm-9","Effort":"max","Results":[{"Case":"clean-x","Outcome":"ok"}]}`
	for _, tc := range []struct {
		name, raw, model, effort string
		number                   int
	}{
		{"2026-10-02-gpt-5.5-high-5cases.json", old, "gpt-5.5", "high", 1},
		{"2026-11-19-mimo-v2.6-pro-high-run10.json", old, "mimo-v2.6-pro", "high", 10},
		{"2026-12-30-zai-glm-9-max-run2.json", recorded, "zai/glm-9", "max", 2},
		{"2026-12-30-m-budget-8000.json", `{"Model":"m","Effort":"budget 8000","Results":[{"Case":"x","Outcome":"ok"}]}`, "m", "budget 8000", 1},
	} {
		run, err := ParseRun(tc.name, []byte(tc.raw))
		if err != nil {
			t.Errorf("%s: %v", tc.name, err)
			continue
		}
		if run.Model != tc.model || run.Effort != tc.effort || run.Number != tc.number {
			t.Errorf("%s: %s at %s, run %d", tc.name, run.Model, run.Effort, run.Number)
		}
	}
}

func TestParseRun_Refuses(t *testing.T) {
	t.Parallel()
	const name = "2026-12-30-m-high.json"
	for what, tc := range map[string]struct{ name, raw string }{
		"a name without a date":     {"m-high.json", `{"Results":[{"Case":"x","Outcome":"ok"}]}`},
		"another pair in the name":  {name, `{"Model":"n","Effort":"high","Results":[{"Case":"x","Outcome":"ok"}]}`},
		"totals that do not add up": {name, `{"Caught":1,"Results":[{"Case":"x","Outcome":"ok"}]}`},
		"a match on no finding":     {name, `{"Seeded":1,"Caught":1,"Results":[{"Case":"x","Outcome":"ok","Matches":[{"Found":true,"Finding":3}]}]}`},
		"no cases":                  {name, `{}`},
		"no JSON":                   {name, `{`},
	} {
		if _, err := ParseRun(tc.name, []byte(tc.raw)); err == nil {
			t.Errorf("%s was accepted", what)
		}
	}
}

func TestNextRunName(t *testing.T) {
	t.Parallel()
	day := time.Date(2026, 12, 30, 23, 0, 0, 0, time.UTC)
	have := map[string]bool{}
	for _, want := range []string{"2026-12-30-a-b-high.json", "2026-12-30-a-b-high-run2.json", "2026-12-30-a-b-high-run3.json"} {
		got := NextRunName(day, "a/b", "high", func(n string) bool { return have[n] })
		if got != want {
			t.Fatalf("got %s, want %s", got, want)
		}
		have[got] = true
	}
}

// The parts of a run add up, and its kinds cover every case once.
func TestTally_PartsAddUp(t *testing.T) {
	t.Parallel()
	for _, run := range shippedRuns(t) {
		all, byKind := run.Tally(), map[Kind][]Result{}
		for _, r := range run.Results {
			byKind[r.Kind()] = append(byKind[r.Kind()], r)
		}
		var cases, deviating, seeded, caught int
		for _, k := range Kinds {
			part := TallyOf(byKind[k])
			cases, deviating = cases+part.Cases, deviating+part.Deviating
			seeded, caught = seeded+part.Seeded, caught+part.Caught
		}
		if cases != len(run.Results) || deviating != all.Deviating || seeded != all.Seeded || caught != all.Caught {
			t.Errorf("%s: the kinds add up to %d cases, %d deviating, %d of %d, the run has %+v", run.ID, cases, deviating, caught, seeded, all)
		}
		if all.ControlExtra > all.Extra || all.ControlsClean > all.Controls {
			t.Errorf("%s: %+v", run.ID, all)
		}
	}
}

func TestTally_IncompleteControlIsNotClean(t *testing.T) {
	t.Parallel()
	got := TallyOf([]Result{{Case: "clean-a", Outcome: "ok"}, {Case: "clean-b", Outcome: "timed_out"}})
	if got.Controls != 2 || got.ControlsClean != 1 || got.Incomplete != 1 || got.Deviating != 1 {
		t.Errorf("%+v", got)
	}
}

// failing is a gateway whose errors name everything a file must not.
type failing struct{ err error }

func (f failing) Review(context.Context, inference.ReviewRequest) inference.ReviewResult {
	return inference.ReviewResult{Outcome: inference.OutcomeError, Err: f.err}
}

func TestRun_FailureKeepsNoAddressInTheReport(t *testing.T) {
	t.Parallel()
	const secret = "gateway.internal.example"
	for _, tc := range []struct {
		err  error
		want string
	}{
		{fmt.Errorf("Post https://%s/v1: %w", secret, context.DeadlineExceeded), "context deadline exceeded"},
		{fmt.Errorf("%s: %w for 1m30s", secret, llmwire.ErrStreamIdle), "stream idle"},
		{&llmwire.APIError{StatusCode: 429, Message: "budget of team " + secret, Class: llmwire.ErrRateLimited}, "gateway answered 429"},
		{errors.New("lookup " + secret + ": no such host"), "call failed"},
	} {
		score := Run(context.Background(), failing{tc.err}, "{files}", []Case{{Name: "clean-x"}}, func(string) int { return 1 })
		if got := score.Results[0].ErrMsg; got != tc.want {
			t.Errorf("%v is recorded as %q, want %q", tc.err, got, tc.want)
		}
		raw, err := json.Marshal(score)
		if err != nil {
			t.Fatal(err)
		}
		if strings.Contains(string(raw), secret) {
			t.Errorf("the report names the address: %s", raw)
		}
	}
}

func TestVersions(t *testing.T) {
	t.Parallel()
	if v := CorpusVersion(); !regexp.MustCompile(`^[0-9a-f]{10}$`).MatchString(v) || v != CorpusVersion() {
		t.Errorf("corpus version %q", v)
	}
	if PromptVersion("a") == PromptVersion("b") {
		t.Error("the prompt version does not follow the prompt")
	}
}
