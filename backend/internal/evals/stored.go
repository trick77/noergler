package evals

import (
	"cmp"
	"embed"
	"encoding/json"
	"errors"
	"fmt"
	"io/fs"
	"path"
	"regexp"
	"slices"
	"strconv"
	"strings"
	"sync"
	"time"
)

// The recorded series runs, so a release carries the runs it was judged by.
// Not sampled/, conflicts/ and compliance/: other reports, other scorers.
//
//go:embed results/*.json
var resultsFS embed.FS

// StoredRun is a recorded series run: its report, and what its file name says.
type StoredRun struct {
	Score
	// ID is the file name without its extension.
	ID string
	// Date is the day of the run, midnight UTC; Number the run of that day at
	// that pair, from 1.
	Date   time.Time
	Number int
	// KeptAt is when the instance kept the run, zero on one it did not make:
	// the file does not say.
	KeptAt time.Time
	// Raw is the file as recorded.
	Raw []byte
}

// ShippedRuns are the runs in results, newest first. Read once, on the first
// call: they are megabytes of JSON only the evals page needs, and a file that
// does not load must fail that page, never the boot.
var ShippedRuns = sync.OnceValues(func() ([]StoredRun, error) {
	names, err := fs.Glob(resultsFS, "results/*.json")
	if err != nil {
		return nil, err
	}
	out := make([]StoredRun, 0, len(names))
	for _, name := range names {
		raw, err := resultsFS.ReadFile(name)
		if err != nil {
			return nil, err
		}
		run, err := ParseRun(path.Base(name), raw)
		if err != nil {
			return nil, fmt.Errorf("%s: %w", name, err)
		}
		run.Partial = run.Partial || oldSelections[run.ID]
		out = append(out, run)
	}
	SortRuns(out)
	return out, nil
})

// oldSelections are the shipped runs over chosen cases from before a report
// recorded that (Partial), as their README rows say. Listed, not told by the
// number of cases: the first corpora had no more than these. Closed: a new
// run records it.
var oldSelections = map[string]bool{
	"2026-10-02-gpt-5.5-high-5cases":      true,
	"2026-11-15-mimo-v2.6-pro-high":       true,
	"2026-11-20-mimo-v2.6-pro-high-run10": true,
	"2026-11-20-mimo-v2.6-pro-high-run11": true,
	"2026-11-20-mimo-v2.6-pro-high-run12": true,
}

// SortRuns puts the newest run first: by day, then by when it was kept. The
// number counts per pair, so across models it says nothing about time: a
// pair's fourth run of a day would stand over another's first, made later. It
// orders only what has no time, runs made elsewhere, below the day's kept ones;
// by file name "-run10" would come before "-run2".
func SortRuns(runs []StoredRun) {
	slices.SortFunc(runs, func(a, b StoredRun) int {
		return cmp.Or(b.Date.Compare(a.Date), b.KeptAt.Compare(a.KeptAt),
			cmp.Compare(b.Number, a.Number), cmp.Compare(a.ID, b.ID))
	})
}

// runName is <date>-<pair>[-run<n>]; the lazy pair leaves the number out.
var runName = regexp.MustCompile(`^(\d{4}-\d{2}-\d{2})-(.+?)(?:-run([1-9]\d*))?$`)

// oldPair is <model>-<effort>[-<n>cases], read only for a report that does
// not name its pair. A model's own name holds dashes and digits; the level is
// the last plain word.
var oldPair = regexp.MustCompile(`^(.+)-([a-z]+)(?:-\d+cases)?$`)

// ParseRun reads a result file. Files from before RunInfo take the pair from
// the name; whatever else they do not have stays empty, which means not
// recorded, never zero. A file whose cases do not add up to its totals is
// refused: the page would show two figures for one thing.
func ParseRun(name string, raw []byte) (StoredRun, error) {
	id := strings.TrimSuffix(name, ".json")
	m := runName.FindStringSubmatch(id)
	if m == nil {
		return StoredRun{}, errors.New("the name is not <date>-<model>-<effort>[-run<n>].json")
	}
	run := StoredRun{ID: id, Number: 1, Raw: raw}
	if err := json.Unmarshal(raw, &run.Score); err != nil {
		return StoredRun{}, err
	}
	var err error
	if run.Date, err = time.Parse(time.DateOnly, m[1]); err != nil {
		return StoredRun{}, err
	}
	if m[3] != "" {
		if run.Number, err = strconv.Atoi(m[3]); err != nil {
			return StoredRun{}, err
		}
	}
	if run.Model != "" {
		if want := filePair(run.Model, run.Effort); m[2] != want {
			return StoredRun{}, fmt.Errorf("the name says %s, the report %s", m[2], want)
		}
	} else if pair := oldPair.FindStringSubmatch(m[2]); pair != nil {
		run.Model, run.Effort = pair[1], pair[2]
	} else {
		return StoredRun{}, errors.New("neither the report nor the name says which model and level it ran at")
	}
	if len(run.Results) == 0 {
		return StoredRun{}, errors.New("the report has no cases")
	}
	for _, r := range run.Results {
		for _, match := range r.Matches {
			if match.Found && (match.Finding < 0 || match.Finding >= len(r.Findings)) {
				return StoredRun{}, fmt.Errorf("case %s: a match names finding %d of %d", r.Case, match.Finding, len(r.Findings))
			}
		}
	}
	t := run.Tally()
	if t.Seeded != run.Seeded || t.Caught != run.Caught || t.Extra != run.Extra ||
		t.FalseTasks != run.FalseTasks || t.FalseFixed != run.FalseFixed || t.Repeated != run.Repeated {
		return StoredRun{}, fmt.Errorf("the cases add up to %+v, the report says otherwise", t)
	}
	return run, nil
}

// NextRunName is the file name for a run of day at a pair: the first of the
// day's names taken does not know.
func NextRunName(day time.Time, model, effort string, taken func(name string) bool) string {
	base := day.UTC().Format(time.DateOnly) + "-" + filePair(model, effort)
	name := base + ".json"
	for n := 2; taken(name); n++ {
		name = fmt.Sprintf("%s-run%d.json", base, n)
	}
	return name
}

var notFileWord = regexp.MustCompile(`[^A-Za-z0-9._-]+`)

// filePair is a model id and level as a file name carries them.
func filePair(model, effort string) string {
	return notFileWord.ReplaceAllString(model+"-"+effort, "-")
}

// EffortSent is the level a run records: the one the client sent, so an unset
// level is named by what it resolved to and one pair has one name. A client
// that cannot say (a test's) leaves the configured one, "balanced" for none.
func EffortSent(client Reviewer, configured string) string {
	if c, ok := client.(interface{ Effort() string }); ok {
		configured = cmp.Or(c.Effort(), configured)
	}
	return cmp.Or(configured, "balanced")
}
