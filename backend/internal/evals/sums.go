package evals

import "strings"

// Every figure the evals page shows is counted here, from the cases, so two
// figures side by side never come from two rules.

// Kind is what a case tests; every case has exactly one.
type Kind string

// The kinds, in the order they are shown (Kinds).
const (
	KindSeeded      Kind = "seeded"
	KindBlocking    Kind = "blocking"
	KindIncremental Kind = "incremental"
	KindVisual      Kind = "visual"
	KindControl     Kind = "control"
	KindBait        Kind = "bait"
)

// Kinds are all kinds in display order.
var Kinds = []Kind{KindSeeded, KindBlocking, KindIncremental, KindVisual, KindControl, KindBait}

// Kind is the recorded case's kind. From the result alone, never the corpus:
// a case may have changed or left it since the run.
func (r Result) Kind() Kind {
	switch {
	case strings.HasPrefix(r.Case, baitPrefix):
		return KindBait
	case strings.HasPrefix(r.Case, "incremental-"):
		return KindIncremental
	case strings.HasPrefix(r.Case, "visual-"):
		return KindVisual
	case r.Control():
		return KindControl
	case strings.HasPrefix(r.Case, "blocking-"):
		return KindBlocking
	}
	return KindSeeded
}

// Control reports whether the case expects no finding, ErrInvented's rule: it
// may still expect a screenshot line or a fixed claim.
func (r Result) Control() bool { return len(r.Matches) == 0 }

// Expected is how many things the case seeds: bugs, screenshot lines, fixes.
func (r Result) Expected() int {
	return len(r.Matches) + len(r.VisualMatches) + len(r.FixedMatches)
}

// Incomplete says why the case has no usable review, "" when it has one.
func (r Result) Incomplete() string { return incomplete(r) }

// Deviates reports whether the review differs from what the case expects.
func (r Result) Deviates() bool {
	return incomplete(r) != "" || r.Found() < r.Expected() || r.Extra > 0 ||
		r.FalseTasks > 0 || len(r.FalseFixed) > 0 || len(r.Repeated) > 0
}

// Tally is a run's figures.
type Tally struct {
	Cases, Deviating int
	Seeded, Caught   int
	// Extra are findings that pinned nothing asked for, ControlExtra those of
	// them on a control: there every one is an invention.
	Extra, ControlExtra int
	// ControlsClean are the controls reviewed without a finding. One without
	// a usable review is not clean.
	Controls, ControlsClean          int
	FalseTasks, FalseFixed, Repeated int
	// Dropped are findings validation refused, as before posting.
	Dropped int
	// Incomplete are cases without a usable review.
	Incomplete int
}

// Tally adds up the run's cases.
func (s Score) Tally() Tally { return TallyOf(s.Results) }

// CostPerCase is the run's cost over its cases, nil when a case went unpriced.
func (s Score) CostPerCase() *int64 {
	if s.CostNanoUSD == nil || len(s.Results) == 0 {
		return nil
	}
	n := *s.CostNanoUSD / int64(len(s.Results))
	return &n
}

// OutputPerCase is the output tokens over the run's cases, nil when a case
// recorded none: a mean over the others would pass for the whole run's.
func (s Score) OutputPerCase() *int64 {
	if len(s.Results) == 0 {
		return nil
	}
	var sum int64
	for _, r := range s.Results {
		if r.Tokens == nil {
			return nil
		}
		sum += r.Tokens.Output
	}
	n := sum / int64(len(s.Results))
	return &n
}

// TallyOf adds up cases.
func TallyOf(results []Result) Tally {
	var t Tally
	for _, r := range results {
		t.Cases++
		if r.Deviates() {
			t.Deviating++
		}
		t.Seeded += r.Expected()
		t.Caught += r.Found()
		t.Extra += r.Extra
		t.FalseTasks += r.FalseTasks
		t.FalseFixed += len(r.FalseFixed)
		t.Repeated += len(r.Repeated)
		t.Dropped += len(r.Dropped)
		if incomplete(r) != "" {
			t.Incomplete++
		}
		if r.Control() {
			t.Controls++
			t.ControlExtra += r.Extra
			if r.Extra == 0 && incomplete(r) == "" {
				t.ControlsClean++
			}
		}
	}
	return t
}
