package evals

import (
	"context"
	"testing"

	"github.com/trick77/noergler/internal/inference"
)

// priced answers every review in rounds calls of nano each; nano nil is a
// gateway that names no price.
type priced struct {
	rounds int
	nano   *int64
	asked  int
}

func (p *priced) Review(context.Context, inference.ReviewRequest) inference.ReviewResult {
	p.asked++
	out := inference.ReviewResult{Outcome: inference.OutcomeOK, Cost: inference.CallCost{Answered: true}}
	for range p.rounds {
		out.Rounds = append(out.Rounds, inference.CallCost{NanoUSD: p.nano, Answered: true})
	}
	if p.nano != nil {
		sum := *p.nano * int64(p.rounds)
		out.Cost.NanoUSD = &sum
	}
	return out
}

// An unpriced last answer stops nothing: the run is through, and paid for.
func TestLimited_UnpricedLastAnswerIsNoStop(t *testing.T) {
	t.Parallel()
	l := Limited{Reviewer: &priced{rounds: 1}, MaxNanoUSD: 1}
	if out := l.Review(context.Background(), inference.ReviewRequest{}); out.Err != nil || l.Err() != nil {
		t.Errorf("%v, %v", out.Err, l.Err())
	}
}

func TestLimited(t *testing.T) {
	t.Parallel()
	cent := int64(10_000_000)
	for name, tc := range map[string]struct {
		gateway priced
		limit   Limited
		reviews int // that reach the gateway, of four
		stopped bool
	}{
		"no limit":                  {priced{rounds: 3, nano: &cent}, Limited{}, 4, false},
		"exactly the calls":         {priced{rounds: 1, nano: &cent}, Limited{MaxCalls: 4}, 4, false},
		"tool rounds count":         {priced{rounds: 3, nano: &cent}, Limited{MaxCalls: 5}, 2, true},
		"the cost":                  {priced{rounds: 1, nano: &cent}, Limited{MaxNanoUSD: 2 * cent}, 2, true},
		"unpriced under a cost cap": {priced{rounds: 1}, Limited{MaxNanoUSD: cent}, 1, true},
		"unpriced without one":      {priced{rounds: 1}, Limited{MaxCalls: 9}, 4, false},
		"failed calls count":        {priced{rounds: 0}, Limited{MaxCalls: 2}, 2, true},
	} {
		tc.limit.Reviewer = &tc.gateway
		for range 4 {
			tc.limit.Review(context.Background(), inference.ReviewRequest{})
		}
		if tc.gateway.asked != tc.reviews || (tc.limit.Err() != nil) != tc.stopped {
			t.Errorf("%s: %d reviews, stopped: %v; want %d, %v", name, tc.gateway.asked, tc.limit.Err(), tc.reviews, tc.stopped)
		}
	}
}
