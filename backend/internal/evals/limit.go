package evals

import (
	"context"
	"errors"
	"fmt"

	"github.com/trick77/noergler/internal/inference"
)

// Limited stops a run at a number of gateway calls or at a cost. It is asked
// before each review, so the review that crosses a limit is still paid for;
// everything after it is refused. Not for concurrent use: a series run
// reviews one case after the other.
type Limited struct {
	Reviewer
	// MaxCalls and MaxNanoUSD are the limits, 0 for none.
	MaxCalls   int
	MaxNanoUSD int64

	calls    int
	nano     int64
	unpriced bool // an answer named no price, so nano is too low
	hit      error
}

// Review forwards the review unless a limit was reached.
func (l *Limited) Review(ctx context.Context, req inference.ReviewRequest) inference.ReviewResult {
	if l.hit == nil {
		switch {
		case l.MaxCalls > 0 && l.calls >= l.MaxCalls:
			l.hit = fmt.Errorf("stopped at %d gateway calls", l.calls)
		case l.MaxNanoUSD > 0 && l.unpriced:
			l.hit = errors.New("a call came back without a price, the cost limit cannot hold")
		case l.MaxNanoUSD > 0 && l.nano >= l.MaxNanoUSD:
			l.hit = fmt.Errorf("stopped at $%s", inference.FormatUSD3(l.nano))
		}
	}
	if l.hit != nil {
		return inference.ReviewResult{Outcome: inference.OutcomeError, Err: l.hit}
	}
	out := l.Reviewer.Review(ctx, req)
	// A call that failed before an answer has no round and still was one.
	l.calls += max(1, len(out.Rounds))
	if out.Cost.NanoUSD != nil {
		l.nano += *out.Cost.NanoUSD
	} else if out.Cost.Answered {
		l.unpriced = true
	}
	return out
}

// Err is why the run was stopped, nil when no limit was reached.
func (l *Limited) Err() error { return l.hit }

// Calls is how many gateway calls were made.
func (l *Limited) Calls() int { return l.calls }
