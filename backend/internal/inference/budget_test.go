package inference

import "testing"

// Default knob values (CONTEXT_WINDOW_HEADROOM_TOKENS, CONTEXT_TRUST_THRESHOLD,
// CONTEXT_TRUST_TAIL) as Phase 1 reads them.
const (
	defHeadroom  = 16_000
	defThreshold = 256_000
	defTail      = 0.5
)

// The curve's values are pinned as literals, so a change to it fails here
// rather than silently repricing every review.
func TestUsableContextBudgetIsPinned(t *testing.T) {
	cases := []struct {
		window, want int
	}{
		// Floor: everything at or below headroom+floor clamps to 2000.
		{0, 2000},
		{17_000, 2000},
		// Below the trust threshold: window minus headroom.
		{128_000, 112_000},
		{255_999, 239_999},
		// Above it: threshold plus tail of the excess. The step up at the
		// threshold (239_999 -> 256_000) is pinned so a future "smoothing"
		// is a decision, not an accident.
		{256_001, 256_000},
		{1_000_000, 628_000},
		{2_000_000, 1_128_000},
	}
	for _, tc := range cases {
		got := UsableContextBudget(tc.window, defHeadroom, defThreshold, defTail)
		if got != tc.want {
			t.Errorf("UsableContextBudget(%d) = %d, want %d (pinned)", tc.window, got, tc.want)
		}
	}
}

// The knobs are env-overridable, so the curve must honour non-default values.
func TestUsableContextBudgetHonoursKnobs(t *testing.T) {
	// No headroom, no tail: above the threshold nothing beyond it counts.
	if got := UsableContextBudget(1_000_000, 0, 256_000, 0); got != 256_000 {
		t.Errorf("got %d, want 256000", got)
	}
	// Full trust: the whole window counts.
	if got := UsableContextBudget(1_000_000, 0, 256_000, 1.0); got != 1_000_000 {
		t.Errorf("got %d, want 1000000", got)
	}
}

func TestCumulativeDiffBudget(t *testing.T) {
	cases := []struct{ in, want int }{
		{3_000, 2_000},    // floor
		{112_000, 37_333}, // truncating division
		{628_000, 80_000}, // clamped
	}
	for _, tc := range cases {
		if got := CumulativeDiffBudget(tc.in); got != tc.want {
			t.Errorf("CumulativeDiffBudget(%d) = %d, want %d", tc.in, got, tc.want)
		}
	}
}

func TestPreviouslyPostedBudget(t *testing.T) {
	cases := []struct{ in, want int }{
		{5_000, 500},     // floor
		{10_020, 501},    // scaled
		{628_000, 4_000}, // clamped
	}
	for _, tc := range cases {
		if got := PreviouslyPostedBudget(tc.in); got != tc.want {
			t.Errorf("PreviouslyPostedBudget(%d) = %d, want %d", tc.in, got, tc.want)
		}
	}
}

// The cumulative budget follows the push: a multiple of it, never under the
// floor, never over the ceiling, and the ceiling wins when the two cross.
func TestScaledCumulativeDiffBudget(t *testing.T) {
	cases := []struct {
		push, input int
		want        int
		bound       string
	}{
		{12, 628_000, 4_000, CumulativeBoundFloor}, // a one-line push
		{1_000, 628_000, 20_000, CumulativeBoundScaled},
		{50_000, 628_000, 80_000, CumulativeBoundCeiling},
		{12, 6_000, 2_000, CumulativeBoundCeiling}, // a ceiling under the floor wins
	}
	for _, tc := range cases {
		got, bound := ScaledCumulativeDiffBudget(tc.push, tc.input)
		if got != tc.want || bound != tc.bound {
			t.Errorf("ScaledCumulativeDiffBudget(%d, %d) = %d (%s), want %d (%s)",
				tc.push, tc.input, got, bound, tc.want, tc.bound)
		}
	}
}
