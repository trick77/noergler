package config

import (
	"testing"
	"time"
)

// The pool defaults, and an override. A per-team cap equal to the global one
// is legal: one team may use the whole pool, a deliberate choice.
func TestQueue_DefaultsAndOverrides(t *testing.T) {
	q := newEnv(t).mustLoad().Queue
	if q.InferenceConcurrency != 6 || q.InferenceConcurrencyPerTeam != 2 || q.InferenceCallTimeout != 10*time.Minute {
		t.Errorf("defaults = %+v", q)
	}
	e := newEnv(t)
	e.set("REVIEW_INFERENCE_CONCURRENCY", "4", "REVIEW_INFERENCE_CONCURRENCY_PER_TEAM", "4", "REVIEW_INFERENCE_CALL_TIMEOUT", "15m")
	if q := e.mustLoad().Queue; q.InferenceConcurrency != 4 || q.InferenceConcurrencyPerTeam != 4 || q.InferenceCallTimeout != 15*time.Minute {
		t.Errorf("overrides = %+v", q)
	}
}
