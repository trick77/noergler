package inference

import (
	"strings"
	"testing"

	"github.com/trick77/toolkit/llmwire"
)

// LogLine is the per-call cost record. It warns only where the gateway owed a
// price and did not give one: an endpoint that never prices must not warn on
// every call, or the warning stops meaning anything.
func TestCallCostLogLine(t *testing.T) {
	n := func(v int64) *int64 { return &v }

	cases := []struct {
		name     string
		cost     CallCost
		wantWarn bool
		contains []string
	}{
		{
			name:     "priced call is informational",
			cost:     CallCost{NanoUSD: n(12_300_000), KeySpendNanoUSD: n(5_000_000_000), CallID: "abc"},
			wantWarn: false,
			contains: []string{"response-cost=$0.012", "key-spend=$5.000", "call-id=abc"},
		},
		{
			name:     "a forged version cannot add fields",
			cost:     CallCost{NanoUSD: n(1), CallID: "abc", GatewayVersion: "1 call-id=forged"},
			wantWarn: false,
			contains: []string{`litellm-version="1 call-id=forged"`},
		},
		{
			name:     "no headers at all is not a LiteLLM proxy, so no warning",
			cost:     CallCost{},
			wantWarn: false,
			contains: []string{"response-cost=absent", "key-spend=absent", "call-id=absent"},
		},
		{
			name:     "a call id without a price is LiteLLM failing to price",
			cost:     CallCost{CallID: "abc"},
			wantWarn: true,
			contains: []string{"unpriced call", "call-id=abc"},
		},
		{
			name:     "zero cost after real work is suspicious",
			cost:     CallCost{NanoUSD: n(0), ZeroWithTokens: true, PromptTokens: 1200, CompletionTokens: 300},
			wantWarn: true,
			contains: []string{"zero cost", "1500 tokens"},
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			line, warn := tc.cost.LogLine()
			if warn != tc.wantWarn {
				t.Errorf("warn = %v, want %v (line: %s)", warn, tc.wantWarn, line)
			}
			for _, want := range tc.contains {
				if !strings.Contains(line, want) {
					t.Errorf("line %q does not contain %q", line, want)
				}
			}
		})
	}
}

// Integer rounding, half up. Through float64 a half tie rounded either way
// depending on its binary value: 4_500_000 nano printed 0.004, 3_500_000
// printed 0.004 too.
func TestFormatUSD3(t *testing.T) {
	for nano, want := range map[int64]string{
		499_999:        "0.000",
		3_500_000:      "0.004",
		4_500_000:      "0.005",
		12_345_500_000: "12.346",
	} {
		if got := FormatUSD3(nano); got != want {
			t.Errorf("FormatUSD3(%d) = %q, want %q", nano, got, want)
		}
	}
}

func TestCostFrom(t *testing.T) {
	n := func(v int64) *int64 { return &v }

	// Unpriced is the zero value, so a forgotten fill reads as unknown rather
	// than free. Cost fails open: the review proceeds with a NULL cost.
	t.Run("unpriced leaves the cost nil", func(t *testing.T) {
		got := CostFrom(&llmwire.ChatResponse{
			Usage: llmwire.Usage{Cost: llmwire.Cost{NanoUSD: 1234, Provenance: llmwire.Unpriced}},
		})
		if got.Priced() {
			t.Error("Unpriced must not report a cost, even with a non-zero figure")
		}
		if got.NanoUSD != nil {
			t.Errorf("NanoUSD = %v, want nil", got.NanoUSD)
		}
	})

	t.Run("zero cost with tokens is flagged", func(t *testing.T) {
		got := CostFrom(&llmwire.ChatResponse{
			Usage: llmwire.Usage{
				Input:  llmwire.InputTokens{Total: n(500)},
				Output: llmwire.OutputTokens{Total: n(20)},
				Cost:   llmwire.Cost{NanoUSD: 0, Provenance: llmwire.Reported},
			},
		})
		if !got.Priced() {
			t.Fatal("a reported zero is still priced")
		}
		if !got.ZeroWithTokens {
			t.Error("zero cost with tokens consumed should be flagged")
		}
	})
}
