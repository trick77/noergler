package inference

import (
	"log/slog"
	"maps"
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
		wantMsg  string
		want     map[string]any
	}{
		{
			name:    "priced call is informational",
			cost:    CallCost{NanoUSD: n(12_300_000), KeySpendNanoUSD: n(5_000_000_000), CallID: "abc"},
			wantMsg: "LLM cost headers",
			want:    map[string]any{"cost_usd": "0.012", "key_spend_usd": "5.000", "call_id": "abc"},
		},
		{
			name:    "a forged version cannot add fields",
			cost:    CallCost{NanoUSD: n(1), CallID: "abc", GatewayVersion: "1 call-id=forged"},
			wantMsg: "LLM cost headers",
			want: map[string]any{"cost_usd": "0.000", "key_spend_usd": "absent", "call_id": "abc",
				"litellm_version": "1 call-id=forged"},
		},
		{
			name:    "no headers at all is not a LiteLLM proxy, so no warning",
			cost:    CallCost{},
			wantMsg: "LLM cost headers",
			want:    map[string]any{"cost_usd": "absent", "key_spend_usd": "absent", "call_id": "absent"},
		},
		{
			name: "the split keeps six decimals and the adjustments as sent",
			cost: CallCost{NanoUSD: n(12_300_000), CallID: "abc", Split: llmwire.GatewayCost{
				InputNanoUSD: n(1_234_567), CacheReadNanoUSD: n(100_000), DiscountAmount: "0.1", Original: "0.0133"}},
			wantMsg: "LLM cost headers",
			want: map[string]any{"cost_usd": "0.012", "key_spend_usd": "absent", "call_id": "abc",
				"input_usd": "0.001235", "cache_read_usd": "0.000100", "cache_write_usd": "absent",
				"output_usd": "absent", "reasoning_in_output_usd": "absent", "tool_usage_usd": "absent",
				"discount": "0.1", "margin": "", "margin_percent": "", "original": "0.0133"},
		},
		{
			name:     "a call id without a price is LiteLLM failing to price",
			cost:     CallCost{CallID: "abc"},
			wantWarn: true,
			wantMsg:  "LLM cost headers: unpriced call",
			want:     map[string]any{"cost_usd": "absent", "key_spend_usd": "absent", "call_id": "abc"},
		},
		{
			name:     "zero cost after real work is suspicious",
			cost:     CallCost{NanoUSD: n(0), ZeroWithTokens: true, PromptTokens: 1200, CompletionTokens: 300},
			wantWarn: true,
			wantMsg:  "LLM cost headers: gateway reported zero cost for a call that consumed tokens, recorded as 0.00",
			want: map[string]any{"cost_usd": "0.000", "key_spend_usd": "absent", "call_id": "absent",
				"tokens": int64(1500)},
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			msg, args, warn := tc.cost.LogLine()
			if warn != tc.wantWarn || msg != tc.wantMsg {
				t.Errorf("got %q (warn %v), want %q (warn %v)", msg, warn, tc.wantMsg, tc.wantWarn)
			}
			got := map[string]any{}
			rec := slog.Record{}
			rec.Add(args...)
			rec.Attrs(func(a slog.Attr) bool { got[a.Key] = a.Value.Any(); return true })
			if !maps.Equal(got, tc.want) {
				t.Errorf("pairs = %v, want %v", got, tc.want)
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
