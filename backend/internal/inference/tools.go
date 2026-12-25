package inference

import "context"

// MentionTool is a function the model may call while answering a mention or
// reviewing a PR. The tools are the caller's; inference only runs the loop.
//
// Run answers one call from the model's raw JSON arguments. It must return
// only what a commenter may read: an explicit allowlist, never a secret or a
// disable reason (what is allowed is the caller's decision, see INVARIANTS).
// Without Worker it must never call Bitbucket: it runs off the review worker.
type MentionTool struct {
	Name        string
	Description string
	// Parameters is the JSON schema of the arguments; nil takes none.
	Parameters map[string]any
	Run        func(ctx context.Context, arguments string) string
	// Worker: Run calls Bitbucket, so it must run on the review worker: the
	// loop hands such a call back as pending instead of running it.
	Worker bool
}

// Loop limits. A tool round is not a retry: each sends what the last one
// asked for. The caps bound the cost a question can run up: MiMo answered
// one round with 38 parallel calls and was cut off mid-JSON.
const (
	MaxToolRounds       = 3
	MaxToolCallsPerTurn = 4
)

// ToolHeadroomTokens is what a tool loop may add to the prompt: the tool
// schemas, the assistant's calls and the JSON results, a few hundred tokens
// a round. A prompt without this much room under the fit ceiling is
// answered in one plain call, rather than refused mid-loop as too large.
const ToolHeadroomTokens = 4_000

// ContextToolHeadroomTokens is ToolHeadroomTokens for a loop that may read
// repository code: 12 results (MaxToolRounds x MaxToolCallsPerTurn) of at
// most 2500 tokens, plus 4000 for the calls, the schemas and error results.
const ContextToolHeadroomTokens = 34_000

// toolCapResult is what a call past MaxToolCallsPerTurn gets: every call id
// needs a tool message, or the next request is refused.
const toolCapResult = `{"error": "too many tool calls in one turn; answer with what you have"}`

// mentionWithTools is Mention's loop, every tool run in place.
func (c *Client) mentionWithTools(ctx context.Context, l *ToolLoop) MentionResult {
	l.run(ctx)
	return l.MentionResult()
}

// SumCosts is the cost of a sequence of calls as one figure. Unpriced if any
// call was: a partial sum would undercount and read as priced. The key spend
// is a gauge, so the last reading stands; the split is never summed.
//
// Answered as soon as one call was: the sum was billed. What describes one
// call (model, usage lanes, timing) stays empty: record the rounds.
func SumCosts(rounds []CallCost) CallCost {
	switch len(rounds) {
	case 0:
		return CallCost{}
	case 1:
		return rounds[0]
	}
	last := rounds[len(rounds)-1]
	out := CallCost{
		KeySpendNanoUSD: last.KeySpendNanoUSD,
		CallID:          last.CallID,
		GatewayVersion:  last.GatewayVersion,
	}
	var total int64
	priced := true
	for _, r := range rounds {
		out.PromptTokens += r.PromptTokens
		out.CachedTokens += r.CachedTokens
		out.CompletionTokens += r.CompletionTokens
		out.ZeroWithTokens = out.ZeroWithTokens || r.ZeroWithTokens
		out.Answered = out.Answered || r.Answered
		if r.NanoUSD == nil {
			priced = false
			continue
		}
		total += *r.NanoUSD
	}
	if priced {
		out.NanoUSD = &total
	}
	return out
}
