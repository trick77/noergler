package store

import (
	"context"
	"fmt"
	"strconv"
	"strings"

	"github.com/jackc/pgx/v5"
)

// Call kinds. A review call hangs off its attempt; a reply or a question
// writes none, and its row is the ledger.
const (
	CallReview   = "review"
	CallReply    = "reply"
	CallQuestion = "question"
	// CallFix is the call that writes the change a PR author asked for on
	// a finding's thread; the reply call that read the request is CallReply.
	CallFix = "fix"
)

// insertLLMCall writes one review call for an attempt that is already
// committed, as a write of its own. round is the call's 1-based place in the
// attempt.
func (s *Store) insertLLMCall(ctx context.Context, attemptID int64, a Attempt, round int, c LLMCall) error {
	return s.writeCall(ctx, &attemptID, a.TeamSlug, a.Key, CallReview, nil, round, c)
}

// InsertCommentCall records a reply's, a question's or a fix's gateway call,
// the only record of it: the PR's cost counts it. commentID is the comment
// answered.
func (s *Store) InsertCommentCall(ctx context.Context, team string, k PRKey, kind string, commentID int64, c LLMCall) error {
	if kind != CallReply && kind != CallQuestion && kind != CallFix {
		return fmt.Errorf("comment call kind %q", kind)
	}
	return s.writeCall(ctx, nil, team, k, kind, &commentID, 1, c)
}

// writeCall is the one INSERT. The strings are the gateway's own (header
// values, the response's model, llmwire's warning text), so they are made
// storable first: Postgres refuses invalid UTF-8 and NUL bytes, and a
// refused row would lose the whole call. round stays out of callColumns:
// almanach_calls has no such column.
func (s *Store) writeCall(ctx context.Context, attemptID *int64, team string, k PRKey, kind string, commentID *int64, round int, c LLMCall) error {
	args := append([]any{attemptID, team, k.Project, k.Repo, k.PRID, kind, commentID, round}, callArgs(c)...)
	_, err := s.pool.Exec(ctx, `
		INSERT INTO llm_calls (attempt_id, team_slug, project_key, repo_slug, pr_id, kind, comment_id, round, `+callColumns+`)
		VALUES (`+placeholders(len(args))+`)`, args...)
	return err
}

// The gateway's columns, shared by llm_calls and almanach_calls: one list
// for the INSERT, one for the SELECT, one set of arguments and one of scan
// targets, so the next lane is added in one place. callArgs and callScan
// follow callColumns' order exactly.
const callColumns = `profile, model, deployment, reasoning_sent, finish_reason, call_id, litellm_version,
		     input_tokens, input_uncached_tokens, cache_read_tokens, cache_write_tokens,
		     output_tokens, reasoning_tokens,
		     cost_nano_usd, cost_input_nano_usd, cost_cache_read_nano_usd, cost_cache_write_nano_usd,
		     cost_output_nano_usd, cost_reasoning_nano_usd, cost_tool_usage_nano_usd,
		     key_spend_nano_usd, headers_ms, total_ms, warnings`

// callSelect reads callColumns back, the strings COALESCEd for a scan into
// LLMCall. p is the table alias. llm_calls.profile is NOT NULL; a table
// where it is not (almanach_calls, on a LEFT JOIN) reads
// COALESCE(p.profile, ”) and then callSelectTail.
func callSelect(p string) string {
	return p + `.profile, ` + callSelectTail(p)
}

func callSelectTail(p string) string {
	return `COALESCE(` + p + `.model, ''), COALESCE(` + p + `.deployment, ''), COALESCE(` + p + `.reasoning_sent, ''),
		       COALESCE(` + p + `.finish_reason, ''), COALESCE(` + p + `.call_id, ''), COALESCE(` + p + `.litellm_version, ''),
		       ` + p + `.input_tokens, ` + p + `.input_uncached_tokens, ` + p + `.cache_read_tokens, ` + p + `.cache_write_tokens,
		       ` + p + `.output_tokens, ` + p + `.reasoning_tokens,
		       ` + p + `.cost_nano_usd, ` + p + `.cost_input_nano_usd, ` + p + `.cost_cache_read_nano_usd, ` + p + `.cost_cache_write_nano_usd,
		       ` + p + `.cost_output_nano_usd, ` + p + `.cost_reasoning_nano_usd, ` + p + `.cost_tool_usage_nano_usd,
		       ` + p + `.key_spend_nano_usd, ` + p + `.headers_ms, ` + p + `.total_ms, ` + p + `.warnings`
}

// callArgs is one call's values for callColumns. The strings are the
// gateway's own (header values, the response's model, llmwire's warning
// text), so they are made storable first: Postgres refuses invalid UTF-8
// and NUL bytes, and a refused row would lose the whole call. An empty
// string but the profile is NULL.
func callArgs(c LLMCall) []any {
	warnings := make([]string, 0, len(c.Warnings))
	for _, w := range c.Warnings {
		warnings = append(warnings, storable(w))
	}
	return []any{
		storable(c.Profile), nullIfEmpty(c.Model), nullIfEmpty(c.Deployment), nullIfEmpty(c.ReasoningSent),
		nullIfEmpty(c.FinishReason), nullIfEmpty(c.CallID), nullIfEmpty(c.GatewayVer),
		c.InputTokens, c.InputUncachedTokens, c.CacheReadTokens, c.CacheWriteTokens,
		c.OutputTokens, c.ReasoningTokens,
		c.CostNanoUSD, c.CostInputNanoUSD, c.CostCacheReadNanoUSD, c.CostCacheWriteNanoUSD,
		c.CostOutputNanoUSD, c.CostReasoningNanoUSD, c.CostToolUsageNanoUSD,
		c.KeySpendNanoUSD, c.HeadersMS, c.TotalMS, warnings,
	}
}

// callScan is the scan targets for callSelect.
func callScan(c *LLMCall) []any {
	return []any{
		&c.Profile, &c.Model, &c.Deployment, &c.ReasoningSent, &c.FinishReason, &c.CallID, &c.GatewayVer,
		&c.InputTokens, &c.InputUncachedTokens, &c.CacheReadTokens, &c.CacheWriteTokens,
		&c.OutputTokens, &c.ReasoningTokens,
		&c.CostNanoUSD, &c.CostInputNanoUSD, &c.CostCacheReadNanoUSD, &c.CostCacheWriteNanoUSD,
		&c.CostOutputNanoUSD, &c.CostReasoningNanoUSD, &c.CostToolUsageNanoUSD,
		&c.KeySpendNanoUSD, &c.HeadersMS, &c.TotalMS, &c.Warnings,
	}
}

// placeholders is "$1, $2, ..., $n".
func placeholders(n int) string {
	var b strings.Builder
	for i := 1; i <= n; i++ {
		if i > 1 {
			b.WriteString(", ")
		}
		b.WriteString("$")
		b.WriteString(strconv.Itoa(i))
	}
	return b.String()
}

func nullIfEmpty(s string) any {
	if s == "" {
		return nil
	}
	return storable(s)
}

// storable is s as Postgres TEXT accepts it: invalid UTF-8 replaced, NUL
// bytes dropped.
func storable(s string) string {
	return strings.ReplaceAll(strings.ToValidUTF8(s, "�"), "\x00", "")
}

// AttemptCalls reads the gateway calls recorded under an attempt, in round
// order. Empty when there is no row: the gateway never answered (a
// pre-flight skip, a timeout, a pre-flight too-large), or its call write was
// refused, which was logged at the time. The page says "no call recorded",
// never "no call made".
func (s *Store) AttemptCalls(ctx context.Context, attemptID int64) ([]LLMCall, error) {
	return queryAll(ctx, s.pool, `SELECT `+callSelect("c")+`
		  FROM llm_calls c WHERE c.attempt_id = $1 ORDER BY c.round`, []any{attemptID},
		func(row pgx.CollectableRow, c *LLMCall) error {
			return row.Scan(callScan(c)...)
		})
}

// commentCallsLimit bounds the run page's list; the PR's cost counts them
// all either way.
const commentCallsLimit = 200

// PRCommentCalls lists the PR's reply and question calls, newest first, from
// its current incarnation (the PR row's created_at, as prCostSQL counts).
// more is true when the list was cut.
func (s *Store) PRCommentCalls(ctx context.Context, k PRKey) (calls []CommentCall, more bool, err error) {
	calls, err = queryAll(ctx, s.pool, `
		SELECT c.kind, c.comment_id, COALESCE(c.model, c.profile), c.cost_nano_usd, c.created_at
		  FROM llm_calls c
		  JOIN pull_requests p
		    ON p.project_key = c.project_key AND p.repo_slug = c.repo_slug AND p.pr_id = c.pr_id
		 WHERE c.project_key = $1 AND c.repo_slug = $2 AND c.pr_id = $3
		   AND c.attempt_id IS NULL AND c.created_at >= p.created_at
		 ORDER BY c.created_at DESC, c.id DESC
		 LIMIT $4`, []any{k.Project, k.Repo, k.PRID, commentCallsLimit + 1},
		func(row pgx.CollectableRow, c *CommentCall) error {
			return row.Scan(&c.Kind, &c.CommentID, &c.Model, &c.CostNanoUSD, &c.CreatedAt)
		})
	if err != nil {
		return nil, false, err
	}
	if len(calls) > commentCallsLimit {
		return calls[:commentCallsLimit], true, nil
	}
	return calls, false, nil
}
