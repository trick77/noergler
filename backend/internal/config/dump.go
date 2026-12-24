package config

import (
	"fmt"
	"log/slog"
	"maps"
	"regexp"
	"slices"
	"strconv"
	"strings"
)

// Dump logs the effective configuration, one line per section, secrets
// masked as ***. Section names are fixed so runbooks and log searches still
// match. The fields go in the group "config" (labels config_url, …), rendered
// as text: context_window is a number elsewhere and may be words here.
//
// Two fields deliberately do not render their raw value, because 0 means the
// opposite of what it reads as: context_window is 0 "from gateway" (the limit
// comes from max_input_tokens at team startup, and the resolved value never
// appeared in this dump at all), and max_diff_bytes is 0 "unlimited" (a cap of
// zero would refuse every diff, which is what the field used to mean).
func Dump(app *App, log *slog.Logger) {
	section(log, "config.bitbucket", kv{"base_url", app.Bitbucket.BaseURL}, kv{"token", mask}, kv{"username", app.Bitbucket.Username},
		kv{"max_diff_bytes", byteCap(app.Bitbucket.MaxDiffBytes)}, kv{"max_file_bytes", app.Bitbucket.MaxFileBytes},
		kv{"display_name_pattern", patternOrOff(app.Bitbucket.DisplayNamePattern)})
	llmSection(log, "config.llm", app.LLM)
	reviewSection(log, "config.review", app.Review)
	section(log, "config.review.instance_only", kv{"ignore_author_globs", app.IgnoreAuthorGlobs},
		kv{"ignore_source_branch_prefixes", app.IgnoreSourceBranchPrefixes},
		kv{"create_tasks", app.CreateTasks})
	jiraSection(log, "config.jira", app.Jira)
	section(log, "config.server", kv{"host", app.Server.Host}, kv{"port", app.Server.Port}, kv{"public_url", app.Server.PublicURL})
	section(log, "config.database", kv{"url", mask})
	section(log, "config.secrets", kv{"key", mask})
	section(log, "config.trust", kv{"headroom_tokens", app.Trust.HeadroomTokens}, kv{"threshold", app.Trust.Threshold}, kv{"tail", app.Trust.Tail})
	section(log, "config.queue", kv{"inference_concurrency", app.Queue.InferenceConcurrency},
		kv{"inference_concurrency_per_team", app.Queue.InferenceConcurrencyPerTeam},
		kv{"inference_call_timeout", app.Queue.InferenceCallTimeout})
	section(log, "config.almanach", kv{"note_max_chars", app.AlmanachLimits.NoteMaxChars})
	section(log, "config.teams", kv{"path", app.TeamsConfigPath})
	for _, slug := range app.Order {
		team := app.Teams[slug]
		log := log.With("team", slug)
		scopes := make([]string, len(team.Projects))
		for i, p := range team.Projects {
			scopes[i] = p.String()
		}
		section(log, "config.teams."+slug, kv{"name", team.Name}, kv{"webhook_secret", mask}, kv{"projects", scopes})
		llmSection(log, "config.teams."+slug+".llm", team.LLM)
		reviewSection(log, "config.teams."+slug+".review", team.Review)
		jiraSection(log, "config.teams."+slug+".jira", team.Jira)
		forwarderSection(log, "config.teams."+slug+".riptide", team.Riptide)
		forwarderSection(log, "config.teams."+slug+".almanach", team.Almanach)
	}
	for _, slug := range slices.Sorted(maps.Keys(app.Disabled)) {
		log.Error("team config DISABLED", "section", "config.teams."+slug, "team", slug, "reason", app.Disabled[slug])
	}
}

const mask = "***"

type kv struct {
	k string
	v any
}

func section(log *slog.Logger, label string, fields ...kv) {
	attrs := make([]any, len(fields))
	for i, f := range fields {
		attrs[i] = slog.String(f.k, render(f.v))
	}
	log.Info("effective config", "section", label, slog.Group("config", attrs...))
}

func render(v any) string {
	switch x := v.(type) {
	case []string:
		return QuotedList(x)
	case bool:
		if x {
			return "True"
		}
		return "False"
	case float64:
		// The dump format keeps the decimal point: 5.0, not 5.
		// FormatFloat with -1 drops it, so add it back for whole numbers.
		s := strconv.FormatFloat(x, 'f', -1, 64)
		if !strings.ContainsAny(s, ".eE") {
			s += ".0"
		}
		return s
	default:
		return fmt.Sprint(v)
	}
}

// QuotedList renders a list of strings as ['a', 'b'], single-quoted, [] when
// empty: the shape the log searches (teams_ready among them) match on.
func QuotedList(items []string) string {
	quoted := make([]string, len(items))
	for i, s := range items {
		quoted[i] = "'" + s + "'"
	}
	return "[" + strings.Join(quoted, ", ") + "]"
}

// contextWindow renders the configured window. 0 is not a window: it means
// the limit comes from the gateway's max_input_tokens, resolved per team at
// startup and logged there.
func contextWindow(n int) string {
	if n == 0 {
		return "from gateway"
	}
	return fmt.Sprint(n)
}

// reasoningEffort renders a level. Empty is not "no reasoning": the model's
// balanced level applies, resolved per team at startup and shown in its
// model label.
func reasoningEffort(s string) string {
	if s == "" {
		return "model balanced"
	}
	return s
}

// byteCap renders a byte cap. 0 is not a cap of zero, which would refuse every
// body; it means no cap at all, which is the diff default.
func byteCap(n int) string {
	if n <= 0 {
		return "unlimited"
	}
	return fmt.Sprint(n)
}

// patternOrOff is the pattern as configured, or "off" when names are off.
func patternOrOff(re *regexp.Regexp) string {
	if re == nil {
		return "off"
	}
	return re.String()
}

func llmSection(log *slog.Logger, label string, l LLM) {
	section(log, label,
		kv{"model", l.Model}, kv{"api_key", mask}, kv{"base_url", l.BaseURL},
		kv{"gateway_models", l.GatewayModels}, kv{"reasoning_effort", reasoningEffort(l.ReasoningEffort)},
		kv{"context_window", contextWindow(l.ContextWindow)})
}

func reviewSection(log *slog.Logger, label string, r Review) {
	section(log, label,
		kv{"auto_review_authors", r.AutoReviewAuthors}, kv{"ignore_authors", r.IgnoreAuthors},
		kv{"exclude_repos", r.ExcludeRepos},
		kv{"exclude_source_branches", r.ExcludeSourceBranches}, kv{"exclude_target_branches", r.ExcludeTargetBranches},
		kv{"max_comments", r.MaxComments},
		kv{"max_file_lines", r.MaxFileLines}, kv{"diff_extra_lines_before", r.DiffExtraLinesBefore},
		kv{"diff_extra_lines_after", r.DiffExtraLinesAfter},
		kv{"diff_max_extra_lines_dynamic_context", r.DiffMaxExtraLinesDynamicContext},
		kv{"diff_allow_dynamic_context", r.DiffAllowDynamicContext},
		kv{"ticket_compliance_check", r.TicketComplianceCheck}, kv{"require_agents_md", r.RequireAgentsMD},
		kv{"agents_md_warn_tokens", r.AgentsMDWarnTokens}, kv{"agents_md_max_tokens", r.AgentsMDMaxTokens},
		kv{"agents_md_custom_link", r.AgentsMDCustomLink}, kv{"opt_out_branch_keyword", r.OptOutBranchKeyword},
		kv{"max_pr_cost_usd", r.MaxPRCostUSD}, kv{"language", string(r.Language)},
		kv{"dispute_signal_window_days", r.DisputeSignalWindowDays},
		kv{"dispute_signal_threshold", r.DisputeSignalThreshold})
}

// forwarderSection is one forwarder's lines, or "disabled" when the team has
// none.
func forwarderSection(log *slog.Logger, label string, f *Forwarder) {
	if f == nil {
		log.Info("config section disabled", "section", label)
		return
	}
	section(log, label, kv{"url", f.URL}, kv{"token", mask})
}

func jiraSection(log *slog.Logger, label string, j Jira) {
	section(log, label, kv{"url", j.URL}, kv{"token", mask}, kv{"acceptance_criteria_prefixes", j.AcceptanceCriteriaPrefixes})
}
