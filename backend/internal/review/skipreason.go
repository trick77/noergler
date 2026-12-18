package review

// SkipReason names a pre-flight exit: a decision the pipeline made before the
// gateway was ever called. inference.Outcome covers what happens after, and
// the two never overlap.
//
// These exist so the dashboard can group skips. The strings are stored in
// review_attempts.reason and are read by operators, so they are stable: adding
// one is free, renaming one silently rewrites history.
//
// Deliberately coarse. The log line still carries the specifics (which author,
// which keyword, how many tokens); this is the bucket that line falls in, and
// a reason per call site would make the grouping useless.
type SkipReason string

// The pre-flight exits, in the order prepare reaches them.
//
// SkipNone is the zero value: the exit was not a skip but a hard failure (an
// unparseable payload, a diff that would not fetch), and no "skipped" row is
// written for it (a diff fetch failure writes an "error" one). Every other value is a decision the pipeline made before
// the gateway was called, stored in review_attempts.reason and grouped on,
// so renaming one silently rewrites history.
const (
	SkipNone             SkipReason = ""
	SkipNotAutoAuthor    SkipReason = "not_auto_review_author"
	SkipIgnoredAuthor    SkipReason = "ignored_author"
	SkipIgnoredPR        SkipReason = "pr_ignored"
	SkipStoppedPR        SkipReason = "pr_stopped"
	SkipRateLimitIgnored SkipReason = "pr_rate_limited"
	SkipBranchOptOut     SkipReason = "branch_opt_out"
	SkipNoAgentsMD       SkipReason = "agents_md_missing"
	SkipAgentsMDTooLarge SkipReason = "agents_md_too_large"
	SkipCostCap          SkipReason = "pr_cost_cap"
	SkipNoReviewable     SkipReason = "no_reviewable_files"
	SkipEmptyDiff        SkipReason = "empty_diff"
	SkipHeadUnchanged    SkipReason = "head_unchanged"
	// SkipPRDiffUnchanged: a push lost its incremental diff (rewritten
	// history, a merge in the range, an empty range) yet the whole PR's
	// diff is the one last reviewed.
	SkipPRDiffUnchanged SkipReason = "pr_diff_unchanged"
	SkipDiffTooLarge    SkipReason = "diff_too_large"
	// SkipRepoNotClaimed: the team gave the repo up while the review was
	// queued or in inference. The late one carries the call it paid for.
	SkipRepoNotClaimed SkipReason = "repo_not_claimed"
)

// Label is the reason as a dashboard prints it. Unknown values print
// themselves, so a row written by a newer binary is never blank.
func (s SkipReason) Label() string {
	switch s {
	case SkipNotAutoAuthor:
		return "Author not in auto-review authors"
	case SkipIgnoredAuthor:
		return "Ignored author"
	case SkipIgnoredPR:
		return "PR ignored (summary comment removed)"
	case SkipStoppedPR:
		return "Reviews stopped by command"
	case SkipRateLimitIgnored:
		return "PR ignored: too large for the AI model"
	case SkipBranchOptOut:
		return "Branch opt-out keyword"
	case SkipNoAgentsMD:
		return "AGENTS.md missing"
	case SkipAgentsMDTooLarge:
		return "AGENTS.md over the token cap"
	case SkipCostCap:
		return "PR cost cap reached"
	case SkipNoReviewable:
		return "No reviewable files"
	case SkipEmptyDiff:
		return "Empty diff"
	case SkipHeadUnchanged:
		return "HEAD unchanged since last review"
	case SkipPRDiffUnchanged:
		return "PR diff unchanged since last review"
	case SkipDiffTooLarge:
		return "Diff too large"
	case SkipRepoNotClaimed:
		return "Repo no longer claimed by the team"
	}
	return string(s)
}
