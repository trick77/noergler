/** SKIPS are the fourteen pre-flight exits, as review.SkipReason codes, in
 *  the order prepare reaches them. The label is the reason catalog's; the why
 *  is faq.skipWhy. Its own module, not FaqPage's: the handbook generator
 *  reads it too, and a component file exporting a constant breaks fast
 *  refresh. */
export const SKIPS = [
  "agents_md_missing",
  "agents_md_too_large",
  "not_auto_review_author",
  "ignored_author",
  "branch_opt_out",
  "pr_ignored",
  "pr_stopped",
  "pr_rate_limited",
  "pr_cost_cap",
  "no_reviewable_files",
  "empty_diff",
  "head_unchanged",
  "pr_diff_unchanged",
  "diff_too_large",
] as const;

export type Skip = (typeof SKIPS)[number];
