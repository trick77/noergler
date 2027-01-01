// The dashboard's wire types. They mirror the structs in
// backend/internal/api/dashboard.go; a field that is nullable there is
// `| null` here, never optional, so a missing value has to be handled rather
// than silently read as undefined.

export interface LiveItem {
  tag: string;
  /** The slug: what the logs and the webhook path use, and what the page
   *  keys off. team_name is what it prints. */
  team: string;
  team_name: string;
  kind?: string;
  since: string;
  waited_ms?: number;
}

/** ready | no_repos | disabled. A team can be enabled and still own no
 *  repositories, which is neither of the other two. */
export type TeamState = "ready" | "no_repos" | "disabled";

export interface LiveTeam {
  slug: string;
  /** Display name from teams.yaml, defaulted to the slug by the server. */
  name: string;
  prs: number;
  /** The last success. */
  last_reviewed: string | null;
  /** The last run of any outcome. Never null: live lists only teams that
   *  have run. */
  last_run: string;
  last_outcome: string;
  last_reason?: string;
  last_reason_label?: string;
}

/** LiveSlot is a gateway call holding a pool slot right now. */
export interface LiveSlot {
  /** The slot's index in the pool, the same for as long as the call runs. */
  slot: number;
  tag: string;
  team: string;
  team_name: string;
  /** "inference", or "almanach note" for the note after a review. */
  kind: string;
  /** When it got the slot, not when its PR was picked up. */
  since: string;
}

export interface Live {
  pool_capacity: number;
  pool_per_team: number;
  /** Calls in a slot and calls still waiting for one. */
  staged: number;
  depth: number;
  /** The busy slots; absent from an older server. */
  slots?: LiveSlot[];
  running: LiveItem[];
  waiting: LiveItem[];
  teams: LiveTeam[];
  /** The instance's Bitbucket base, for linking a PR tag. Empty when
   *  BITBUCKET_URL is unset; the page then shows the tag as plain text. */
  bitbucket_url: string;
}

export interface Run {
  /** The attempt id for a review; for another act its own row's id,
   *  unique within that act only. */
  id: number;
  /** What the row is: review, engagement, fix or (a SNAPSHOT) task.
   *  Absent from an older server: a review. */
  act?: string;
  /** An engagement's trigger (mention, reply), a fix's source (finding,
   *  answer, conflict). */
  detail?: string;
  /** A committed fix's commit. */
  commit?: string;
  /** An engagement with a call the gateway did not price: cost_usd is
   *  null then, never the priced part alone. */
  unpriced?: boolean;
  tag: string;
  team: string;
  team_name: string;
  kind: string;
  outcome: string;
  reason?: string;
  reason_label?: string;
  elapsed_ms: number | null;
  findings: number | null;
  /** The run's blocking tasks, never among its findings. Absent from an
   *  older server. */
  tasks?: number | null;
  // A decimal STRING, or null for an unpriced run. Never a number: an
  // unpriced run is not a free one, and a float would round the money.
  cost_usd: string | null;
  created_at: string;
}

export interface Runs {
  runs: Run[];
  /** As on Live: this page polls its own endpoint, so it cannot read the
   *  Bitbucket base off the live response. */
  bitbucket_url: string;
}

export interface Totals {
  runs: number;
  prompt_tokens: number;
  cached_tokens: number;
  completion_tokens: number;
  findings_posted: number;
  cost_usd: string | null;
  unpriced_runs: number;
  /** Lines reviewed: what the prompts carried, each line once per PR. */
  lines_added: number;
  lines_removed: number;
  /** Runs from before the figure existed: they add no lines. */
  lines_uncounted_runs: number;
}

/** A team's fix requests: the PR author asked noergler to apply a finding.
 *  outcomes say why the ones not committed did not land. */
export interface Fixes {
  requested: number;
  committed: number;
  outcomes: { outcome: string; count: number }[];
}

/** One team's acts of one kind on one day. The server's kinds:
 *  finding, task, fix_committed, fix_other, engagement. */
export interface ActivityDay {
  day: string;
  team: string;
  kind: string;
  count: number;
}

/** How many findings of one team, severity and confidence band ended in
 *  one outcome on PRs merged in the window. Bands: "95+", "90-94", "<90",
 *  "unknown"; outcomes: applied, fixed, disputed, closed, open. */
export interface FindingOutcome {
  team: string;
  severity: string;
  confidence_band: string;
  outcome: string;
  count: number;
}

export interface Metrics {
  since: string;
  /** Exclusive end of the window. */
  until: string;
  /** "month" for the current calendar month, "rolling" for a ?days= window. */
  window: string;
  /** Where daily and daily_attempts start: six days before since, so the
   *  7-day trend has a full week behind the window's first day. */
  lead_since: string;
  totals: Totals;
  /** Distinct PRs, not runs: reviewed got an LLM review back, seen is every
   *  PR touched in the window, skipped and failed included. */
  prs: { reviewed: number; seen: number };
  by_team: (Totals & {
    team: string;
    team_name: string;
    fixes: Fixes;
    /** Blocking tasks, a review's or SNAPSHOT, never among
     *  findings_posted. */
    tasks: number;
    /** Comments that tagged noergler or replied to it; a fix request is
     *  not one. */
    engagements: number;
  })[];
  daily: {
    day: string;
    team: string;
    runs: number;
    findings_posted: number;
    cost_usd: string | null;
    unpriced_runs: number;
    /** Lines reviewed that day, added plus removed. */
    lines: number;
  }[];
  daily_attempts: { day: string; outcome: string; count: number }[];
  /** noergler's acts per day, team and kind, each act under one kind;
   *  days, teams and kinds without one are absent. */
  activity_daily: ActivityDay[];
  /** What became of the findings of PRs merged in the window; absent from
   *  a server older than the field. */
  finding_outcomes?: FindingOutcome[];
  breakdown: {
    outcome: string;
    reason?: string;
    label?: string;
    count: number;
  }[];
  /** The window before this one, as long and cut at the same time of day,
   *  for the tiles' change. Null for the month window; absent from an
   *  older server. */
  previous?: {
    since: string;
    until: string;
    totals: Totals;
    prs: { reviewed: number; seen: number };
  } | null;
}

export interface Team {
  slug: string;
  name: string;
  enabled: boolean;
  state: TeamState;
  repos: number;
  prs: number;
  /** Last success, and last run of any outcome. */
  last_reviewed: string | null;
  last_run: string | null;
  claims: { project: string; repo?: string }[];
  /** COUNTS, not names: this route is unauthenticated and cross-team, and
   *  the author lists are Bitbucket usernames. */
  auto_review_authors: number;
  ignore_authors: number;
  exclude_repos: string[];
  /** Branch globs: a matching source or target branch is not auto-reviewed. */
  exclude_source_branches: string[];
  exclude_target_branches: string[];
  /** The file the team keeps its review rules under, AGENTS.md unless it
   *  chose another. Absent for a disabled team. */
  agents_md_name?: string;
  /** `<profile>-<effort>`, the label every run records. Absent for a
   *  disabled team: it has no started client. */
  model?: string;
  /** "team" when teams.yaml gives the team a model or effort other than the
   *  instance's. Absent with model. */
  model_source?: "team" | "default";
  /** Forwarding as of the last call (startup ping, then each rollup), never
   *  the URL. Absent for a disabled team. */
  riptide?: ForwardStatus;
  /** The Almanach note feed, the same fixed words as riptide: off without
   *  an almanach block, else as of the last call. Absent for a disabled
   *  team. */
  almanach?: ForwardStatus;
  /** Notes Almanach answered "ignored" in the last 7 days (repo not one of
   *  its source repositories): taken, so the feed reads ok, yet kept by
   *  neither side. Absent when none or the feed is off. */
  almanach_ignored_7d?: number;
  /** The Bitbucket and Jira accounts the team works with: the shared ones,
   *  or its own (pushed through the team API). A fixed status, never a
   *  reason. Null for a disabled team. */
  bitbucket_account: BitbucketAccount | null;
  jira_account: JiraAccount | null;
}

/** ForwardStatus is a forwarder's state (riptide, Almanach), the server's
 *  fixed words as of its last call: never a reason. */
export type ForwardStatus = "off" | "ok" | "failing" | "rejected";

/** AccountStatus is an own account's health; null on a shared one. */
export type AccountStatus =
  "ok" | "rejected" | "unreachable" | "undecryptable" | "username_mismatch";

export interface JiraAccount {
  source: "team" | "shared";
  status: AccountStatus | null;
  since: string | null;
}

export interface BitbucketAccount extends JiraAccount {
  /** The bot the team @mentions: its own, or the shared one. */
  username: string;
}

/** RunFacts is the review_runs row behind a successful attempt. */
export interface RunFacts {
  incremental: boolean;
  from_commit?: string;
  to_commit?: string;
  model: string;
  prompt_tokens: number;
  cached_tokens: number;
  completion_tokens: number;
  /** Inline comments only: a post is a finding or a task, never both. */
  findings_posted: number;
  /** Absent from an older server. */
  tasks_posted?: number;
  lines_added: number;
  lines_removed: number;
  files_changed: number;
}

/** RunDetail is GET prs/{token}/runs/{n}: one attempt of the PR and what was
 *  recorded about it. Full finding text (secret-like text withheld); money
 *  as decimal strings, null for unpriced or "the gateway did not send it",
 *  never a zero. */
export interface RunDetail {
  /** The run's number on its PR, 1 for the oldest. */
  n: number;
  tag: string;
  title: string;
  team: string;
  team_name: string;
  kind: string;
  outcome: string;
  reason?: string;
  reason_label?: string;
  elapsed_ms: number | null;
  created_at: string;
  cost_usd: string | null;
  run: RunFacts | null;
  /** The run's gateway rounds as one call: tokens, lanes and times summed,
   *  the rest the last round's. */
  call: RunCall | null;
  /** Each gateway round, in order: one for a review without tools. Absent
   *  from an older server. */
  calls?: RunCall[];
  findings: RunFinding[];
  fixed: RunFinding[];
  bitbucket_url: string;
  /** The review's pipeline record; null for a run from before it existed,
   *  or a skip. */
  detail: RunPipeline | null;
}

/** PRPage is GET prs/{token}: the PR, every run of it, every finding posted
 *  on it, the files its reviews saw and what it cost. */
export interface PRPage {
  tag: string;
  title: string;
  team: string;
  team_name: string;
  /** open | merged | declined */
  state: string;
  /** The cap's figure, never a sum of the rows. */
  cost_usd: string | null;
  cap_usd: string | null;
  /** The whole PR's reviewable diff; null when no run read it. */
  scope: { added: number; removed: number; files: number } | null;
  /** Tokens and wall clock over every run, the unlisted ones included. */
  prompt_tokens: number;
  cached_tokens: number;
  completion_tokens: number;
  elapsed_ms: number;
  /** The waits in the recorded stages of the runs listed. */
  wait_ms: number;
  /** Every run of the PR; runs lists the newest of them. */
  runs_total: number;
  /** Oldest first, numbered over the whole history. */
  runs: PRRun[];
  /** Older runs are not listed. */
  more_runs: boolean;
  findings: PRFinding[];
  files: PRFile[];
  /** The PR's reply and Q&A calls, newest first. They count toward cost_usd
   *  and the cap. */
  calls: CommentCall[];
  more_calls: boolean;
  /** The list could not be read: empty means unknown, not none. */
  calls_failed: boolean;
  bitbucket_url: string;
}

export interface PRRun {
  n: number;
  kind: string;
  outcome: string;
  reason?: string;
  reason_label?: string;
  elapsed_ms: number | null;
  created_at: string;
  cost_usd: string | null;
  run: RunFacts | null;
  /** Earlier findings this run retired. */
  fixed: number;
  /** The recorded stages in three parts; null without a record. */
  time: { work_ms: number; wait_ms: number; gateway_ms: number } | null;
}

/** PRFinding is a posted finding: headline only, the runs by number (null
 *  when that run is not in the history listed). */
export interface PRFinding {
  severity: string;
  file: string;
  line: number;
  headline: string;
  comment_id: number | null;
  replied: boolean;
  fixed: boolean;
  posted_in: number | null;
  fixed_in: number | null;
}

/** PRFile is a file any run's record lists, with how each run sent it. */
export interface PRFile {
  path: string;
  runs: { n: number; sent: string }[];
  findings: number;
}

/** RunPipeline is the review's own record of the run. */
export interface RunPipeline {
  /** The reviewed commit, for links into the code. */
  commit?: string;
  stages: { name: string; ms: number }[];
  prompt: {
    template: number;
    files: number;
    cumulative_diff: number;
    previously_posted: number;
    repo_instructions: number;
    ticket: number;
    pr_description: number;
    total: number;
    budget: number;
  };
  files: {
    path: string;
    sent: string;
    added: number;
    removed: number;
    tokens: number;
  }[];
  cross_file: string[];
  // found and tokens are the root file's; nested and left_out are absent
  // on runs from before they were recorded.
  agents_md: {
    found: boolean;
    tokens: number;
    warn_tokens: number;
    // The root file's name, the team's choice; absent on runs from before
    // it was recorded, which read AGENTS.md.
    name?: string;
    // The root file is there but blank: the review ran without its rules.
    empty?: boolean;
    nested?: { path: string; tokens: number }[];
    left_out?: {
      path: string;
      reason: "token_limit" | "oversize";
    }[];
    // Why the lookup below the root missed directories; absent when it
    // probed them all.
    incomplete?: "probe_cap" | "unreadable";
  };
  ticket?: string;
  parent_ticket?: string;
  previously_posted: { shown: number; total: number };
  decisions: {
    file: string;
    line: number;
    severity: string;
    headline: string;
    comment?: string;
    suggestion?: string;
    evidence?: string[];
    decision: string;
    reason?: string;
  }[];
  moved: { file: string; from: number; to: number }[];
  verdict?: { model: string; posted: string };
  /** Bugs in code the PR did not change: never posted, shown only here. */
  pre_existing: {
    file: string;
    line: number;
    headline: string;
    explanation: string;
    evidence?: string[];
  }[];
  /** Every ticket requirement the model listed: shown in the summary when
   *  drop is absent, else left out for that reason. Absent on records from
   *  before the check and on runs without a ticket check. */
  compliance?: {
    requirement: string;
    file?: string;
    quote?: string;
    drop?: string;
  }[];
  /** Requests per upstream, by name. */
  http: { upstream: string; calls: number }[];
  /** The repository reads the model asked for, in order. Absent when it
   *  asked for none, and on records from before the tools. */
  tool_calls?: {
    tool: string;
    /** The path (with its lines) or the search query. */
    target: string;
    outcome: "ok" | "truncated" | "shown" | "not_found" | "refused" | "error";
    /** The size of the result the model got. */
    tokens: number;
  }[];
  /** Why the review ran without the tools: the server's text. */
  tools_off?: string;
  /** The review's blocking rules and every claim the model made on one.
   *  Absent on records from before it was recorded. */
  blocking?: {
    /** The target branch the root rules were read from. */
    branch: string;
    root_read: "ok" | "missing" | "unreadable";
    /** dir and path only on a nested file's rule, read at the PR head. */
    rules: { id: string; text: string; dir?: string; path?: string }[];
    /** Marked rules past the cap, left plain guidelines. */
    over: number;
    /** null on a run the model never answered. */
    claims:
      | {
          file: string;
          line: number;
          /** The id as the model gave it. */
          rule: string;
          /** Absent for an id that names no rule. */
          rule_text?: string;
          severity: string;
          confidence?: number;
          outcome: string;
          posted: string;
        }[]
      | null;
  };
}

/** RunCall is what the AI Gateway reported about the call. Lanes at six
 *  decimals; output_tokens includes reasoning_tokens. */
export interface RunCall {
  profile: string;
  model?: string;
  deployment?: string;
  reasoning_sent?: string;
  finish_reason?: string;
  call_id?: string;
  litellm_version?: string;
  input_tokens: number | null;
  input_uncached_tokens: number | null;
  cache_read_tokens: number | null;
  cache_write_tokens: number | null;
  output_tokens: number | null;
  reasoning_tokens: number | null;
  cost_usd: string | null;
  cost_input_usd: string | null;
  cost_cache_read_usd: string | null;
  cost_cache_write_usd: string | null;
  cost_output_usd: string | null;
  cost_reasoning_usd: string | null;
  cost_tool_usage_usd: string | null;
  key_spend_usd: string | null;
  headers_ms: number | null;
  total_ms: number | null;
  warnings: string[];
}

export interface RunFinding {
  severity: string;
  confidence: number | null;
  file: string;
  line: number;
  headline: string;
  /** The comment as posted, the suggestion and the author's dispute. */
  comment: string;
  suggestion: string | null;
  dispute: string | null;
  comment_id: number | null;
  replied: boolean;
  fixed: boolean;
}

export interface CommentCall {
  /** reply | question | fix */
  kind: string;
  comment_id: number | null;
  model: string;
  cost_usd: string | null;
  created_at: string;
}

/** The eval runs (backend/internal/api/evals.go): shown, never started. */
export type EvalState = "current" | "other" | "not_recorded";
export type EvalKind =
  "seeded" | "blocking" | "incremental" | "visual" | "control" | "bait";

export interface EvalTally {
  cases: number;
  deviating: number;
  seeded: number;
  caught: number;
  extra: number;
  /** The extra findings on controls: a part of extra. */
  control_extra: number;
  controls: number;
  controls_clean: number;
  false_tasks: number;
  false_fixed: number;
  repeated: number;
  dropped: number;
  incomplete: number;
}

export interface EvalRun {
  id: string;
  origin: "shipped" | "instance";
  date: string;
  number: number;
  /** Null on a run made elsewhere: its file has the day alone. */
  kept_at: string | null;
  model: string;
  effort: string;
  /** Empty on a run that did not record it, as corpus and prompt are. */
  version: string;
  corpus: string;
  corpus_state: EvalState;
  prompt: string;
  prompt_state: EvalState;
  /** A whole run of exactly what this release ships. */
  on_release: boolean;
  /** Ran only some of its corpus' cases. */
  selection: boolean;
  draft: boolean;
  tools: boolean;
  seconds: number | null;
  cost_usd: string | null;
  cost_per_case_usd: string | null;
  /** Null on a run that recorded no tokens. */
  output_per_case: number | null;
  tally: EvalTally;
}

export interface Evals {
  corpus: string;
  prompt: string;
  /** The run to show when none is picked. */
  default: string;
  runs: EvalRun[];
  /** Runs kept on this instance that do not load. */
  unreadable: { name: string; reason: string }[];
}

export interface EvalFile {
  path: string;
  text: string;
  /** The text is the diff: the case shows the model no more. */
  is_diff: boolean;
  /** The seeded bugs' inclusive line windows. */
  marks: [number, number][];
}

export interface EvalCase {
  name: string;
  /** False when this release's corpus no longer has it: no description and
   *  no files then. */
  in_corpus: boolean;
  description: string;
  control: boolean;
  deviates: boolean;
  /** Why there is no usable review, empty when there is one. */
  incomplete: string;
  seeded: number;
  caught: number;
  extra: number;
  false_tasks: number;
  false_fixed: string[];
  repeated: string[];
  expected: {
    id: string;
    file: string;
    lines: number[];
    why: string;
    found: boolean;
    miss: string;
  }[];
  findings: {
    file: string;
    line: number;
    severity: string;
    headline: string;
    comment: string;
    expected: boolean;
  }[];
  dropped: { file: string; line: number; headline: string; reason: string }[];
  files: EvalFile[];
  /** The run names files the shipped case does not have: files is empty. */
  changed: boolean;
}

export interface EvalDetail {
  run: EvalRun;
  groups: { kind: EvalKind; tally: EvalTally; cases: EvalCase[] }[];
}

/** get fetches one dashboard endpoint. Relative, so vite proxies it in dev
 *  and it is same-origin in production. */
export async function get<T>(path: string, signal?: AbortSignal): Promise<T> {
  const res = await fetch(`/api/dashboard/${path}`, { signal });
  if (!res.ok) {
    throw new Error(`${path}: HTTP ${res.status}`);
  }
  return (await res.json()) as T;
}
