-- The daily per-team security scan: a scheduler scans one repo per team per
-- day in chunks, a judge call rates the findings, critical ones are reported
-- in a scan PR. Off by default (team_settings.security_scan).
--
-- No FK to pull_requests anywhere: a scan PR never gets a row there.
--
-- security_scan_calls is the ONLY ledger of the scan's gateway cost. Never
-- llm_calls, and never part of spendCTE (dashboard.go) or prCostSQL
-- (pullrequests.go): the scan is not a PR's cost and not the team's review
-- spend; the dashboard shows it apart.
ALTER TABLE team_settings ADD COLUMN security_scan BOOLEAN NOT NULL DEFAULT FALSE;

-- One row per team and calendar day: the row IS the daily limit. claimed_at
-- by the first scheduler tick of the day; calls_used counts gateway calls
-- taken against the day's budget; finished_at set once. scan_id is the scan
-- worked on that day (no FK).
CREATE TABLE security_scan_days (
    team_slug TEXT NOT NULL,
    day DATE NOT NULL,
    claimed_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    finished_at TIMESTAMPTZ,
    calls_used INTEGER NOT NULL DEFAULT 0,
    outcome TEXT,
    scan_id BIGINT,
    PRIMARY KEY (team_slug, day)
);

-- One scan of one repo at one commit, worked through over days in chunks.
-- next_path/next_line is where the next chunk starts.
CREATE TABLE security_scans (
    id BIGSERIAL PRIMARY KEY,
    team_slug TEXT NOT NULL,
    project_key TEXT NOT NULL,
    repo_slug TEXT NOT NULL,
    branch TEXT NOT NULL,
    commit_id TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('running', 'completed', 'abandoned')),
    end_reason TEXT,
    next_path TEXT NOT NULL DEFAULT '',
    next_line INTEGER NOT NULL DEFAULT 0,
    files_total INTEGER NOT NULL DEFAULT 0,
    files_scanned INTEGER NOT NULL DEFAULT 0,
    files_skipped INTEGER NOT NULL DEFAULT 0,
    -- Failures in a row at the cursor (a repo read or the scan call); an
    -- advanced cursor resets it.
    failed_attempts INTEGER NOT NULL DEFAULT 0,
    started_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    finished_at TIMESTAMPTZ
);

-- At most one running scan per team.
CREATE UNIQUE INDEX security_scans_running_idx ON security_scans (team_slug) WHERE status = 'running';
-- The last scan per repo of a team (rotation).
CREATE INDEX security_scans_repo_idx ON security_scans (team_slug, project_key, repo_slug, started_at);

-- One row per scan or judge call. The gateway columns are almanach_calls'
-- (0018), written by the same callColumns.
CREATE TABLE security_scan_calls (
    id BIGSERIAL PRIMARY KEY,
    team_slug TEXT NOT NULL,
    project_key TEXT NOT NULL,
    repo_slug TEXT NOT NULL,
    -- No FK, as above.
    scan_id BIGINT,
    day DATE NOT NULL,
    kind TEXT NOT NULL CHECK (kind IN ('scan', 'judge')),
    -- inference.Outcome's String().
    outcome TEXT NOT NULL,
    profile TEXT,
    model TEXT,
    deployment TEXT,
    reasoning_sent TEXT,
    finish_reason TEXT,
    call_id TEXT,
    litellm_version TEXT,
    input_tokens BIGINT,
    input_uncached_tokens BIGINT,
    cache_read_tokens BIGINT,
    cache_write_tokens BIGINT,
    output_tokens BIGINT,
    reasoning_tokens BIGINT,
    cost_nano_usd BIGINT,
    cost_input_nano_usd BIGINT,
    cost_cache_read_nano_usd BIGINT,
    cost_cache_write_nano_usd BIGINT,
    cost_output_nano_usd BIGINT,
    cost_reasoning_nano_usd BIGINT,
    cost_tool_usage_nano_usd BIGINT,
    key_spend_nano_usd BIGINT,
    headers_ms BIGINT,
    total_ms BIGINT,
    warnings TEXT[] NOT NULL DEFAULT '{}',
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX security_scan_calls_team_idx ON security_scan_calls (team_slug, created_at);
CREATE INDEX security_scan_calls_created_idx ON security_scan_calls (created_at);

-- Every finding a scan chunk returned, kept whatever became of it.
-- status: dropped_validation (ValidateFindings refused it), repeat (same
-- fingerprint as an earlier judged finding, whose verdict it inherits via
-- repeat_of), unjudged (waits for the judge), judged_dropped, not_critical,
-- critical. scan_pr_id/comment_id/reported_at are set once it is reported.
CREATE TABLE security_scan_findings (
    id BIGSERIAL PRIMARY KEY,
    scan_id BIGINT NOT NULL,
    team_slug TEXT NOT NULL,
    project_key TEXT NOT NULL,
    repo_slug TEXT NOT NULL,
    day DATE NOT NULL,
    file TEXT NOT NULL,
    line INTEGER NOT NULL,
    end_line INTEGER NOT NULL,
    category TEXT NOT NULL,
    headline TEXT NOT NULL,
    explanation TEXT NOT NULL,
    attack TEXT NOT NULL,
    evidence TEXT[] NOT NULL DEFAULT '{}',
    fingerprint TEXT NOT NULL,
    has_secret BOOLEAN NOT NULL DEFAULT FALSE,
    status TEXT NOT NULL CHECK (status IN
        ('dropped_validation', 'repeat', 'unjudged', 'judged_dropped', 'not_critical', 'critical')),
    drop_reason TEXT,
    judge_reason TEXT,
    proof TEXT[] NOT NULL DEFAULT '{}',
    repeat_of BIGINT,
    scan_pr_id BIGINT,
    comment_id BIGINT,
    reported_at TIMESTAMPTZ,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX security_scan_findings_fingerprint_idx ON security_scan_findings (project_key, repo_slug, fingerprint);
CREATE INDEX security_scan_findings_scan_idx ON security_scan_findings (scan_id);
CREATE INDEX security_scan_findings_team_idx ON security_scan_findings (team_slug, created_at);

-- The PR a scan reports its critical findings in. pr_id is NULL while
-- opening (the row is written before Bitbucket is asked).
CREATE TABLE security_scan_prs (
    id BIGSERIAL PRIMARY KEY,
    team_slug TEXT NOT NULL,
    project_key TEXT NOT NULL,
    repo_slug TEXT NOT NULL,
    branch TEXT NOT NULL,
    commit_id TEXT NOT NULL,
    pr_id INTEGER,
    state TEXT NOT NULL CHECK (state IN ('opening', 'open', 'declined', 'merged', 'deleted')),
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    closed_at TIMESTAMPTZ
);

-- One live scan PR per repo.
CREATE UNIQUE INDEX security_scan_prs_live_idx ON security_scan_prs (project_key, repo_slug) WHERE state IN ('opening', 'open');
CREATE INDEX security_scan_prs_pr_idx ON security_scan_prs (project_key, repo_slug, pr_id);

-- One notice per comment thread on a scan PR (noergler answers there once).
CREATE TABLE security_scan_notices (
    project_key TEXT NOT NULL,
    repo_slug TEXT NOT NULL,
    pr_id INTEGER NOT NULL,
    root_comment_id BIGINT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (project_key, repo_slug, pr_id, root_comment_id)
);
