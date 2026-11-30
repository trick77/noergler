-- A review whose prompt is above the trust threshold and that hits the
-- gateway's rate limit twice on one PR ignores that PR for good: the prompt
-- alone exceeds the per-minute token limit, a retry cannot succeed, and each
-- failed call eats the limit every team shares. rate_limit_failures counts
-- those failures; only SQL lifts the ignore (user, 2026-11-30).
ALTER TABLE pull_requests DROP CONSTRAINT pull_requests_ignore_reason_check;
ALTER TABLE pull_requests ADD CONSTRAINT pull_requests_ignore_reason_check
    CHECK (ignore_reason IN ('summary_deleted', 'stopped', 'rate_limited'));

ALTER TABLE pull_requests ADD COLUMN rate_limit_failures INTEGER NOT NULL DEFAULT 0;

ALTER TABLE review_attempts DROP CONSTRAINT review_attempts_outcome_check;
ALTER TABLE review_attempts ADD CONSTRAINT review_attempts_outcome_check
    CHECK (outcome IN ('ok', 'timed_out', 'unparseable', 'too_large', 'error', 'rate_limited', 'skipped'));
