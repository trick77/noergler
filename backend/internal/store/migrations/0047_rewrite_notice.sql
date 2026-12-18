-- Rewritten history (squash, rebase, force push) on an open PR.
-- reviewed_diff_sha256: fingerprint of the full PR diff at
-- last_reviewed_commit, written with the pointer; NULL is unknown.
-- rewrite_full_reviews: full reviews a rewrite forced on this PR.
-- rewrite_notice_at: when this PR's one notice was reserved; NULL is none.
-- rewrite_notices: the last notice per pusher, by the immutable Bitbucket
-- user id. No team column on purpose: the weekly limit spans every PR and
-- team of the instance.
ALTER TABLE pull_requests ADD COLUMN reviewed_diff_sha256 TEXT;
ALTER TABLE pull_requests ADD COLUMN rewrite_full_reviews INTEGER NOT NULL DEFAULT 0;
ALTER TABLE pull_requests ADD COLUMN rewrite_notice_at TIMESTAMPTZ;

CREATE TABLE rewrite_notices (
    user_id        BIGINT PRIMARY KEY,
    last_notice_at TIMESTAMPTZ NOT NULL
);
