-- Eval runs made on this instance (`noergler evals`). The runs a release
-- ships with are in the binary, never here.
-- name: the file name the run would have in internal/evals/results.
-- report: the file's bytes. BYTEA, not JSONB: the download is committed to
-- the repository as it is, and a run is recognised as shipped by its bytes.
-- No team column: the file is public one day, the team is in the log only.
CREATE TABLE eval_runs (
    name       TEXT PRIMARY KEY,
    report     BYTEA NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
