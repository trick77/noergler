-- A review may make several gateway calls (tool rounds), each its own row:
-- round is the call's 1-based place in its attempt, unique per attempt.
-- Rows from before this column were the only call of their attempt, so 1.
-- A comment call (attempt_id NULL) keeps 1.
ALTER TABLE llm_calls ADD COLUMN round INT NOT NULL DEFAULT 1;
DROP INDEX idx_llm_calls_attempt;
CREATE UNIQUE INDEX idx_llm_calls_attempt_round ON llm_calls (attempt_id, round) WHERE attempt_id IS NOT NULL;
