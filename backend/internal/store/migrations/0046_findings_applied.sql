-- When the PR author applied the finding's suggestion in Bitbucket (Apply
-- suggestion), read by a review from the comment's suggestionState. fixed_at
-- is set with it. NULL: not applied, or a row from before this column.
ALTER TABLE findings ADD COLUMN applied_at TIMESTAMPTZ;
