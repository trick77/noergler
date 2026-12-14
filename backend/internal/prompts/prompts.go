// Package prompts holds the model prompts, compiled into the binary: there is
// no file to mount over, and none to miss at startup.
package prompts

import _ "embed"

// Review is the review prompt. Its placeholder order is load-bearing:
// {files} before {cumulative_pr_diff}, {previously_posted_findings} and
// {previous_overview}, for the prefix cache.
//
//go:embed review.txt
var Review string

// Mention answers an @mention question.
//
//go:embed mention.txt
var Mention string

// FindingReply answers the PR author's reply on a finding's thread.
//
//go:embed finding_reply.txt
var FindingReply string

// FindingFix writes the change the PR author asked for on a finding's
// thread; its output becomes a commit.
//
//go:embed finding_fix.txt
var FindingFix string

// MergeConflict picks the lines a merge keeps where the PR's branches
// conflict; its output becomes a merge commit.
//
//go:embed merge_conflict.txt
var MergeConflict string

// AlmanachNote is the fourth turn of the review conversation: the scratch
// note of what the PR taught about its repository, for Almanach. Always
// German, never shown on the PR.
//
//go:embed almanach_note.txt
var AlmanachNote string

// SecurityScan looks for vulnerabilities in a chunk of whole repository
// files at one commit, no diff. {scan_files} is the last placeholder, so the
// fixed text before it is a cacheable prefix.
//
//go:embed security_scan.txt
var SecurityScan string

// SecurityJudge rates the scan's candidates, sceptically, on the shown code;
// it never adds a finding. {judge_files} is the last placeholder.
//
//go:embed security_judge.txt
var SecurityJudge string
