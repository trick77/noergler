// Package scan is the daily per-team security scan: which repos a team's
// scan covers (Inventory), which repo is next (Next), how a repo at a fixed
// commit is cut into deterministic, resumable chunks of whole files under a
// token budget (Paths, Build), the Runner's worker-job chain that scans
// them chunk by chunk and has the judge confirm what it found, and the
// report that opens or reuses a repo's scan PR and posts each critical
// finding as a comment in it (report.go). When a team's day starts is the
// caller's: it queues Runner.Pick.
package scan
