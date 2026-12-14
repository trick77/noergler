// Package scan holds the pure building blocks of the daily per-team
// security scan: which repos a team's scan covers (Inventory), which repo
// is next (Next), and how a repo at a fixed commit is cut into
// deterministic, resumable chunks of whole files under a token budget
// (Paths, Build). No scheduling, no model call, no store write and no
// logging here: callers do that.
package scan
