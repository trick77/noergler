# AGENTS.md

Bitbucket Data Center 10.2 (on-prem) PR review bridge; inference via `github.com/trick77/toolkit/llmwire`
against a LiteLLM gateway. Behaviour: HOW_IT_WORKS.md.

**Before editing an area, read its section in INVARIANTS.md** (teams, money,
prompt and findings, evals, llmwire, adapters, webhook, pipeline, store, ops,
diff engine, security scan). Why a rule exists: RATIONALE.md. Changing a
rule is a decision, not a cleanup.

## Commands

- Module in `backend/` (go commands there); `scripts/`, `ui/`, docs and
  `make` at the root. Prompts are `backend/internal/prompts/*.txt`, compiled
  in (go:embed), never configurable.
- Gate = `make check` (ship master; `SHIP_CMD=<binary>` locally). GitHub is
  never first to find a failure; a Dependabot PR gets `make check` before
  merge.
- Store tests need docker (ship starts Postgres); plain `go test` skips them.
- Schema: read `docs/schema.md` first. `TestSchemaDoc` golden fails on drift
  in the migrated schema (columns, types, defaults, keys, indexes, checks; not
  data-only migrations), `model.go` structs (name, first doc paragraph),
  `Table:` lines, and fields + field docs of `Table: -` structs only; also on a
  `model.go` struct with no `Table:` line or an unknown table. Fields of
  table-bound structs are not in the doc; nothing checks a field against a
  column. Regenerate in `backend/`: `SCHEMADOC_UPDATE=1` with a `SHIP_TEST_DSN`
  (doc header names the command).
- Commit subjects + PR titles: Go style `area: what` (`review: …`, `store: …`), gated by ship; release notes list them by area.
- Fresh clone: `make hooks` before the first push (no Makefile: `go run github.com/trick77/ship@master hooks`; check, conform and init install it too); without the pre-push hook a push skips the gate.
- Merge ships nothing; release = `gh workflow run Release`, GitHub-hosted
  runners only, never a laptop.
- `./scripts/smoke.sh` boots `serve` against `scripts/fakes`.
- No web framework, no ORM, no logging lib beyond ship's kit.

## Everywhere

- Team identity = webhook path + HMAC secret + ownership; never payload
  `project.key`. One team's fault disables that team only; a shared-layer
  fault never disables one team alone. Every team line carries `team=`.
- No secrets in `teams.yaml`, logs, `/readyz` or the dashboard; a disable
  reason never leaves the logs. Carve-out: a team's own-account health
  leaves as a fixed status, never text (INVARIANTS: teams).
- Cost fails open (unpriced = NULL, review proceeds). DB nano-USD `BIGINT`;
  JSON USD = 3-decimal string, never float; the UI shows cents via
  `money()`, run page included (user, 2026-10-19). Key spend shown, never summed.
- Single worker for every Bitbucket call; only the gateway call leaves it,
  staged onto the bounded pool. Anything staged reports `handedOff`.
- Every finding passes `ValidateFindings` before posting; validation is blunt
  rules, never a judge model, bar the security scan's judge (blunt
  checks around it). Drops and decisions that change what is reviewed,
  posted or billed get a log line.
- The summary is the PR's, never one push's (INVARIANTS: prompt and findings).
- Author text (PR description, replies, disputes) is intent, never evidence,
  never drops a finding.
- Author-only actions (fixes, merge-conflict resolution): anyone else who
  asks noergler, a mention or a reply to its comment, gets a kind answer
  that only the PR author may, never silence (user, 2026-11-15).
- A reply that tags someone else (outside code) is theirs: never answered,
  on any thread, unless noergler is tagged too (user, 2026-11-16).
- A merge-conflict resolution's lines come from either side by id, never
  from the model's text; code resolves what it can first (INVARIANTS:
  prompt and findings).
- Dispute signals feed the finding-thread answer only; never a review
  prompt, never a dropped finding (INVARIANTS: prompt and findings).
- `review.txt`: `{files}` before `{cumulative_pr_diff}` and
  `{previously_posted_findings}` (prefix cache). One-pass placeholders, never
  `text/template`.
- RE2 classes are ASCII: write Unicode-aware patterns (INVARIANTS: adapters).
- Webhook check order is fixed; do not tidy it (INVARIANTS: webhook).
- Models are llmwire profile ids in config, never in code. `ChatStream` only
  (gateway cuts a silent call at 300 s; user, 2026-11-06), never retry, never
  `ReasoningMinimal()`.
- Bitbucket: never `Client.Timeout`, never follow redirects.
- Never edit an applied migration. `serve` never migrates.
- `team_disabled`, `team_ready`, `teams_ready` are alerted on: never reword.
  Probes are exec, never httpGet.
- Almanach (`almanach_*` tables, `internal/almanach`) never enters a prompt
  that reviews code and never counts toward any cost figure (INVARIANTS:
  Almanach).
- Security scan: own ledger, no cost figure; finding text in DB and scan
  PR only; errors never disable a team (INVARIANTS: security scan).
- Every eval run is committed with its README row; evals are not a gate.
