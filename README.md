<p>
  <img src="logo.png" alt="noergler" width="360">
</p>

[![CI](https://github.com/trick77/noergler/actions/workflows/ci.yaml/badge.svg)](https://github.com/trick77/noergler/actions/workflows/ci.yaml) ![Go 1.26](https://img.shields.io/badge/go-1.26-blue)

Code review agent for typical private cloud corporate environments. The name is German for "Nörgler" (grumbler/complainer).

Built for the realities of enterprise setups: self-hosted Bitbucket Data Center (runs against 10.2), on-prem Jira, an OpenAI-compatible LLM endpoint (e.g. a LiteLLM proxy), and corporate CA certificates. Receives PR webhooks, sends diffs to the LLM via the chat/completions or Responses API, and posts findings back as inline comments plus a summary comment on the PR.

![noergler inline review comment](review.png)

## Features

**Review**

- Automatic review on PR open and on every push, drafts included (open a draft to get the bot's round done before humans look)
- Incremental reviews: a push is reviewed from the last reviewed commit, a full review after a force-push; the summary always covers the whole PR
- One streamed model call per review; a PR too large for the window drops whole files by priority and still names them to the model
- Full file content as context, diff hunks expanded back to the enclosing declaration, changed symbols mapped to their references in other PR files
- Every language is reviewed; scope and symbol detection is language-aware for Python, Java / Kotlin / Groovy and TypeScript / JavaScript, generic (`func` / `fn` / `def`, braces) for the rest, Go included. Lockfiles, vendored code, generated output and binaries are skipped
- Vision: changed visual test baselines (Playwright `*-snapshots`, `__screenshots__`, `__image_snapshots__`) are pixel-diffed in noergler, cropped to the change and described by the model in a "Visual changes" section, which calls out rendering drift no code explains. Needs a model profile with vision
- Every finding passes rule-based validation (quoted evidence, a line to anchor on) before it is posted; a fix gets Bitbucket's "Apply suggestion" button when it is one line or its validated line range is known, multi-line comments included
- A finding the next push fixes gets a "Fixed in `<sha>`" reply and its thread resolved; a resolved or deleted thread is never raised again
- Bugs the model spots in code the PR did not touch are never posted; the run page lists them for someone to pick up
- Jira ticket compliance per acceptance criterion; project rules via `AGENTS.md`
- German (Swiss spelling) or English, per team and per user
- Prompt laid out stable rules first, per-PR parts last

**Conversation**

- `@noergler` answers questions about the PR or re-runs a review; a reply under the summary or under any bot reply needs no mention. On a model that takes tools, the answer can look up the team's settings and the PR's status, and noergler answers questions about itself from a built-in handbook, the API spec and the team's own cost ("How do I define a blocking rule?", "What did our team spend in the last 30 days?"), PRs with nothing to review included
- The PR author's reply on a finding thread is answered. A dispute is acknowledged and the finding not raised again on that PR; when several PRs dispute the same rule, the answer offers a ready-to-paste `AGENTS.md` bullet
- Stop and resume reviews on a PR by comment; deleting the summary opts the PR out
- Draft to ready: a banner on the summary lists the findings still unresolved

**Cost**

- Per-PR cost cap over reviews, replies and answers; cost is what the gateway reports, an unpriced run still goes ahead
- The gateway key's total spend is shown on the run page, never added to a PR's cost

**Operations**

- One instance, many teams: each brings its webhook secret, inference key, repositories, review knobs and optionally its own Bitbucket bot; a fault in one team disables that team only
- Self-service API to claim projects and repositories, create the webhooks and change settings, documented at `/api/docs`
- Dashboard (English / German, read-only, no login: the ingress is the boundary):
  - Live: the inference pool, what runs and what waits
  - Runs: the latest 50 runs with an outcome filter and why runs were skipped
  - Metrics: cost, reviewed PRs, findings and their trends over 7, 30 or 90 days
  - Teams: each team's health, claimed projects and repositories, configuration and filters
  - Evals: the review prompt's eval runs, shipped and made on the instance, case by case
  - FAQ: why a PR was not reviewed and what to do about it
  - A page per PR, reached only through the link in its summary footer: every finding posted, the files reviewed, cost against the cap, and per run the findings not posted, the step timeline and the gateway call
- Optional per team: review-cost rollups to [riptide](https://github.com/trick77/riptide), a note per merged PR to Almanach
- HMAC-SHA256 webhook signatures, corporate CA bundles, one container plus Postgres

For a detailed description of the review pipeline, see [HOW_IT_WORKS.md](HOW_IT_WORKS.md).

One instance serves many teams: the Bitbucket service account, the Jira user, the
database and the LLM gateway are shared, while each team brings its own inference key,
webhook secret, repositories, review knobs and optional riptide and Almanach
forwarding — see [Teams](#teams).

## How it works

1. **Webhook** — Bitbucket Server fires a `pr:opened` or `pr:from_ref_updated` event to the team's `/webhook/<team>` endpoint. The request is validated via HMAC-SHA256 against that team's secret, and the PR's repository must be one the team owns.
2. **Diff fetch** — On new PRs, the full diff is fetched. On updates, noergler performs an incremental review covering only changes since the last review (falling back to full review after force-pushes).
3. **Context enrichment** — Full file content is fetched for each reviewable file. Diff hunks are expanded with asymmetric context and language-aware scope detection. Cross-file analysis maps changed symbols to their references in other PR files.
4. **AI review** — The PR goes to the configured LLM API (any OpenAI-compatible endpoint) in one streamed call. The prompt includes file content, diffs, cross-file relationships, repo guidelines (`AGENTS.md`), and Jira ticket context. A PR that does not fit drops whole files by priority.
5. **Post results** — Findings are validated, deduplicated against the findings already posted (read from the database), sorted by severity, capped at the configured limit, and posted as inline comments. A summary comment tracks the reviewed commit for incremental reviews.

## Interacting with noergler

Besides automatic reviews on PR open/modify, you can mention noergler in any PR comment:

- **Ask a question** — `@noergler Why was this endpoint changed?` — noergler replies to your comment with an answer based on the PR diff.
- **Ask about noergler** — `@noergler What can you do?`, `@noergler How do I define a blocking rule?`, `@noergler How do I point our team at another AGENTS.md file name?`, `@noergler What did our team spend in the last 30 days?` — answered from a built-in handbook (with the dashboard FAQ), the self-service API spec and the team's own cost, with a ready curl or `AGENTS.md` example for configuration questions and a dashboard link for cost. Any commenter on a team's PR may ask for that team's cost, never another team's. Needs a model that takes tools; works on a PR with no reviewable files too. Questions about anything else are declined.
- **Trigger a full review** — `@noergler review` — Runs a full review as if the PR was just opened. Also triggered by `@noergler` with no text, `re-review`, or `rereview`.

The mention trigger is `@<BITBUCKET_USERNAME>` — whichever Bitbucket service account noergler runs as. Configure it via the `BITBUCKET_USERNAME` env var. A team that brought its own bot (`PUT /teams/{team}/credentials`) is mentioned as that bot instead, and noergler posts for it under that account.

## Summary comment

Alongside the inline findings, noergler posts (or updates) a single summary comment on each PR with at-a-glance health info:

- **Top findings** — severity-sorted excerpt of the review comments, capped to a few lines.
- **Scope** — whether an `AGENTS.md` was used (with token count against `REVIEW_AGENTS_MD_WARN_TOKENS` so you can spot context bloat), plus Jira ticket status or a tip if none was found.
- **Ticket requirements** — the acceptance criteria a quoted line of the shown code proves implemented (✅ only; nothing is marked unmet, since a PR is a delta) when `REVIEW_TICKET_COMPLIANCE_CHECK` is on and a Jira ticket is linked.
- **Reviewed / skipped files** — counts, added/removed line totals, and which files were skipped (lock files, binaries, config).
- **Token usage** — prompt / completion token counts for the run.
- **Last reviewed commit** — so incremental reviews on `pr:from_ref_updated` know where to start.

On every `pr:from_ref_updated` the existing comment is updated in place rather than duplicated, so the PR activity stream stays clean.

**Opt out by deleting the summary.** If you delete noergler's summary comment, it takes the hint and stops processing that PR — no further reviews, no re-posting the summary (the reason is logged). Mention `@noergler` again on the PR to re-engage; the next review posts a fresh summary comment.

## Quick start

1. Copy `.env.example` to `.env` and fill in the required values:

   ```bash
   cp .env.example .env
   ```

2. Run the published image, or build it yourself:

   ```bash
   docker compose up -d
   ```

   Or manually. `migrate` is a separate step and never runs from `serve`:

   ```bash
   docker build -t noergler -f Containerfile .
   docker run --rm --env-file .env noergler migrate
   docker run -p 8080:8080 --env-file .env \
     -e TEAMS_CONFIG=/app/teams.yaml \
     -v ./teams.yaml:/app/teams.yaml:ro \
     noergler
   ```

   From source:

   ```bash
   cd backend && go build -o ../noergler ./cmd/noergler && cd ..
   ./noergler migrate
   ./noergler serve
   ```

   Run from the repo root: `TEAMS_CONFIG` defaults to `teams.yaml` relative
   to the working directory. The prompts are compiled into the binary.

3. [Configure the Bitbucket webhook](#webhook-setup).

## Configuration

Configuration has two layers.

**Instance (environment variables):** everything that is physically one thing, plus the
defaults for every team-overridable knob. The required variables are:

| Variable | Description |
|---|---|
| `BITBUCKET_URL` | Bitbucket Server base URL |
| `BITBUCKET_TOKEN` | Bitbucket Server API token of the shared service account |
| `BITBUCKET_USERNAME` | Bitbucket service account username (used to identify bot comments and as the `@mention` trigger) |
| `LLMWIRE_LITELLM_BASE_URL` | Host of the OpenAI-compatible gateway (llmwire appends `/chat/completions`, or `/responses` for a profile on that protocol). Instance-wide, not team-overridable |
| `LLMWIRE_LITELLM_MODELS` | `<profile>=<alias>,...`: the llmwire profiles the gateway serves and the alias each is listed under — see [Model resolution](#model-resolution) |
| `OPENAI_MODEL` | Default model as an llmwire **profile id** (`gpt-5.5`), never a gateway alias. Must appear in `LLMWIRE_LITELLM_MODELS`. Instance default, overridable per team |
| `JIRA_URL` | Jira Server/Cloud base URL |
| `JIRA_TOKEN` | Jira API token of the single (read-only) Jira user |
| `NOERGLER_SECRETS_KEY` | 32 bytes hex (`openssl rand -hex 32`): seals the Bitbucket and Jira tokens teams push themselves. Never change it once a team has pushed one |
| `DATABASE_URL` | PostgreSQL connection string (see [Database](#database) below) |
| `TEAMS_CONFIG` | Path to `teams.yaml` (default `teams.yaml`). noergler does not start without it |

Plus the per-team secrets that `teams.yaml` references (`TEAM_<SLUG>_WEBHOOK_SECRET`,
`TEAM_<SLUG>_OPENAI_API_KEY`, optionally `TEAM_<SLUG>_RIPTIDE_TOKEN` and
`TEAM_<SLUG>_ALMANACH_TOKEN`).

See [CONFIGURATION.md](CONFIGURATION.md) for the complete reference of both layers, and [`.env.example`](.env.example) for all optional settings and their defaults.

**Teams (`teams.yaml`):** one block per team. See [Teams](#teams) and
[`teams.example.yaml`](teams.example.yaml).

### Teams

```yaml
teams:
  - slug: platform                                    # /webhook/platform, pr_reviews.team_slug, log field team=
    webhook_secret_env: TEAM_PLATFORM_WEBHOOK_SECRET  # env var holding the team's HMAC secret
    projects:                                         # seed only: copied to the DB on first start, then the team claims via the API
      - key: PLAT
      - key: INFRA
        repos: [terraform-core, ansible]              # optional: only these repos
    inference:
      api_key_env: TEAM_PLATFORM_OPENAI_API_KEY       # env var holding the team's inference key
      # model / reasoning_effort / context_window: optional, default from OPENAI_*
    # review:  any REVIEW_* knob (lowercase, no prefix)
    # jira:    acceptance_criteria_prefixes
    # riptide: {url, token_env}, both or neither
    # almanach: {url, token_env}, both or neither
```

Rules:

- **Secrets never live in the file.** Every `*_env` field names an environment variable;
  the loader rejects a missing or empty one.
- **Resolution:** team value → instance default → built-in default. Only
  `inference.api_key_env` and `webhook_secret_env` have no fallback.
- **Instance-only knobs** (`LLMWIRE_LITELLM_BASE_URL`, `LLMWIRE_LITELLM_MODELS`)
  cannot appear in a team block; naming them disables the team. The prompts
  are compiled in and not configurable.
- **Claims and author lists are the team's own.** Which projects and repos a team owns
  (`projects`), its `review.auto_review_authors` / `review.ignore_authors`, its `review.exclude_repos` and its
  `review.exclude_source_branches` / `review.exclude_target_branches` live in the
  database (`team_claims`, `team_settings`) and are changed through the API
  (see [Webhook setup](#webhook-setup)); the values in `teams.yaml` only seed a slug the
  database does not know yet, and are ignored afterwards. The author lists seed with their
  resolved value (instance `REVIEW_AUTO_REVIEW_AUTHORS` / `REVIEW_IGNORE_AUTHORS` / `REVIEW_EXCLUDE_REPOS` merged
  with the block), so an instance-wide default reaches a team once, at its first start.
  The exception is `REVIEW_IGNORE_AUTHOR_GLOBS` (default `*renovate*`): never stored,
  applied to every team on every boot, not changeable per team.
  Everything else in the block is the noergler admin's and needs a redeploy.
- **A project or repo belongs to exactly one team.** The database enforces it: a claim held
  by another team is refused (`409`), a whole-project claim conflicts with any repo-level
  claim on the same key. A seed from `teams.yaml` that conflicts disables that team.
- **Claim whole projects unless a project is shared between teams.** A whole-project claim
  is one project webhook and covers every future repo; a `repos:` claim needs one API call
  per new repo.
- **One team's bad config never affects another.** Anything wrong with a single block
  (validation error, missing secret, model not available to the key, riptide token rejected)
  disables that team: its webhooks answer `503` (the reason is in the startup log), everything else runs.
  Only file-level faults (file missing or unparseable, zero teams, duplicate slug) and
  shared-layer faults (database, Bitbucket, malformed `JIRA_URL`) abort startup. Jira down
  only warns; reviews then skip the ticket check and say so in the summary.
- **Logs:** every line about a team carries `team=<slug>` (Splunk auto-extracts it).
  Disabling logs `team_disabled team=<slug> reason=...`; startup ends with
  `teams_ready enabled=[...] disabled=[...]` (at `WARNING` when any team is disabled).
- **Probes:** `/healthz` is liveness and always `200` while the process is up;
  `/readyz` is readiness and answers `503` while no team is enabled. Neither names a
  team: the dashboard's teams page and the startup log do. Both answer a loopback
  caller only and `404` anyone else, so they are probed from inside the container:
  `/noergler -healthcheck` and `/noergler -readycheck` (see [Deployment notes](#deployment-notes)).

Team identity comes from the webhook path plus the team's secret, never from the
payload: `/webhook/<slug>` verifies the HMAC against that team's secret, then checks
that the PR's project/repo is claimed by the team (`403` otherwise).

### Model resolution

At startup every team asks the gateway `GET /v1/models` with its own key. LiteLLM answers with exactly the models that key may use, with `max_input_tokens` where its `model_info` sets one. noergler takes the team's model from that list: the entry's `max_input_tokens` becomes the **context window** the review is sized against, or the llmwire profile's context when the entry has none. Nothing is cached locally or in the database, and there is no catalog or baked-in table to keep in sync with the gateway's names.

`OPENAI_MODEL` (or the team's `inference.model`) is an llmwire profile id (`gpt-5.5`); `LLMWIRE_LITELLM_MODELS` maps it to the alias the gateway lists (`gpt-5.5=ai-gateway-gpt-5.5`), and a profile missing there disables the team. An alias the key may not use is simply not in the list, so the team is **disabled** with a message naming what the key does list; other teams are unaffected. A listed model without `max_input_tokens` takes the profile's context, and disables the team only when the profile has none either; `OPENAI_CONTEXT_WINDOW` states the window and wins over both.

**Costs come from the endpoint where possible.** Every call streams, and the gateway puts each call's actual cost on the stream's final usage object (`usage.cost`), produced by the same code that bills — already accounting for tiered rates, prompt-cache read rates, service tier and any gateway margin. LiteLLM sends it only with `litellm_settings.include_cost_in_streaming_usage: true`; without it every call is unpriced. Its `x-litellm-response-cost` header is written before a stream's body (as `0`) and is never read. noergler records the number verbatim and shows it in the summary's footer line, beside the PR total and its cap.

The proxy also reports `x-litellm-key-spend`, the running total already spent on the API key. The run's dashboard page shows it as a reading at call time. It covers every call made with that key by anyone, so it is shown only — never added to the PR total, never compared against the per-PR cap.

If the endpoint reports nothing usable, the run is recorded unpriced and the per-PR cap fails open for it. This matters in practice: a gateway without `include_cost_in_streaming_usage` prices no call, a LiteLLM deployment whose cost map lacks the model sends no cost or `null`, and a proxy worker that started before its catalog was servable does this for every call it handles while its siblings price normally. Every call therefore logs its cost plus the gateway's `x-litellm-call-id`; an unpriced call is a warning listing the `x-litellm-*` headers that did arrive, and the startup ping warns once when the model is not priced at all. The gateway's per-component cost split is header-only, so a stream carries none. The key spend is still shown on an unpriced run's page. A reported `0` on a call that consumed tokens is recorded as `$0.00` and logged as a warning, since it usually means the gateway prices that deployment at zero.

**Requirements:** the model needs an input window of at least 900,000 tokens (each PR is reviewed in a single call) and, per its llmwire profile, must reason and support strict JSON-schema output. All are checked at startup.

### Optional: forward review-cost events to riptide

If a team runs [riptide](https://github.com/trick77/riptide) as a delivery-metrics
collector, noergler can forward that team's per-PR review-cost rollup (model, tokens,
cost, diff size, findings) so that LLM finops live alongside its DORA metrics instead
of in a parallel API. Riptide is per team, not per instance: add a `riptide:` block to
the team in `teams.yaml`:

```yaml
    riptide:
      url: https://riptide-platform.example.com      # the team's collector
      token_env: TEAM_PLATFORM_RIPTIDE_TOKEN         # env var holding the team's raw bearer
```

Omit the block to disable forwarding for that team. When present, noergler verifies
reachability and the bearer at startup via `GET /auth/ping`:

- 200 → continue normally.
- 401 → that **team is disabled** with a clear error; other teams are unaffected.
- Connection error / timeout → the team **stays enabled** with a warning;
  runtime emissions are best-effort and never block PR webhooks.

PR lifecycle (open/merge/decline) is **not** forwarded — riptide already
captures that from Bitbucket directly.

> **Deploy riptide before this version of noergler.** The rollup schema on the
> riptide side rejects unknown fields, so a collector that predates
> `reviewer_handle` answers **every** rollup with HTTP 422 — not just the ones
> carrying a new field. A rejected rollup is not retried (the PR is marked as
> emitted when it is claimed), so anything closed in that window is lost.
> Requires riptide with `reviewer_handle` and optional `total_cost_usd`.

The rollup also declares who we are: `reviewer_handle` (the account noergler
comments under: `BITBUCKET_USERNAME`, or the team's own bot) plus
`reviewer_account_kind: "bot"`.
riptide keeps no account names of its own — it stores the declaration. The handle is needed
because the review comments reach riptide from Bitbucket, where noergler is just
another user, so it is the only key back to those rows. riptide uses it to exclude our review comments from
its code-review pickup-time metric: an unrecognised review bot answers every PR
within seconds and drives that metric to near zero.

A rollup whose cost could not be determined (unpriced model, gateway not
reporting a cost header) is still forwarded, with the cost omitted rather than
sent as `0` — the outcome, diff size, tokens and run count still feed riptide's
delivery metrics. Such an emission logs a warning naming the models, so missing
pricing is visible instead of silently withholding the PR.

### Database

noergler requires PostgreSQL for review state, deduplication, and statistics. The database connection is validated on startup — the app will not start without it.

Create a PostgreSQL database and user, then set `DATABASE_URL`:

```sql
CREATE USER noergler WITH PASSWORD 'changeme';
CREATE DATABASE noergler OWNER noergler;
```

```bash
DATABASE_URL=postgresql://noergler:changeme@localhost:5432/noergler
```

Both `postgresql://` and `postgres://` URI schemes are accepted.

> **Tip:** In production, inject `DATABASE_URL` via container or orchestrator secrets (e.g. Kubernetes Secrets, `--env-file`) rather than storing credentials in plaintext.

**What gets stored:**

| Table | Purpose |
|---|---|
| `pr_reviews` | Tracks reviewed PRs and the team that owns them (`team_slug`, set from the authenticated webhook route), lifecycle timestamps (`opened_at` / `merged_at` / `deleted_at` / `ignored_at`), summary comment IDs, and per-PR cost totals. Rows are retained across merge and delete — never hard-deleted. `ignored_at` is set when the user deletes the summary comment and cleared again on the next `@noergler` mention. |
| `review_findings` | Individual code findings with file, line, severity, and Bitbucket comment ID. Used for inline-comment dedup on incremental reviews. |

Metrics (cost-by-model, etc.) live in [riptide](https://github.com/trick77/riptide), not in noergler. Add a `riptide:` block to a team to forward them.

**Running migrations:**

Run the migrations before first use. `serve` never migrates, so this is its
own step, and the init container in a deployment:

```bash
./noergler migrate
```

## Webhook setup

Each team claims and onboards its own projects through the service; nobody needs an image or a checkout. The noergler admin is involved once per team; everything else the team admin does alone.

**Once per team (noergler admin):** add the team to `teams.yaml` (see [Teams](#teams)), set `TEAM_<SLUG>_WEBHOOK_SECRET` (`openssl rand -hex 32`) and `TEAM_<SLUG>_OPENAI_API_KEY`, set `NOERGLER_PUBLIC_URL` on the instance, redeploy, hand the team admin the webhook secret: it is the team's credential for the API.

**Team admin:** two credentials, not to be confused:

| | What | For |
|---|---|---|
| **Team secret** | `TEAM_<SLUG>_WEBHOOK_SECRET`, from the noergler admin | Authenticates every API call (`Authorization: Bearer`); the same secret Bitbucket signs events with |
| **Your Bitbucket admin token** | Your own HTTP access token (Manage account → HTTP access tokens) with **project admin** on the team's projects | `/onboard` only (`X-Bitbucket-Token`): proves the claim, creates the webhooks, grants the bot write access. Used for the request, never stored |

The admin token is **not** the bot's `BITBUCKET_TOKEN` (repo read/write, no admin: it cannot create webhooks). It belongs to a person with project admin. Reading settings and editing the author lists need the team secret only. Then:

```bash
export SECRET=<the team's webhook secret>
export TOKEN=<your Bitbucket HTTP access token>
N=https://noergler.example.com/onboard/platform
H=(-H "Authorization: Bearer $SECRET" -H "X-Bitbucket-Token: $TOKEN" -H 'Content-Type: application/json')

# claim a whole project and a few repos of a shared one, create the hooks, give the bot write access
curl -sS -X POST $N "${H[@]}" -d '{"action":"grant-bot","projects":[{"key":"PLAT"},{"key":"INFRA","repos":["terraform-core"]}]}'

# see what is there: ownership, bot access, webhook state, stray repo hooks. No writes.
curl -sS -X POST $N "${H[@]}" -d '{"action":"status"}'

# give a project up: hook, claim and every review record of it are gone (dry_run first shows the count)
curl -sS -X POST $N "${H[@]}" -d '{"action":"remove","projects":[{"key":"PLAT"}],"dry_run":true}'

# what the team currently has; and who gets automatic reviews / who never triggers one (secret only, no Bitbucket)
curl -sS https://noergler.example.com/teams/platform -H "Authorization: Bearer $SECRET"
curl -sS -X PUT https://noergler.example.com/teams/platform/settings -H "Authorization: Bearer $SECRET" -H 'Content-Type: application/json' -d '{"ignore_authors":["ci-bot"]}'
# and which repos of the claimed projects noergler leaves alone (glob on the repo slug; default *-infra)
curl -sS -X PUT https://noergler.example.com/teams/platform/settings -H "Authorization: Bearer $SECRET" -H 'Content-Type: application/json' -d '{"exclude_repos":["*-infra","sandbox-*"]}'
```

Ready-made requests for the IntelliJ HTTP client are in [`http/`](http/), one file per topic (status, claim, remove, settings).

`POST /onboard/<team>` checks the team secret first (`401` otherwise, nothing else is answered); the Bitbucket token is used for this request's Bitbucket calls and dropped, and proves itself per target (no admin there → that target `failed`). Body fields:

| Field | Default | Meaning |
|---|---|---|
| `action` | `status` | `status` (report only) · `onboard` (create/update hooks) · `grant-bot` (onboard + grant the bot `PROJECT_WRITE` / `REPO_WRITE` where it cannot read) · `remove` (deboard) |
| `projects` | none | Same shape as `projects:` in `teams.yaml`. With `onboard`/`grant-bot`: claim these for the team (each needs project admin with your token, unproven ones are `failed` and not claimed; one held by another team is `409` and nothing is written), then hook exactly these. With `remove`: drop their hooks, the claims and every PR record the team has on them. Not with `status` |
| `targets` | all claims | Narrow to these current claims: `"PLAT"` or `"INFRA/terraform-core"`; anything else is `400`. Not together with `projects` |
| `dry_run` | `false` | Report what would change, write nothing (claims and purges included) |
| `name` | `noergler` | Webhook name; use another name to onboard a second instance next to an existing one |
| `prune` | `true` | Under a project webhook, delete this instance's leftover repo-level hooks (they would deliver every event twice) |

The answer is JSON: `healthy` (`status`: every target owned, bot can **write**, hook `ok`, no strays; actions: no target `failed`), `rows` per target, `text` (the same as a table), and with `projects` also `claimed` / `unclaimed` and `purged_prs`. `401` without the team secret or without `X-Bitbucket-Token`, `404` unknown team, `503` team disabled or `NOERGLER_PUBLIC_URL` unset, `400` unknown target, `409` the target belongs to another team, `413` body over 1 MiB, `422` malformed body or unknown field, `502` Bitbucket failed. Hooks are created or updated idempotently (a second run reports `already up to date`). A failure on one target is reported and the rest continue. `remove` without `projects` only removes hooks; claims and data stay.

Write, not read: noergler posts review comments, and on the PR author's request ("fix it" on a finding's thread) commits the fix to the PR's branch, so `grant-bot` grants `PROJECT_WRITE` / `REPO_WRITE` and the status check verifies that permission rather than the bot's ability to read the repository. A token or branch without write access only costs the auto-fix: noergler says so in the thread.

**The full contract is served by the instance itself, at `/api/docs`** (the spec alone at `/api/openapi.yaml`), and is reachable from the dashboard's nav.

`GET /teams/<team>` returns the claims, the two author lists, the instance's `ignore_author_globs` (read-only), the excluded repos, the excluded source and target branches, `use_pr_description`, `create_tasks` and `agents_md_name`. `PUT /teams/<team>/settings` updates any of `agents_md_name` (default `AGENTS.md`: the file the team keeps its review rules under, e.g. `REVIEW.md`, read in the root and every subdirectory; only that name is read, a plain file name, never a path), `use_pr_description` (default `true`: the PR title and description go to the model as context for reviews and @mentions; the code stays the source of truth, so a description the code does not match is never a finding by itself), `create_tasks` (default `true` for every team: noergler may open Bitbucket tasks, which block the merge where the repo's "incomplete tasks" merge check is on. Two kinds: a PR into the repo's default branch that adds a dependency on a `-SNAPSHOT` version to a Maven/Gradle build file (never the project's own version or a reactor module's) gets a task the author must resolve, and noergler resolves it once no such line is left; a finding that violates an `AGENTS.md` rule marked `[blocking]` is posted as a task, see [Blocking rules](#blocking-rules). The instance's `REVIEW_CREATE_TASKS`, default `true`, turns tasks off for every team; off means no task call at all, an open task stays, and a blocking finding is a plain comment), `auto_review_authors` (only these authors get automatic reviews, empty = everyone), `ignore_authors` (never an automatic review, wins over the first list; an @mention still reviews) and `exclude_repos` (repo slug globs, case-insensitive, default `*-infra`: a project webhook delivers for every repo in the project, these never get a review, @mentions included, while merge/decline/delete of a PR reviewed earlier is still recorded; a repo named explicitly in a `repos:` claim is never excluded), `exclude_source_branches` and `exclude_target_branches` (branch name globs, case-insensitive, `*` crosses `/`, default empty: a PR from a matching source branch, e.g. `dependabot/*`, or into a matching target branch, e.g. `release/*`, gets no automatic review and no comment, an @mention still works; an excluded repo wins); a field left out stays, a list given replaces the whole list, `[]` clears it, `false` turns the PR description or tasks off. Both need only the team secret. Changes take effect immediately, no redeploy.

| Claim | Webhook | New repo in the project |
|---|---|---|
| `{"key": "PLAT"}` — whole project | one **project** webhook (Bitbucket Data Center 8.8+), fires for every current and future repo | covered automatically, nobody does anything |
| `{"key": "INFRA", "repos": [...]}` — selected repos | one **repo** webhook per listed repo (for a project shared between teams) | team admin runs `grant-bot` with the new repo in `projects` |

Whether the bot can also comment is proven by the first review; `grant-bot` covers both.

**Several noergler instances (intg next to prod).** Hooks are matched by name *and* URL. A `noergler` hook pointing at another instance is reported as `foreign` by `status`, makes `onboard` fail on that target, and is never pruned or removed; onboard the second instance with `"name": "noergler-intg"`. Moving an instance to a new hostname: `remove` against the old instance while it still runs, then `grant-bot` against the new one.

**Known limitation — secret-only drift.** Bitbucket's webhook API does not return the stored secret, so the service cannot detect when *only* the secret has changed. After rotating a team's webhook secret, `remove` and then `grant-bot`.

### Manual setup (fallback)

In Bitbucket Server, go to **Project settings > Webhooks** (whole project) or **Repository settings > Webhooks** (single repo) **> Create webhook**:
- **URL:** `https://<host>:8080/webhook/<team>`
- **Secret:** the value of the team's `TEAM_<SLUG>_WEBHOOK_SECRET`
- **Events:** `pr:opened`, `pr:from_ref_updated`, `pr:comment:added`, `pr:comment:deleted`, `pr:merged`, `pr:declined`, `pr:deleted`

All webhook requests must include a valid `X-Hub-Signature` header (HMAC-SHA256). Requests with missing or invalid signatures are rejected.

## Customization

### Review prompt

Edit `backend/internal/prompts/review.txt` to change the review focus or output format. The prompt template uses `{files}` and `{repo_instructions}` as placeholders. The prompts are compiled into the binary, so a change ships with the next release; run the evals on it first.

### Prompt layout

Both `review.txt` and `mention.txt` in `backend/internal/prompts/` are ordered deliberately:

1. **Stable prefix** — role, rules, output format, examples, and prompt-injection guardrails. No placeholders, identical on every call.
2. **Per-repo block** — `{repo_instructions}` (the `AGENTS.md` content), then `{blocking_rules}` (its `[blocking]` lines, read by code). Stable across all PRs in the same repo.
3. **Per-PR block** — `{ticket_context}` and finally `{files}` (or `{diff}` + `{question}` in the mention template).

Three reasons this matters, and they all push the same layout:

- **Prompt cache reuse** — models before GPT-5.6 match on the longest stable prefix, so the stable portion is read from cache on a following call. GPT-5.6 and later (the Sol models) cache only up to the end of a message: a review is one user message whose tail differs per PR, so its stable head is never read there. What still hits is a call that continues an earlier request (the Almanach note, a tool round).
- **"Lost in the middle"** — long-context LLMs recall the start and end of a prompt better than the middle. Putting the diff (the thing the model must reason about) at the very end of the context gives it the strongest recall.
- **KV-cache eviction on very long contexts** — some long-context implementations evict middle tokens first under pressure. Stable rules at the top are cheap to lose; the diff at the bottom stays intact.

If you edit the templates, preserve this ordering: keep new stable rules above the guardrail section, and any new per-PR placeholders below it, right before `{files}` / `{diff}`.

### AGENTS.md

Drop an `AGENTS.md` file in the repository root to provide project-specific review guidelines. `AGENTS.md` is the cross-tool standard most coding agents read, so one file serves both; a team that prefers another name sets `agents_md_name` (e.g. `REVIEW.md`) through `PUT /teams/<team>/settings`, and everything below then applies to that name. noergler automatically picks it up from the PR source branch (falling back to the target branch) and injects the content into the review prompt. Use it to tell the reviewer about project conventions, forbidden patterns, or areas to focus on.

By default, reviews are **gated** on the presence of `AGENTS.md` — without one, noergler skips the review and posts a short summary comment explaining why. A team that wants no project rules commits an empty `AGENTS.md`: the review then runs on general rules only, and its footer says so. To review PRs without an `AGENTS.md`, set `REVIEW_REQUIRE_AGENTS_MD=false`.

The review summary reports how many tokens `AGENTS.md` consumes against a configurable soft limit (`REVIEW_AGENTS_MD_WARN_TOKENS`, default `4000`). When the file exceeds that limit, the summary flags it as a **context bloat** risk so you know to trim it. Reviews still run either way — this is a warning, not a hard cap.

#### Blocking rules

Start a rule's line with `[blocking]`, after a list marker (`-`, `*`, `+`, `1.`) if any, to make its violation hold the merge:

```markdown
- [blocking] Controllers never access the database directly; every query goes through a service.
```

A finding the model says violates such a rule is posted as a Bitbucket **task** on its line instead of a comment. With the repository's merge check "incomplete tasks" on, the PR cannot merge until the task is resolved: by the author (who may also resolve it to merge anyway), or by noergler once a push fixes the violation, a fix noergler committed on request included. Without that merge check a task is only a marked comment.

- Meant for rules only a reviewer can judge. Something code can check belongs in CI; a dependency on a SNAPSHOT version already gets its own task, do not mark that rule again.
- Probabilistic: the model may miss a violation. Code only decides which rules block and whether a claim is strong enough (severity `issue`, confidence at least 90); a weaker claim is posted as a normal comment, never dropped.
- At most 10 marked rules per review, the root's first, then those of `AGENTS.md` files in subdirectories (the rest stay normal guidelines, and a task already open under one stays open), and 3 tasks per review (the rest are comments that name the rule).
- The root `AGENTS.md`'s rules come from the PR's **target branch**: a rule takes effect once it is merged there, and a PR cannot lift it by editing `AGENTS.md` itself. A rule may wrap over indented lines.
- An `AGENTS.md` in a subdirectory may mark rules too. They hold only for files in or below that directory, and are read from the PR itself, so a PR that edits such a file can add or lift its rules.
- Removing the marker or the rule resolves its open tasks on the next review; so does rewording it (re-wrapping does not), since a task belongs to the rule's text. A violation the reworded rule still covers becomes a task again. A task stays open while any `AGENTS.md` that could hold its rule cannot be read.
- The team switch `create_tasks` and the instance's `REVIEW_CREATE_TASKS` turn tasks off; findings are then normal comments.

## Running tests

The Go module lives in `backend/`; `scripts/` and the docs stay at the repo root.

```bash
cd backend
gofmt -l .                 # must print nothing
go vet ./...
go test -race ./...
```

Store tests need a database and are skipped without one. `make check` starts
the Postgres of `ship.yaml` and sets `SHIP_TEST_DSN`; by hand:

```bash
docker compose up -d postgres
cd backend
SHIP_TEST_DSN=postgres://noergler:changeme@localhost:5432/noergler?sslmode=disable \
  go test -race ./internal/store/...
```

End to end against fake Bitbucket, Jira, gateway and riptide, from the repo
root:

```bash
./scripts/smoke.sh      # boots serve, replays a signed webhook, reports what was posted
```

The gate (build, lint, tests, coverage floor and patch coverage), configured in
`ship.yaml` and run by [ship](https://github.com/trick77/ship):

```bash
make hooks   # once per clone: the pre-push hook runs the gate
make check   # the gate by hand
```

CI runs the same on every pull request.

---

## Deployment notes

### Deploying the image

The image is `ghcr.io/trick77/noergler`, built and pushed on merge to master.
It is the whole deployment contract; how the environment reaches it is the
deployment's business.

- `CMD` serves on port 8080. `/healthz` is the liveness probe (always 200), `/readyz` the readiness probe (503 while no team is enabled). Both answer a loopback caller only: an HTTP probe from the kubelet gets `404` and the pod never becomes ready. Probe with the binary instead, which dials its own listener. The image is distroless and runs as nonroot (uid 65532); its `HEALTHCHECK` is `/noergler -healthcheck`.

  ```yaml
  livenessProbe:
    exec:
      command: ["/noergler", "-healthcheck"]
  readinessProbe:
    exec:
      command: ["/noergler", "-readycheck"]
  ```
- Every error body is `{"error": "..."}`; the `409` of `POST /onboard/{team}` adds `conflict` (`target`, `team`).
- `["/noergler","migrate"]` runs the migrations; run it before the app starts
  (init container or equivalent). Nothing creates the schema at runtime, and
  `serve` never migrates.
- `/noergler evals -team <slug>`, by `exec -i` in the running container with a
  gateway key of its own on stdin, scores the review prompt on that team's model
  and shows the run on the dashboard's Evals
  page. It costs real calls; limits and the way into the repository are in
  [EVALS.md](EVALS.md#a-run-on-the-instance).
- `POST /onboard/{team}`, `GET /teams/{team}`, `PUT /teams/{team}/settings` are the team self-service (see [Webhook setup](#webhook-setup)); onboarding needs `NOERGLER_PUBLIC_URL`.
- `GET /api/docs` is that API's reference page, `GET /api/openapi.yaml` the spec behind it. Both are unauthenticated: the contract is not a secret, and it exists whether or not the dashboard is wired.
- `TEAMS_CONFIG` points at the mounted `teams.yaml`; secrets arrive as environment variables named in that file.
- Corporate CA: mount the trusted bundle and point `SSL_CERT_FILE` at it. No
  setting of ours is involved: Go's `crypto/x509` reads it when building the
  system pool.
- One replica only: the review queue is a single in-process worker behind an inference lock.
- `GOMEMLIMIT=1500MiB` is set in the image against a 2 Gi pod. RSS after
  startup and tokenizer warm-up is around 40 MiB; `scripts/smoke.sh` prints it.

## Health check

```
GET /healthz → ok
GET /readyz  → {"status": "ok"}, or 503 {"status": "unavailable", "check": "teams"}
```

## Metrics

Noergler does **not** expose metrics directly. Add a `riptide:` block to a team
(see [Optional: forward review-cost events to riptide](#optional-forward-review-cost-events-to-riptide))
to forward LLM finops (model, tokens, cost)
to a [riptide](https://github.com/trick77/riptide) collector — all dashboards,
SQL queries, and DORA/SPACE rollups live there alongside delivery metrics from
Bitbucket / ArgoCD / CI.

The dashboard's own Metrics page takes `?team=<slug>` (`/metrics?days=30&team=<slug>`, the link a cost answer carries): it scrolls to the "by team" table and marks that team's row. It is not a filter; an unknown slug shows the page as without it.

## Project structure

```
backend/
  cmd/noergler/        # serve, migrate, evals, version
  cmd/evals/           # scores the review prompt against a seeded-bug corpus
  internal/
    api/               # webhook, onboarding and team self-service routes
    review/            # review orchestrator (diff -> LLM -> comments)
    inference/         # llmwire client, prompt assembly, response parsing
    diff/              # hunk parsing, context expansion, cross-file references
    bitbucket/         # Bitbucket Server REST client
    jira/              # ticket fetching and acceptance-criteria checks
    store/             # Postgres access and migrations
    teams/             # per-team config, claims, runtime
    riptide/           # optional outbound cost emitter
    render/            # summary and comment markdown
    prompts/           # the model prompts, compiled in (go:embed)
scripts/               # smoke script and fakes (outside the module)
http/                  # IntelliJ HTTP client requests for the team self-service
```

## Licence

MIT. See [LICENSE](LICENSE).
