# Configuration

Two layers.

The **instance layer** is environment variables: everything shared by all teams,
plus the defaults a team may override. The **team layer** is `teams.yaml`: one
block per team, holding what is that team's own (its projects, its gateway key,
its webhook secret, its riptide endpoint).

No secret goes in `teams.yaml`. A `*_env` key names the environment variable
that holds the value.

`.env.example` is the working reference for the instance layer: a live line is
required, a commented line is optional and shows its default. This document
explains what the values mean and what happens when they are wrong.

## 1. Instance layer (environment variables)

Every fault is collected and reported at once, and any one aborts startup. A
variable set to blank counts as unset (its default), except where a row says
blank turns the setting off. Booleans take `true`/`false`, `1`/`0`, `yes`/`no`
or `on`/`off` in any case; anything else is a startup error, never a silent
`false`. Numbers likewise.

### Required

| Variable | Meaning |
| --- | --- |
| `BITBUCKET_URL` | Base URL of the Bitbucket Server instance. |
| `BITBUCKET_TOKEN` | HTTP access token of the shared service account. Needs to read repositories and write comments; project admin is **not** needed (self-service onboarding uses the caller's own token instead). |
| `BITBUCKET_USERNAME` | The service account's name. It doubles as the `@mention` trigger of every team on the shared bot: a comment containing `@<BITBUCKET_USERNAME>` reaches noergler. A team that pushed its own bot is mentioned as that bot instead (section 5). |
| `LLMWIRE_LITELLM_BASE_URL` | Host of the OpenAI-compatible gateway endpoint. llmwire appends `/chat/completions`, or `/responses` for a profile on that protocol (gpt-6.1-sol, gpt-6.2-sol). Every call streams, and a streamed call's cost rides its usage object only: LiteLLM needs `litellm_settings.include_cost_in_streaming_usage: true`, or every call is unpriced and the per-PR cap never applies (the boot log warns "not priced by the gateway"). |
| `LLMWIRE_LITELLM_MODELS` | `<profile>=<alias>,...`: which llmwire profiles the gateway serves, and the alias each is listed under. See "Models and aliases" below, it is the one setting most likely to be wrong. |
| `OPENAI_MODEL` | Default model as an llmwire **profile id** (`gpt-5.5`), never a gateway alias. Must appear in `LLMWIRE_LITELLM_MODELS`. Teams may override it. |
| `DATABASE_URL` | PostgreSQL DSN. |
| `JIRA_URL` | Base URL of the Jira instance. |
| `JIRA_TOKEN` | Token of a single read-only Jira user; used to fetch tickets for the acceptance-criteria check. |
| `NOERGLER_SECRETS_KEY` | 32 bytes hex (`openssl rand -hex 32`). Seals the Bitbucket and Jira tokens teams push themselves (section 5). Required even before any team pushes one. Never change it once one has: a different key aborts startup. |

### Teams

| Variable | Default | Meaning |
| --- | --- | --- |
| `TEAMS_CONFIG` | `teams.yaml` | Path to the teams file. noergler does not start without a readable one. |

Per-team secrets are referenced from `teams.yaml` through `*_env` keys. The
names are yours; the convention is the slug uppercased with `-` turned into `_`:

```
TEAM_PLATFORM_WEBHOOK_SECRET=      # required per team: openssl rand -hex 32
TEAM_PLATFORM_OPENAI_API_KEY=      # required per team: the team's key on the gateway
TEAM_PLATFORM_RIPTIDE_TOKEN=       # only when the team has a riptide: block
TEAM_PLATFORM_ALMANACH_TOKEN=      # only when the team has an almanach: block; the team's bearer at Almanach, as its operator issued it
```

### Instance defaults, overridable per team

Everything here is a default a team block may replace.

| Variable | Default | Meaning |
| --- | --- | --- |
| `REVIEW_AUTO_REVIEW_AUTHORS` | *(empty)* | Comma-separated author names. Empty reviews every author. |
| `REVIEW_IGNORE_AUTHORS` | *(empty)* | Never auto-reviewed (CI and dependency bots). Wins over the list above. |
| `REVIEW_IGNORE_AUTHOR_GLOBS` | `*renovate*` | Not a team default: author-name globs, case-insensitive, `*` crosses `/`, ignored by every team on top of its own `ignore_authors`, existing teams included. No team can lift it; an @mention still reviews. Blank turns it off. |
| `REVIEW_CREATE_TASKS` | `true` | Not a team default: whether noergler may touch Bitbucket tasks at all (the SNAPSHOT task and a blocking rule's, team switch `create_tasks`). `false` is off for every team: no task is posted, read or resolved, an open one stays, a blocking finding is a plain comment. |
| `REVIEW_EXCLUDE_REPOS` | `*-infra` | Repo-slug globs a team's project webhook delivers but noergler ignores. Seeds each team once. Blank turns it off. |
| `REVIEW_EXCLUDE_SOURCE_BRANCHES` | *(empty)* | Source-branch globs (`dependabot/*`), case-insensitive, `*` crosses `/`. Never auto-reviewed; an @mention still works. Seeds a team the DB does not know yet; every existing team keeps its stored list (empty after the upgrade), change it with `PUT /teams/<team>/settings`. |
| `REVIEW_EXCLUDE_TARGET_BRANCHES` | *(empty)* | The same on the target branch (`release/*`), same seeding. |
| `REVIEW_MAX_COMMENTS` | `25` | Cap on inline comments per review. |
| `REVIEW_MAX_FILE_LINES` | `1000` | Files longer than this are reviewed without full file content. |
| `REVIEW_DIFF_EXTRA_LINES_BEFORE` | `3` | Context lines added before each hunk. |
| `REVIEW_DIFF_EXTRA_LINES_AFTER` | `2` | Context lines added after each hunk. |
| `REVIEW_DIFF_MAX_EXTRA_LINES_DYNAMIC_CONTEXT` | `10` | How far above the window to search for the enclosing definition. |
| `REVIEW_DIFF_ALLOW_DYNAMIC_CONTEXT` | `true` | Extend context to include the enclosing function or class. |
| `REVIEW_TICKET_COMPLIANCE_CHECK` | `true` | Evaluate the PR against the Jira ticket's acceptance criteria. |
| `REVIEW_REQUIRE_AGENTS_MD` | `true` | Skip the review, with a summary saying why, when the repo has no `AGENTS.md`. An empty file counts as present. |
| `REVIEW_AGENTS_MD_WARN_TOKENS` | `4000` | Warn in the summary above this size. |
| `REVIEW_AGENTS_MD_MAX_TOKENS` | `7000` | Skip the review above this size. |
| `REVIEW_AGENTS_MD_CUSTOM_LINK` | *(empty)* | Extra link in the "too large" summary: `[Title](URL)` or a bare URL. |
| `REVIEW_OPT_OUT_BRANCH_KEYWORD` | `noergloff` | Substring in the source branch name that skips the review. Blank turns it off. |
| `REVIEW_MAX_PR_COST_USD` | `5.00` | Once a PR's accumulated cost (reviews, replies, Q&A) reaches this, everything stops on it, `@mention` included. Must be greater than 0. |
| `REVIEW_DISPUTE_SIGNAL_WINDOW_DAYS` | `30` | How long one dispute of a finding counts toward its dispute signal (1 to 365). See HOW_IT_WORKS, dispute signals. |
| `REVIEW_DISPUTE_SIGNAL_THRESHOLD` | `3` | Distinct PRs inside the window, disputing a finding for the same project-wide reason, at which the finding-thread answer proposes an AGENTS.md bullet (2 to 20). |
| `REVIEW_LANGUAGE` | `de` | `de` or `en`: the language of everything noergler posts. A user's own choice (`@noergler english` / `@noergler deutsch`) wins for their PRs and their questions. Prompts, logs and enums stay English. |
| `JIRA_ACCEPTANCE_CRITERIA_PREFIXES` | `AC,AK,Acceptance Criteria,Acceptance Criterion,Akzeptanzkriterium,Akzeptanzkriterien,DoD,Req` | Prefixes that mark an acceptance-criteria line in a ticket. Matched at a word boundary. Blank turns it off. |
| `OPENAI_REASONING_EFFORT` | unset | Unset: the model's balanced level, from its llmwire profile. Set: a level the profile lists, checked at team startup before any request; one it does not list disables the team and the error names the accepted ones. The level sent is part of every run's model label. |
| `OPENAI_CONTEXT_WINDOW` | `0` | `0` takes `max_input_tokens` from the gateway's `/v1/models`, else the llmwire profile's context less its max output. Required when the gateway lists no window and the profile names no context; set it also when the endpoint enforces a lower cap than either says. |

### Instance only

Not overridable in a team block. Naming one there disables the team.

| Variable | Default | Meaning |
| --- | --- | --- |
| `BITBUCKET_MAX_DIFF_BYTES` | `0` | Bytes per PR or compare diff; `0` is unlimited. Over it the PR is skipped, so set it only on a pod too small to rely on `GOMEMLIMIT`. A diff's size is mostly files the review discards. |
| `BITBUCKET_MAX_FILE_BYTES` | `1048576` | 1 MiB per file fetched for context. |
| `BITBUCKET_DISPLAY_NAME_PATTERN` | `Last First (CODE)` | RE2 pattern on the Bitbucket `displayName` with a named group `first` (`last` optional); a finding reply may address the author by it. The default, `^(?P<last>.+?)[\s\p{Zs}]+(?P<first>[\pL\pM'-]+)[\s\p{Zs}]*\(`, takes the last word before the bracket: `Saner Jan (SJH)` is Jan, `Van Simpson Brian-David (BFD)` is Brian-David, but an unhyphenated double first name gives the second (`Saner Jan Peter (SJP)` is Peter). No round bracket, no name (`[SJH]` does not count). A name in one case is title-cased (`SANER JAN` is Jan, `MCKAY` is Mckay); mixed case is kept. A `First Last` directory overrides it, e.g. `^[\s\p{Zs}]*(?P<first>[\pL\pM'-]+)`. Blank = off. A bad pattern or one without `first` aborts boot. |
| `CONTEXT_WINDOW_HEADROOM_TOKENS` | `16000` | Trust-curve headroom. |
| `CONTEXT_TRUST_THRESHOLD` | `256000` | Window size trusted in full. |
| `CONTEXT_TRUST_TAIL` | `0.5` | Fraction of the window beyond the threshold that counts. |
| `REVIEW_INFERENCE_CONCURRENCY` | `6` | Inference calls in flight process-wide. Bitbucket work stays on the single worker whatever this is; only the gateway call overlaps. |
| `REVIEW_INFERENCE_CONCURRENCY_PER_TEAM` | `2` | Inference calls in flight for one team, nested inside the global cap so one team's burst cannot take every slot. Must not exceed it. |
| `REVIEW_INFERENCE_CALL_TIMEOUT` | `10m` | Wall-clock cap on one gateway call, a duration with a unit (`10m`, `600s`; a bare number aborts startup). At least `1m`: the timeout notice quotes it in whole minutes, rounded down. Every call streams, so a gateway timeout on silence (300 s at LiteLLM) only cuts a stream that stops sending; the wait for the first byte and any silence after it are bounded at 4m30s apart from this cap, under the gateway's 300 s, and a timeout notice quotes whichever bound fired. `evals` reads it as well. Shutdown drains every review in flight, and that drain is prepare + pool wait + this cap + posting (a Q&A tool loop up to four calls of it): the pod's termination grace period has to follow. |
| `ALMANACH_NOTE_MAX_CHARS` | `24000` | Runes of prose in an Almanach note (the summary, every item's name and text, a bugfix's symptom and cause; not paths, not the JSON) over which the whole note is dropped, never truncated. The one ceiling on the note's prose: items are documentation and have no length cap of their own, only a count. Must be greater than 0. |
| `SECURITY_SCAN_START` | `02:00` | When the daily security scan day begins, `HH:MM` 24h with two digits each side (`2:00`, `24:00` abort startup), in the process's local time. The scan is off per team by default; a team switches it on with `security_scan: true` on `PUT /teams/{team}/settings`, never in `teams.yaml`. |
| `SECURITY_SCAN_MAX_CALLS_PER_DAY` | `3` | Scan calls per team and scan day; each chunk may add at most one judge call on top. Must be greater than 0. |
| `SECURITY_SCAN_CHUNK_TOKENS` | `150000` | Tokens of repository content per scan call, counted as rendered into the prompt (file heading and line numbers included), capped at run time to what the team's model takes. Must be greater than 0. |
| `SERVER_HOST` | `0.0.0.0` | Listen address. |
| `SERVER_PORT` | `8080` | Listen port. |
| `NOERGLER_PUBLIC_URL` | *(empty)* | This instance's base URL, reachable by Bitbucket and by reviewers' browsers. `POST /onboard/{team}` writes webhooks to it, and each summary footer links the run's dashboard page under it. Empty disables both. |
| `LOG_LEVEL` | `INFO` | `DEBUG`, `INFO`, `WARNING` (or `WARN`), `ERROR`, any case. Anything else aborts startup. |
| `NOERGLER_ENV` | `dev` | The `env` field on every log record. |

The two body caps are enforced while streaming, not after the body is in
memory: one diff is held several times over (raw, split per file, rendered into
the prompt, and as token ids).

### Models and aliases

The single most common misconfiguration.

`OPENAI_MODEL` and a team's `inference.model` are llmwire **profile ids**. The
gateway knows its own **aliases**. `LLMWIRE_LITELLM_MODELS` maps between them:

```
LLMWIRE_LITELLM_MODELS=gpt-5.5=ai-gateway-gpt-5.5
OPENAI_MODEL=gpt-5.5
```

A profile that is **not** listed there is disabled at startup, deliberately:
llmwire would otherwise route it to `api.openai.com` instead of your gateway.

The context window is resolved per team from the gateway's `/v1/models`, read
for the **alias**, and must be at least 900,000 tokens. noergler reviews a PR
in a single call. A gateway that lists no usable `max_input_tokens` leaves it
to the llmwire profile: its context less its max output, the input the model
accepts (922,000 for `gpt-5.5`). `OPENAI_CONTEXT_WINDOW` overrides both.

## 2. Team layer (`teams.yaml`)

See `teams.example.yaml` for a fully commented file. The minimum:

```yaml
teams:
  - slug: payments
    webhook_secret_env: TEAM_PAYMENTS_WEBHOOK_SECRET
    projects:
      - key: PAY
    inference:
      api_key_env: TEAM_PAYMENTS_OPENAI_API_KEY
```

| Key | Required | Meaning |
| --- | --- | --- |
| `slug` | yes | `[a-z0-9-]`, unique. It is the webhook path (`/webhook/payments`), the `team_slug` column and the `team=` log field. |
| `webhook_secret_env` | yes | Env var holding this team's HMAC secret. |
| `inference.api_key_env` | yes | Env var holding this team's gateway key. |
| `projects` | no | A **seed** only: project keys and repo slugs the team claims, written to the database on first start. |
| `inference.model`, `inference.reasoning_effort`, `inference.context_window` | no | Override the instance default. |
| `review.*` | no | Override any `REVIEW_*` default. |
| `jira.acceptance_criteria_prefixes` | no | Override the instance prefixes. |
| `riptide.url`, `riptide.token_env` | no | Present means FinOps forwarding is on. Both required together. |
| `almanach.url`, `almanach.token_env` | no | Present means every review round writes an Almanach note and each merge forwards it (HOW_IT_WORKS.md, "Almanach feed"). Both required together; absent, no note call is made. The token is the team's identity at Almanach. |

Decoding is strict: an unknown key disables that team, and only that team.

`projects:` seeds the database once. After the first start the claims live in
`team_claims`, which is what ownership is checked against, and the yaml is no
longer consulted for them. Teams change their claims through
`POST /onboard/{team}`, not by editing the file. A seed that collides with
another team's existing claim disables only the seeding team.

## 3. What can go wrong, and what it affects

The rule: **one team's fault disables that team only. A shared-layer fault stops
the service.**

| Fault | Effect |
| --- | --- |
| Unreadable or invalid `teams.yaml` | Startup aborts. It is the shared layer. |
| Unknown key in a team block | That team is disabled. `team_disabled team=<slug> reason=...` |
| Team's model missing from `LLMWIRE_LITELLM_MODELS` | That team is disabled, rather than being routed to the vendor's own host. |
| Gateway lists a window below 900K for the alias, or lists none and the profile's input (context less max output) is below 900K or unset | That team is disabled. Set `OPENAI_CONTEXT_WINDOW` if the real limit is higher. |
| Model cannot reason, lacks strict JSON-schema output, or does not list the configured `reasoning_effort`, or that level switches reasoning off, or no level is set on a model that reasons only when asked and names no balanced level | That team is disabled, from its llmwire profile and before any request. The error names the valid choices. |
| Team's riptide ping returns 401 | That team is disabled. Any other riptide error is a warning; the Teams page shows riptide as failing until a rollup goes through. |
| A rollup fails after startup | The team stays up; the rollup is lost. The Teams page shows riptide as rejected on a 401/403 (every rollup is lost until the token is fixed), else as failing, until the next rollup goes through. |
| Team's Almanach ping returns 401 | That team is disabled. Any other Almanach error is a warning; reviews run and the notes wait. The Teams page shows Almanach as rejected on a 403, else as failing, until a note goes through. |
| A note fails to reach Almanach | The team stays up; the note stays pending and goes with the team's next merge. Nothing is lost unless the token stays rejected. The Teams page shows Almanach as rejected on a 401/403, else as failing, until the next note goes through. |
| Missing per-team secret env var | That team is disabled. |
| `NOERGLER_SECRETS_KEY` missing, malformed, or not the key the stored team tokens were sealed with | Startup aborts. The key is shared layer. (A changed key with no team token stored yet only resets the key check.) |
| A team's own Bitbucket token rejected, unreadable, or belonging to another account than its username | That team stays up and is **not** disabled: its webhooks are acknowledged and not processed, the Teams page shows the state, and the team heals itself by pushing a working token. No other team is affected. |
| A team's own Jira token rejected or unreadable | The team's reviews run without the ticket check and the summary says so; the Teams page shows it. |
| Database or Bitbucket unreachable at startup, or `JIRA_URL` malformed | Startup aborts, after reporting every failing check rather than only the first. |
| Jira unreachable or rejecting the token at startup | A warning; startup goes on. |
| Jira unreachable, failing or timing out during a review | The review runs without the ticket check (with the subtask alone when only its parent failed) and its summary says so. No retry: the next review asks Jira again. |
| Jira ticket missing during a review (404, also what Jira answers for a ticket the account may not see) | Not an error. The key came off a branch name and may be noise. |
| Gateway does not price a call | The review proceeds and the run is stored with a NULL cost. Cost fails open. |

`teams_ready enabled=[...] disabled=[...]` is logged once at startup and is the
line to alert on, along with `team_disabled`.

## 4. Webhooks

One webhook per team, pointing at `POST /webhook/<slug>`, secured with that
team's secret.

Team identity is the **webhook path plus that team's HMAC secret plus the
ownership check**. The payload's `project.key` alone is never trusted: the
authenticated slug decides. A signed delivery for a repository the team does not
claim is ignored.

Events: `pr:opened`, `pr:modified`, `pr:from_ref_updated`, `pr:merged`,
`pr:declined`, `pr:deleted`, `pr:comment:added`, `pr:comment:deleted`.

`POST /onboard/{team}` sets the webhook up for a team's targets, using the
caller's own Bitbucket token (`X-Bitbucket-Token`) to prove project admin per
target. See `http/` for ready-made requests.

## 5. Secrets

`teams.yaml` holds no secrets, only the names of environment variables. The
webhook secret is per team; generate one with `openssl rand -hex 32`.

The Bitbucket token in `BITBUCKET_TOKEN` is the shared bot's and needs no admin
rights. The admin token used for onboarding is the caller's, passed per request
in `X-Bitbucket-Token`, never logged and never stored.

### A team's own bot and Jira token

A team may replace the shared Bitbucket bot and Jira user with its own, without
the admin: `PUT /teams/{team}/credentials` with the team's webhook secret as
bearer (contract and examples: `GET /api/docs`, `http/5-credentials.http`).
Everything else about the team stays in `teams.yaml` and the env.

- Own Bitbucket token = own bot. Comments post as it, and the team mentions it as
  `@<its username>`; the shared bot's `@` no longer reaches that team. The
  username is pushed with the token and checked against the account Bitbucket
  names (`X-AUSERNAME`, else the applinks whoami servlet); a Bitbucket that
  names none is refused.
- Each part is proven against Bitbucket or Jira before anything is stored;
  takes effect immediately; `DELETE /teams/{team}/credentials/{kind}` goes back.
- Stored in Postgres (`team_credentials`), AES-256-GCM under
  `NOERGLER_SECRETS_KEY`, bound to the team and kind. Never logged, never
  returned; `GET /teams/{team}` and the Teams page show which account is in use
  and a fixed status (`ok`, `rejected`, `unreachable`, `undecryptable`,
  `username_mismatch`), never a reason.
- After switching bots the team runs `grant-bot` (`POST /onboard/{team}`), which
  now grants the new bot. Summaries the old bot posted are reposted, since only
  their author may edit them.
- Losing the key loses the stored tokens: empty `team_credentials` and have the
  teams push again.

## 6. Where the files go

| Path | What |
| --- | --- |
| `teams.yaml` | Team layer. Mounted read-only at `/app/teams.yaml` in the container. |
| `.env` | Instance layer for compose. Never committed. |

## 7. Database

PostgreSQL. Migrations are embedded in the binary and applied by a separate
subcommand:

```
noergler migrate
```

It is the init container in a deployment and never runs from `serve`. It is
idempotent, guarded by an advisory lock, and applies files in filename order.
`serve` refuses to start while any migration is pending.

The schema records **runs**, not accumulators: per-PR totals are aggregates over
`review_runs`, and a PR's cost is NULL until at least one run is priced.
