#!/usr/bin/env bash
# scripts/smoke.sh: build, migrate, start serve with a two-team config (one bad
# block), hit the probes, the teams API and a signed webhook replay, stop;
# then switch the security scan on, restart, run one scan day end to end,
# stop, print the log lines.
# Needs a Postgres: `docker compose up -d postgres` or DATABASE_URL.
set -euo pipefail
cd "$(dirname "$0")/.."
# Explicit template: bare mktemp on macOS ignores TMPDIR (sandboxes deny /var/folders).
tmp=$(mktemp -d "${TMPDIR:-/tmp}/smoke.XXXXXX")
pid=""
fakes_pid=""
# The server dies with the script, even when the reader of our output goes
# away first: a stale listener on the port would answer the next run.
cleanup() {
  # Under errexit a failed kill (server already gone) would end the trap
  # before the rm and turn a green run into exit 1.
  if [ -n "$pid" ]; then kill -TERM "$pid" 2>/dev/null || true; fi
  if [ -n "$fakes_pid" ]; then kill -TERM "$fakes_pid" 2>/dev/null || true; fi
  rm -r "$tmp" || true
}
trap cleanup EXIT

go build -C backend -o "$tmp/noergler" ./cmd/noergler
# By file, not by package: scripts/ is outside the module now, so `./scripts/fakes`
# finds no go.mod on a fresh clone. It is a single stdlib-only file, which go
# builds without a module.
go build -o "$tmp/fakes" scripts/fakes/main.go

# serve checks Bitbucket at startup, so it has to answer. Jira down only
# warns; the fake answers its startup check, tickets 404 (not readable).
fakes_port=${FAKES_PORT:-18099}
"$tmp/fakes" -addr ":$fakes_port" > "$tmp/fakes.log" 2>&1 &
fakes_pid=$!
for _ in $(seq 50); do
  curl -sf -o /dev/null "localhost:$fakes_port/rest/api/2/myself" && break
  sleep 0.1
done
# A slug and a project key of their own per run. The script replays one fixed
# PR, and a row left by an earlier run would make the reviewer skip it as
# already reviewed. A shared Postgres is the normal case here, so the run
# claims its own names rather than deleting anyone else's rows.
run=$$
team="platform-$run"
project="PROJ$run"
cat > "$tmp/teams.yaml" <<EOF
teams:
  - slug: $team
    webhook_secret_env: TEAM_SMOKE_WEBHOOK_SECRET
    projects: [{key: $project}, {key: ${project}NOREAD}]
    inference: {api_key_env: TEAM_SMOKE_OPENAI_API_KEY}
  - slug: payments-$run
    webhook_secret_env: TEAM_BROKEN_WEBHOOK_SECRET
    inference: {api_key_env: TEAM_BROKEN_OPENAI_API_KEY, base_url: nope}
EOF
# The fixture names PROJ; rewrite it to this run's key.
payload="$tmp/webhook.json"
sed "s/\"PROJ\"/\"$project\"/g" backend/internal/webhook/testdata/sample_webhook.json > "$payload"

port=${PORT:-18080}
dsn=${DATABASE_URL:-postgres://noergler:changeme@localhost:5432/noergler?sslmode=disable}
DATABASE_URL="$dsn" "$tmp/noergler" migrate > "$tmp/migrate.log" 2>&1 || { cat "$tmp/migrate.log"; exit 1; }
# One fixed key, never a fresh one per run: the DB is usually shared, and a
# credential sealed under another key aborts the next boot against it. The
# run also deletes every credential it pushes. A DB holding a local
# instance's credentials needs that instance's key here.
secrets_key=${NOERGLER_SECRETS_KEY:-5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a}
# The security scan day begins a minute ago, so the scan day running now is
# the one a scan-enabled serve picks on its first tick, without a knob. A run
# in the first minute after midnight wraps to 23:59: the day that began
# yesterday at 23:59 is still the one running. One reading of the clock, so
# hour and minute cannot straddle a change.
read -r now_h now_m <<< "$(date '+%H %M')"
scan_m=$((10#$now_m - 1)) scan_h=$((10#$now_h))
if [ "$scan_m" -lt 0 ]; then scan_m=59 scan_h=$(((scan_h + 23) % 24)); fi
scan_start=$(printf '%02d:%02d' "$scan_h" "$scan_m")
# TZ is passed on when set: the scan day is the process's local time, and
# serve must read the clock as this script does.
start_serve() {
  env -i PATH="$PATH" ${TZ:+TZ="$TZ"} \
    BITBUCKET_URL="http://localhost:$fakes_port" BITBUCKET_TOKEN=t BITBUCKET_USERNAME=bot \
    LLMWIRE_LITELLM_BASE_URL="http://localhost:$fakes_port" LLMWIRE_LITELLM_MODELS=gpt-5.5=ai-gateway-gpt-5.5 \
    OPENAI_MODEL=gpt-5.5 JIRA_URL="http://localhost:$fakes_port" JIRA_TOKEN=t \
    DATABASE_URL="$dsn" TEAMS_CONFIG="$tmp/teams.yaml" NOERGLER_SECRETS_KEY="$secrets_key" \
    TEAM_SMOKE_WEBHOOK_SECRET=s TEAM_SMOKE_OPENAI_API_KEY=k \
    SECURITY_SCAN_START="$scan_start" SECURITY_SCAN_MAX_CALLS_PER_DAY=1 \
    SERVER_PORT="$port" NOERGLER_PUBLIC_URL="http://localhost:$port" \
    "$tmp/noergler" serve > "$1" 2>&1 &
  pid=$!
  serve_log=$1
}
# A server that died, or that exits non-zero from the drain, fails the run,
# but only after its log is printed: under errexit a bare failed kill would
# end the script and the trap delete the log unread.
serve_failed=""
stop_serve() {
  local rc=0 failed=""
  kill -TERM "$pid" 2>/dev/null || failed="serve was not running at the end (crashed?)"
  wait "$pid" || rc=$?
  pid="" # reaped: the trap must not signal a pid the OS may have handed on
  if [ -z "$failed" ] && [ "$rc" -ne 0 ]; then
    failed="serve exited $rc after SIGTERM"
  fi
  if [ -n "$failed" ] && [ -z "$serve_failed" ]; then
    serve_failed=$failed failed_log=$serve_log
  fi
}
start_serve "$tmp/serve.log"
sleep 1

# RSS once the teams are up and the tokenizer is warm. The container sets
# GOMEMLIMIT=1500MiB against a 2Gi pod, so this is the number to watch: it is
# the floor a deployment starts from, before any PR is reviewed.
echo "RSS after warm-up: $(ps -o rss= -p "$pid" | tr -d ' ') KiB"

echo "GET /healthz: $(curl -s "localhost:$port/healthz")"
echo "GET /readyz: HTTP $(curl -s -o /dev/null -w '%{http_code}' "localhost:$port/readyz")"
echo "GET /nope: $(curl -s -H 'X-Request-Id: req-1' "localhost:$port/nope")"
echo "GET /teams/$team: $(curl -s -H 'Authorization: Bearer s' "localhost:$port/teams/$team")"

# A signed replay of the sample delivery: the only end-to-end proof that the
# route, the HMAC, the ownership check and the queue are wired together.
echo "POST /webhook/$team (signed): $(PORT="$port" TEAM="$team" SECRET=s scripts/replay.sh "$payload" pr:opened)"
# A Q&A mention: the fake gateway asks for pr_status once, then answers with
# what the tool returned, so the log shows the staged tool loop end to end.
mention="$tmp/mention.json"
sed -e 's/"eventKey": "pr:opened"/"eventKey": "pr:comment:added"/' -e '$d' "$payload" > "$mention"
printf '%s\n' ',  "comment": {"id": 900, "text": "@bot why was this PR reviewed?", "author": {"name": "jan.username", "slug": "jan.username", "displayName": "Jan"}}' '}' >> "$mention"
sleep 1
echo "POST /webhook/$team (mention): $(PORT="$port" TEAM="$team" SECRET=s scripts/replay.sh "$mention" pr:comment:added)"
# Draft -> ready: the handoff to humans. The fake serves the review's inline
# comments with no threadResolved, so they count as open and the summary
# gets the handoff banner (log: "N of M noergler threads open"; the JSON log
# escapes the arrow before it as >, so grep for the words).
ready="$tmp/ready.json"
sed -e 's/"eventKey": "pr:opened"/"eventKey": "pr:modified"/' -e '$d' "$payload" > "$ready"
printf '%s\n' ',  "previousDraft": true' '}' >> "$ready"
sleep 1
echo "POST /webhook/$team (draft -> ready): $(PORT="$port" TEAM="$team" SECRET=s scripts/replay.sh "$ready" pr:modified)"
# Stop by command, a push that must skip as stopped, then a resume. Log:
# "reviews stopped by", "PR stopped by ... - skipping", "reviews resumed".
sed -e 's/@bot why was this PR reviewed?/@bot Höre auf, diesen PR zu beobachten/' -e 's/"id": 900/"id": 903/' "$mention" > "$tmp/stop.json"
sleep 1
echo "POST /webhook/$team (stop): $(PORT="$port" TEAM="$team" SECRET=s scripts/replay.sh "$tmp/stop.json" pr:comment:added)"
sed -e 's/"eventKey": "pr:opened"/"eventKey": "pr:from_ref_updated"/' "$payload" > "$tmp/push.json"
sleep 1
echo "POST /webhook/$team (push while stopped): $(PORT="$port" TEAM="$team" SECRET=s scripts/replay.sh "$tmp/push.json" pr:from_ref_updated)"
sed -e 's/@bot why was this PR reviewed?/@bot review/' -e 's/"id": 900/"id": 904/' "$mention" > "$tmp/resume.json"
sleep 1
echo "POST /webhook/$team (resume): $(PORT="$port" TEAM="$team" SECRET=s scripts/replay.sh "$tmp/resume.json" pr:comment:added)"
echo "POST /webhook/$team (bad signature): HTTP $(curl -s -o /dev/null -w '%{http_code}' -X POST \
  -H 'X-Hub-Signature: sha256=deadbeef' --data-binary "@$payload" "localhost:$port/webhook/$team")"

# Onboarding, end to end. This is the surface that writes webhooks into a
# customer's Bitbucket with a human's admin token, and until now nothing but
# unit tests covered it. The fake keeps the hooks it is given, so the status
# call below reports on what the onboard call actually wrote rather than on a
# canned answer.
#
# Two headers on every call: the team's own webhook secret authenticates the
# caller, and X-Bitbucket-Token carries the admin token the writes go out on.
#
# The token goes in bare: the Bitbucket client prepends "Bearer " itself, so
# sending one here would reach the fake as "Bearer Bearer …" and be refused.
#
# The body goes through a file rather than an argument. Passed inline, curl
# received one --data argument per top-level key with the outer braces gone
# ('"action":"onboard"' and '"projects":[...]' as separate arguments), so the
# server decoded a bare string and answered 422. A file body sidesteps the
# quoting entirely and is readable besides.
onboard() {
  printf '%s' "$2" > "$tmp/onboard-body.json"
  curl -s -X POST \
    -H "Authorization: Bearer s" \
    -H "X-Bitbucket-Token: $1" \
    -H 'Content-Type: application/json' \
    --data-binary "@$tmp/onboard-body.json" "localhost:$port/onboard/$team"
}
echo "--- onboarding"
echo "onboard: $(onboard admin-token '{"action":"onboard","projects":[{"key":"'"$project"'"}]}')"
# status takes no projects: onboard.go rejects that combination with a 400.
echo "status: $(onboard admin-token '{"action":"status"}')"
# grant-bot against the project the bot cannot read. Onboarding grants only
# when the bot's own read fails, so this is the one target that reaches
# GrantUserPermission; on the readable project it would correctly do nothing.
echo "grant-bot: $(onboard admin-token '{"action":"grant-bot","projects":[{"key":"'"${project}NOREAD"'"}]}')"
echo "remove (dry run): $(onboard admin-token '{"action":"remove","projects":[{"key":"'"$project"'"}],"dry_run":true}')"
# The negative case. A non-admin token must get nowhere: onboarding proves
# admin rights by listing webhooks, so the listing refuses it and the status
# call cannot come back healthy.
echo "status (non-admin token): $(onboard not-admin '{"action":"status"}')"
# And no token at all is a 401 from the route itself, before Bitbucket is
# touched.
echo "status (no token): HTTP $(curl -s -o /dev/null -w '%{http_code}' -X POST \
  -H 'Authorization: Bearer s' -H 'Content-Type: application/json' \
  --data '{"action":"status"}' "localhost:$port/onboard/$team")"

# The team's own bot and Jira token. A revoked token is refused and changes
# nothing; the team bot takes over the @mention, the shared one stops
# answering for this team, and DELETE hands it back.
creds() {
  printf '%s' "$2" > "$tmp/creds-body.json"
  curl -s -X "$1" -H "Authorization: Bearer s" -H 'Content-Type: application/json' \
    --data-binary "@$tmp/creds-body.json" "localhost:$port/teams/$team/credentials${3:-}"
}
echo "--- own accounts"
echo "push (revoked): $(creds PUT '{"bitbucket":{"username":"team-bot","token":"revoked-token"}}')"
echo "push (wrong username): $(creds PUT '{"bitbucket":{"username":"someone","token":"team-bot-token"}}')"
echo "push: $(creds PUT '{"bitbucket":{"username":"team-bot","token":"team-bot-token"},"jira":{"token":"jira-team-token"}}')"
sed -e 's/@bot why/@team-bot why/' -e 's/"id": 900/"id": 901/' "$mention" > "$tmp/mention-own.json"
echo "POST /webhook/$team (mention @team-bot): $(PORT="$port" TEAM="$team" SECRET=s scripts/replay.sh "$tmp/mention-own.json" pr:comment:added)"
sed -e 's/"id": 900/"id": 902/' "$mention" > "$tmp/mention-shared.json"
echo "POST /webhook/$team (mention @bot, want ignored): $(PORT="$port" TEAM="$team" SECRET=s scripts/replay.sh "$tmp/mention-shared.json" pr:comment:added)"
echo "GET /api/dashboard/teams: $(curl -s "localhost:$port/api/dashboard/teams" | grep -o '"bitbucket_account":{[^}]*}' | head -1)"
echo "delete bitbucket: $(creds DELETE '' /bitbucket)"
echo "delete bitbucket again (want 404): $(creds DELETE '' /bitbucket)"
echo "delete jira: $(creds DELETE '' /jira | grep -o '"jira_account":{[^}]*}')"

# The daily security scan, switched on for this team. The switch is a
# team setting, persisted; the scheduler checks once at start and then
# every 5 minutes, so serve is restarted and its first tick sees it.
printf '%s' '{"security_scan":true}' > "$tmp/settings-body.json"
echo "--- security scan (day starts $scan_start)"
echo "PUT /teams/$team/settings: $(curl -s -X PUT -H 'Authorization: Bearer s' -H 'Content-Type: application/json' \
  --data-binary "@$tmp/settings-body.json" "localhost:$port/teams/$team/settings" | grep -o '"security_scan":[a-z]*')"

# The worker needs a moment to pick the job up before SIGTERM drains it.
sleep 2
stop_serve

# Waits on the event, never on time: polls a log for a line, 30 s only as
# the hang guard. A miss ends the run with the logs that say why.
scan_failed() {
  echo "--- FAILED: $1"
  echo "--- serve log (scan run), last lines"
  tail -n 40 "$tmp/serve2.log"
  echo "--- fakes log, scan lines"
  grep -E "scan:|gateway: security_|unhandled:" "$tmp/fakes.log" || true
  exit 1
}
wait_for() {
  for _ in $(seq 300); do
    grep -q -- "$2" "$1" && return 0
    sleep 0.1
  done
  scan_failed "no '$2' in $(basename "$1") within 30 s"
}
start_serve "$tmp/serve2.log"
wait_for "$tmp/fakes.log" "scan: PR created"
wait_for "$tmp/serve2.log" ": day finished: "
for _ in $(seq 50); do
  curl -sf -o /dev/null "localhost:$port/healthz" && break
  sleep 0.1
done
created=$(grep "scan: PR created" "$tmp/fakes.log" | head -1)
scan_pr=$(printf '%s\n' "$created" | sed -n 's/.*scan: PR created #\([0-9]*\) .*/\1/p')
scan_branch=$(printf '%s\n' "$created" | sed -n 's/.* from=\([^ ]*\) .*/\1/p')
scan_reviewers=$(printf '%s\n' "$created" | sed -n 's/.* reviewers=\[\([^]]*\)\].*/\1/p')
echo "scan PR: #$scan_pr from $scan_branch, reviewers [$scan_reviewers]"

# The scan PR's lifecycle through the webhook: built from the sample, as the
# bot's PR from the scan branch of the scanned repo. Declined deletes the
# branch; opened is answered ignored and never starts a review.
sed -e "s/\"id\": 42/\"id\": $scan_pr/" -e "s#feature/cool-stuff#$scan_branch#g" \
  -e 's#refs/heads/main#refs/heads/master#' -e 's/"displayId": "main"/"displayId": "master"/' \
  -e 's/"my-repo"/"webapp"/g' -e '/"author"/,/}/ s/jan\.username/bot/' "$payload" > "$tmp/scan-opened.json"
sed -e 's/"eventKey": "pr:opened"/"eventKey": "pr:declined"/' "$tmp/scan-opened.json" > "$tmp/scan-declined.json"
declined=$(PORT="$port" TEAM="$team" SECRET=s scripts/replay.sh "$tmp/scan-declined.json" pr:declined)
echo "POST /webhook/$team (scan PR declined): $declined"
wait_for "$tmp/fakes.log" "scan: branch deleted .* $scan_branch "
opened=$(PORT="$port" TEAM="$team" SECRET=s scripts/replay.sh "$tmp/scan-opened.json" pr:opened)
echo "POST /webhook/$team (scan PR opened): $opened"
case "$opened" in
  *'"ignored"'*) ;;
  *) scan_failed "scan PR opened not answered ignored: $opened" ;;
esac
stop_serve

# Asserted on the fakes log, which records what reached Bitbucket and the
# gateway; after the drain, so nothing is still in flight.
want_comments=$(sed -n 's/.*gateway: security_judge answered: \([0-9]*\) critical.*/\1/p' "$tmp/fakes.log" | head -1)
got_prs=$(grep -c "scan: PR created" "$tmp/fakes.log" || true)
got_comments=$(grep -c "scan: finding comment on PR #$scan_pr " "$tmp/fakes.log" || true)
got_scans=$(grep -c "gateway: security_scan answered" "$tmp/fakes.log" || true)
[ "$got_prs" -eq 1 ] || scan_failed "want exactly one scan PR, fakes saw $got_prs"
[ -n "$want_comments" ] && [ "$want_comments" -gt 0 ] || scan_failed "the judge rated nothing critical (${want_comments:-no judge call})"
[ "$got_comments" -eq "$want_comments" ] || scan_failed "want $want_comments scan PR comments (one per critical finding), got $got_comments"
[ -n "$scan_reviewers" ] || scan_failed "scan PR opened without reviewers"
for who in $scan_reviewers; do
  case "$who" in bot | bob.gone) scan_failed "scan PR names $who as a reviewer (the bot or an inactive user)" ;; esac
done
if grep -q "scan: ARCHIVED repo read" "$tmp/fakes.log"; then scan_failed "the archived repo was read"; fi
[ "$got_scans" -eq 1 ] || scan_failed "want exactly 1 security_scan call that day (SECURITY_SCAN_MAX_CALLS_PER_DAY=1), got $got_scans"
if grep -q "scan: PR diff fetched" "$tmp/fakes.log"; then scan_failed "a review started on the scan PR"; fi
echo "scan asserts: 1 PR, $got_comments of $want_comments critical findings posted, reviewers [$scan_reviewers], 1 scan call, archived repo unread, branch deleted on decline, opened ignored"

echo "--- log"
grep -hE "version|Database|Bitbucket:|Jira:|team_disabled|team_ready|teams_ready|http_request|stopped|listening|DISABLED|queue\[|priced by the gateway|HTTP totals|cost headers|Review of |context_window |context window |PR description |calls, tools|A reply on|noergler threads open|team credential|credentials push|comment mentions|screenshot|resumed|AGENTS.md|pick queued|not found in Bitbucket|no repo to scan|scan started|scan call|judge call|findings:|finding dropped|finding reported|PR created|PR reused|scan PR|scan completed|day finished|, no scan|Created branch|Deleted branch|Committed " "$tmp/serve.log" "$tmp/serve2.log"
echo "--- security scan seen by bitbucket and the gateway"
grep -E "scan:|gateway: security_" "$tmp/fakes.log" | sed 's/^[0-9/]* [0-9:]* //' || true
echo "--- review posted"
grep -c "comment posted" "$tmp/fakes.log" || true
echo "--- onboarding writes seen by bitbucket (want a create, a grant and a refusal)"
grep "onboarding:" "$tmp/fakes.log" || true
echo "--- endpoints scripts/fakes does not serve (want none)"
grep "unhandled:" "$tmp/fakes.log" | sed 's/.*unhandled: //' | sort -u || true

# The filter above keeps no panic and no "startup aborted": the raw tail
# says why serve went.
if [ -n "$serve_failed" ]; then
  echo "--- FAILED: $serve_failed; last lines of $(basename "$failed_log")"
  tail -n 50 "$failed_log"
  exit 1
fi
