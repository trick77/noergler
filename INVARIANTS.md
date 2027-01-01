# INVARIANTS.md

Rules the code alone does not tell you are deliberate. Read the section for
the area you touch; `AGENTS.md` holds what applies everywhere, `RATIONALE.md`
why. Behaviour pinned by a test is not repeated here: the test is the rule.

## Teams

- Store the authenticated slug, never one read from the payload.
- Self-service auth = the team's webhook secret, constant-time. `/onboard`
  writes use the caller's `X-Bitbucket-Token` (never logged or stored), proven
  per target by admin rights; claims written only after; uniqueness is the
  DB's.
- Gateway host/models are instance-only; an unknown `teams.yaml` key
  disables the team.
- Own accounts (`PUT /teams/{team}/credentials`): Bitbucket and Jira only,
  the rest stays the admin's (user, 2026-10-26). Own Bitbucket token = own
  bot = own `@`; the shared `@` stops for that team. Every part proven before
  anything is stored; a refused part changes nothing. AES-GCM under
  `NOERGLER_SECRETS_KEY` (required), AAD `slug|kind`; never logged, never
  returned.
- Key missing, malformed or not the stored key check's = shared fault, boot
  aborts. A team's own row or token broken = that team only, never
  disabled: stays up (so it can push a fix), Bitbucket blocked =
  webhooks acknowledged not processed, Jira broken = no ticket check.
- Health leaves as a fixed status (`ok rejected unreachable undecryptable
  username_mismatch`), never a reason. 2xx = ok, transport error =
  unreachable; a 401 never sets rejected by itself (Bitbucket 401s a working
  token without rights on one repo): it rechecks the token, at most every
  30s, inline. A blocked rejected team is rechecked in the webhook route;
  that, the push proof and onboarding are the only Bitbucket calls off the
  worker. One log line per change.
- A push is all or none: both parts proven, one transaction, then swapped.

## Money

- Per-PR cap stops everything: reviews, replies, Q&A, mention or not
  (decided). One notice: the summary's cost banner. Two exceptions: a stop,
  and a merge conflict code resolves alone (both cost nothing); a conflict
  that needs the model is refused at the cap with an answer in its thread,
  never silently.
- Billed call with no run row: cost on the attempt. Reply and Q&A calls: an
  `llm_calls` row, no attempt. `prCostSQL` and `spendCTE` both sum runs +
  those attempts + `attempt_id IS NULL` calls: one figure everywhere. A
  review's call rows (one per round) are detail; never sum them: the run
  or attempt holds their total.
- Read the PR total only when this run is priced.
- `null` = unpriced, never rendered `$0.000`. Only
  `Usage.Cost.Provenance == Reported` is priced. Reply, Q&A and fix cost is recorded and counted (decided).
  A tool loop logs and records each call, logs one total (`SumCosts`):
  unpriced if any call is, the key spend its last reading. A Q&A's total is
  never stored, the rows sum to it; a review's is its run's cost.
- A review may take up to four gateway calls (user, 2026-12-25: best
  possible findings at manageable cost). Cap between rounds (approved
  2026-12-25): PR cost + this loop's rounds re-checked before the worker
  runs a round's reads. At the cap the reads are refused and the next call
  is the final one, never an abort: one last call above the cap. An
  unpriced round counts as nothing there. A Q&A round of non-worker tools
  alone never leaves the pool and is re-checked there. A Q&A without read
  tools loops inside the client and is not re-checked.
- The Almanach note call lives in `almanach_calls` only (decided): never
  `llm_calls`, never summed into a PR, a team or the rollup, never
  cap-checked.

## Prompt and findings

- Prefix cache on Sol (GPT-5.6 and later): written and read only at the end
  of a message, never on the longest common prefix (OpenAI prompt-caching
  guide, read 2026-11-25). A review is one user message, stable head then
  the PR: its head is never read. Measured on `llm_calls`, 2026-10-12 to
  2026-11-25, gpt-6.1-sol and gpt-6.2-sol over LiteLLM to Azure: 1131
  reviews, 14 with a cache read, none partial; about 99 % of input reported
  as cache write. Only a continued request can hit (Almanach note, tool
  round). Explicit breakpoints (`prompt_cache_breakpoint`) would fix it;
  Azure does not support them (Microsoft docs and staff answer, 2026-08,
  not re-checked). The layout stays for its other reasons (user,
  2026-11-25: fix the docs only); never rebuild it "for the cache" without
  a measured read.
- Summary = the whole PR on every run, never one push (user, 2026-10-28:
  "it's called SUMMARY"): the comment is replaced each run. Prompt names it
  the PR review summary; issue list = every open finding (`EarlierOpen` +
  new); `SettleVerdict` sets the decision from that list, once, both ways;
  a match keeps the model's rationale unless a dropped finding could have carried it. List shows 30, the rest counted.
- Thread resolved or deleted = settled (user, 2026-10-28). `closeThreads`
  stamps `closed_at` on a resolved one only, never read by a review again
  (a review does not notice a reopen, accepted; the handoff reads stamped
  threads and unstamps a reopened one). A 404 is closed for that run only,
  never stamped (a passing fault would settle it for good). Settled: out of
  the list and verdict, never posted again (dedupe still holds it), in the
  prompt marked closed with no id, trimmed from it before any open one. No
  comment id (legacy): out of the list and verdict (no thread anyone could
  resolve), keeps its id in the prompt so a fix retires it.
  Unreadable = open. Read in prepare, once per run, at
  most 50 unsettled threads, issues first, the rest open unread (user).
  Unretireable after a full-review fallback (no ids): open until its
  thread is resolved (user kept it). The verdict counts new findings over
  the cap; the list names how many. Earlier findings unreadable from the
  DB: never safeDB ("none" would approve), the summary says it lists this
  run's only, the verdict is lowered only for drops.
  Heading "PR Review-Zusammenfassung" / "PR review summary", nothing under
  it, then Recommendation and the issue list before the
  overview (user, 2026-11-19: what the reader acts on first). A section
  with only its sentinel is left out; overview, issues and recommendation
  always render. Review focus: at most 3 places, code keeps only a file the
  prompt carried and a line its diff shows (`ValidateFocus`), never a
  finding, never the verdict. Two schema slots, `overview` (the PR) and `latest_push`
  (incremental only, rendered under the overview): scope is
  the schema's, never one prose field the model must keep PR-wide. The
  summary labels the reviewed range "change since the previous review",
  never "push" (user, 2026-11-25): it can span several pushes.
- The overview carries over (user, 2026-10-28): every incremental review
  gets the last completed run's `overview` (`pull_requests.last_summary`,
  written by `InsertRun`, never the posted comment), below the posted
  findings (changes per push, so last for the prefix cache), capped at 2000
  chars, as the model's own draft, never evidence: the diff wins; the PR as
  it stands, never its history (mimo narrated a revert without). Without it
  whatever of the PR does not fit the prompt drops out of the overview. An
  empty or sentinel overview never erases it; unreadable = review without;
  read on active rows only (`activeFilter`); `Reactivate` clears it, except
  on a stopped PR, whose summary is still there. Its
  tokens are "rest" on the run page (small, no UI row). A full review never
  gets it, writes it fresh from the whole PR and stores it (mimo kept a
  reverted part on a full review with it). Only the overview today; the JSONB takes the other fields later.
- `pre_existing` (bugs in unchanged code): never posted, never moves the
  verdict, never scored. `ValidatePreExisting`: evidence in the shown file,
  none on a line the PR (all pushes, on an incremental review) added or
  removed, no in-diff rule; prose with a secret-like token dropped (code is
  fine); at most 5. Run page only. A file read through `read_file` counts
  as shown (`WithReadLines`, a copy of the anchors: never the ones findings
  are checked against), but not a file this diff changes and the prompt did
  not show (`quotableReads`): which lines the PR added is unknown there,
  and the author's own bug must never pass as an old one.
- Read tools (`contexttools.go`; user, 2026-12-25), in a review and a Q&A:
  project, repo and commit are the webhook's, never a model argument (a
  scope in the search query is stripped, a hit from another repo dropped);
  read-only. A line `read_file` returned is evidence, never an anchor. A
  search hit is never evidence: the search reads the default branch, not
  the PR's head. A line read proves no ticket requirement. Tool results are
  untrusted input like the diff. The prompt names the tools only when they
  are offered (`{context_tools}`, above "## Untrusted input").
- No judge or verification call, CI status or image tool beside them
  (decided, 2026-12-25).
- Ticket check shows proven ✅ only, never ❌, never a verdict label over the
  ticket (user, 2026-11-18). `ConfirmCompliance` keeps a requirement only
  when `met` and its `quote` matches an added, unchanged or full-file line
  of its `file` (`matchEvidence`); a removed line proves nothing, an unmet
  one is never kept, a quote under 6 letters and digits proves nothing
  (`}` and a lone `+` match nearly every file). Incremental: the
  cumulative diff as shown, by file, proves too (the summary is the PR's);
  a line outside every shown hunk of a file the push did not touch does
  not, known limit. History unreadable: "not checked", never "none shown".
  `renderTicket` also drops unmet ones itself. Every drop: a log line
  (secret-like text withheld) and a run page row. The quote proves the line
  exists, not that it implements the requirement. The prompt bars claiming
  a requirement unmet anywhere (overview, verdict, findings); free text is
  not checked, known limit.
- A secret literal the diff adds (code or config file, not moved) is a
  finding without a failing input; default-looking values (`admin123`,
  `changeme`) count, runtime lookups, empty or templated values and files
  only for tests, examples or local runs do not. Prose (summary fields
  included) names the field, never the value; `evidence` keeps it verbatim.
  `HasSecret` matches a literal given to a secret-named key, so the run page
  withholds that evidence.
- File order to the model depends on path only, never content.
- Cumulative diff: `IsReviewable` parts, push-touched files first, whole files
  or none; a partial block never says "entire PR".
- Diff lines carry new-file numbers; the model never counts lines.
- `ValidateFindings`, same call in `post` and evals: removed, full-file,
  other-file, cumulative-diff and `read_file` lines are evidence, never
  anchors, but one diff line of the finding's own file is required. A
  comment line may be quoted without its marker; every marker but `//`
  keeps its space. A quote wrapped in `"…"` is unwrapped as the last fallback, never with a marker put
  back on. One matcher for findings, fixed and pre-existing claims. Drops
  lower the verdict, never raise it.
- Multi-line anchors (Bitbucket DC 10.2, measured 2026-12-05): the POST
  needs both `multilineMarker` and `multilineSpan` (marker alone = 400);
  `anchor.line` is the range's last line, the first is
  `multilineMarker.startLine` (threads read there too). Each end carries
  its own line type (`startLineType`, `lineType`), retry CONTEXT on both.
  Apply replaces exactly the anchored line or range with the whole block,
  so a multi-line suggestion gets ```suggestion only with a validated
  `end_line` (one line: Apply would overwrite that line alone). A bad
  `end_line` is cleared, never drops the finding; a moved finding loses it.
  A range lost after the suggestion was written for it (invalid, refused =
  posted single-line, ignored = 201 without marker, edited) = plain fence,
  at any length (`PlainFence`). So is `end_line == line` with a multi-line
  suggestion that repeats the next line: Apply would leave it twice.
- Fixed claims (`ValidateFixed`): incremental runs only; one quoted line added
  or removed, none moved; reply, then resolve only if the reply landed; the
  row is stamped regardless. Limits are in the doc comment and decided. A
  finding noergler committed (auto-fix): stamped only, no reply, never
  resolved (user, 2026-11-13: the author resolves after looking). An
  applied suggestion (`suggestionState` APPLIED, read by `closeThreads`)
  retires its finding on any review, full ones too (Bitbucket decides, not
  a diff): stamped only, no reply, never resolved; a task is resolved;
  outcome `applied`. Applied after its thread was resolved and stamped:
  stays closed (reviews never re-read a stamped row; accepted), unless a
  handoff reads it and unstamps it.
- Finding replies: PR author only, answered and stamped once, never resolve;
  a plain reply tagging someone else is theirs, never answered (Webhook);
  a plain reply on a thread answered already still gets a call, answered
  only if it is a fix request, nothing stamped again (user, 2026-11-13); an
  `@bot` reply there is answered whatever it is. Found: directly under the
  finding's comment, or the author's reply (plain or `@bot`) directly under
  noergler's answer there (`bot_replies.finding_id`; answered for any intent,
  no author-list gate, as the Q&A took it before, stamps nothing). A fix
  request on a finding noergler committed is told so, never dropped. Nested deeper is not (Bitbucket sends the
  immediate parent, known limit); a non-author `@bot` reply goes to the Q&A,
  a review-keyword one to the mention path (a review); nothing posted =
  nothing stamped.
- Auto-fix (user, 2026-11-13): `requests_fix` intent by the model; always
  on, no setting, no pre-check of write rights: every request is tried and
  answered in the thread, never silently, and is one `finding_fixes` row.
  The fix call rides the reply's pool slot (a post cannot Stage), the file
  read before it on the worker. One replacement in the finding's file,
  `ValidateFix` blunt rules, spliced byte for byte; committed on the source
  branch at the head it was read at (409, never overwrite). `EditFile` and
  the merge-conflict push are the only repo writes; neither goes through
  `outgoing` (NoEmDash/WrapProse would rewrite code). Committed once per finding (unique index); a confirmation
  always tells the author to review the change.
- Auto-fix from a Q&A answer (user, 2026-11-13: inline only, PR author
  only): the envelope's `apply` is the model's reading, code decides. The
  answer's code line is resolved when it is posted, never at fix time
  (Bitbucket sends the immediate parent only). Only kind `answer` carries a
  suggestion: notices and language confirmations stay `question`. Every
  reply of the fix flow is an `answer` row about its source answer (line
  kept), so "apply it" under it applies the source, and a second commit is
  "already applied"; an answer under such a reply, and a Q&A notice under
  an apply request, stay about the source too. The applied-state read
  fails closed, unlike every other read here: an unread state could commit
  twice. `apply` is never posted as the model's sentence. The answer
  offers a fix only when code would apply it (`{apply_offer}`, below the
  diff: per question, prefix cache); an offer code refuses is the bug
  this prevents (2026-11-18). Not
  the PR author: a fixed answer in the asker's language, no fix call, no
  `finding_fixes` row. An answer's row goes with its PR (`pull_request_id`),
  a finding's with its finding.
- Merge-conflict resolution (user, 2026-11-13): `conflictRequest` decides,
  by code, never the model; negated or self-spoken ("I'll resolve it
  myself", "später") is no request; checked in the finding route too,
  before its call, the author's plain reply included. PR author only; not the author = a fixed answer, no row.
  A yes directly under the open offer is the request too (user,
  2026-11-15): a short one by code (`conflictConsent`); any other wording
  by the Q&A model's `resolve_merge_conflict` tool, offered only there,
  which code vetoes on a no or a put-off in the commenter's own text
  (`conflictVeto`). The model decides only whether it is a yes, never how
  to resolve; its sentence is not posted, the request answers.
  Same repo only (a fork is refused). Bitbucket must report `conflicted`; a
  merge here that finds no conflict is refused, never pushed. `Merge3`
  stands only where Myers and patience, each as found and slid as git
  slides changes, all four merge alike (`ErrAmbiguous` else; never the
  slid pair alone, which lets through merges histogram conflicts on),
  checked against git's Myers and histogram; a file one side adds where
  the other adds a directory is refused. Code first: a conflict
  where both sides only inserted, none of it a block both added (no
  trimmed edge), share no non-blank line (whitespace ignored) and set no key
  both (text before `:`/`=`) is target then source, no model; the rest goes to one call that answers line ids (`T3`,
  `S1`), never text; `ValidateResolution` blunt rules, no judge. A base
  text kept more often than the sides have it beyond the base is refused
  (`undoes_change`): a backstop, not the rule. It misses a change lost to
  the other branch's change (delete vs modify), so the prompt's read
  against B stays. All or
  nothing within merge's bounds (constants, never settings): any conflict
  past them, a lockfile, generated, built (`dist/`) or binary file, add/add, delete/modify,
  a mode change, a conflict whose target or source names an unreleased
  build (`merge.Snapshot`, user, 2026-11-15) refuses the whole request.
  Two whole versions neither carrying the other's change are the author's
  pick, never the model's (user, 2026-11-18): the model only names them
  (`ask`), code checks `merge.Choosable`, asks T or S, and pushes nothing
  until the answer. Code reads side letters only (never a version's text:
  "nicht 1.0.31" would pick it); any other wording directly under the
  question is the Q&A model's, through `pick_conflict_side` offered only
  there, as the offer's yes (user, 2026-11-18): the model names sides, code
  vetoes a no or a put-off and a wrong count, never posts its sentence.
  One reading order for both, the table in `conflictreply.go`: change it
  there, never a check beside it. Either way the answer settles the merge
  kept with the question (`conflict_choice`: heads, every conflict's
  resolution), no second call, so one answer ends it; heads or conflicts
  changed = nothing pushed, ask again. Merge commit, parents
  `[source, target]`, pushed without force, compare-and-swap on the source
  head read. The answer quotes every dropped line and tells the author to
  build and test; an answer that would not hold every dropped line in full
  refuses the request before the push. One `finding_fixes` row per request past the author
  check (`conflict_comment_id`), counted under auto-fixes; its call is
  `fix` in `llm_calls`. The push's full re-review is wanted, as after a
  merge by hand.
- SNAPSHOT task (user, 2026-11-15): code decides (`snapshot.AddedIn`),
  never the model, never a finding. PR delta only: `+` lines of each
  changed build file's PR diff (Maven/Gradle only), a change block's
  SNAPSHOT lines exempt up to as many as it removes; context, removed lines
  and the rest of the repo never count. Dependencies only (user,
  2026-11-16): the own version and a reactor module's never count
  (`snapshot.OwnLine`, a POM's `PomFile.OwnLines` from the whole file),
  on neither side of a block, so an own bump never exempts a dependency.
  A POM's parent is own only when its POM is in the repo at Maven's first
  lookup with the same coordinates. A read that fails is unknown; a head
  file that cannot be told keeps its lines, one not matching its diff is
  told by version strings, a base one exempts only past the block's own
  lines: a task too many, never a dependency let through. Hits that read a
  file the PR does not change are remembered with the head. Into the
  repo's default branch
  only. Each task keeps the keys it named (`pull_requests.snapshot_tasks`);
  a key any task named never gets another while in the delta; a key gone
  from the delta leaves its task, and an open task with none left is
  resolved by noergler. Task state is Bitbucket's open list, read every
  run, never the stored flag alone (a person may reopen). A failed read is
  unknown, never "no hit": nothing posted, resolved or written. A posted
  task's id is written past a shutdown, and an unknown own open task with
  the same text is taken over (a lost id would post twice, resolve once).
  A retarget passes `exclude_repos` and the branch globs like a review. Both switches on
  (`REVIEW_CREATE_TASKS`, team `create_tasks`), else no task call at all
  (user: "off means off"). Runs in prepare after the opt-out branch,
  before the AGENTS.md gates and the cost cap, and alone on a retarget;
  never on a stopped PR.
- Nested AGENTS.md: picked from the whole PR's paths, never one push's
  (`{repo_instructions}` sits at the top: a set that followed the push
  would break the prefix cache), path order only; never a gate (the root
  decides skips, user 2026-11-22: "auf keinen fall optional"); its
  `[blocking]` rules block (see Blocking rules). Every ancestor of a changed file at any depth, the whole
  chain applies (user, 2026-11-22: a depth cap missed module files below
  `src/`, nearest-only dropped shared parent rules). One code search for
  the name first (stem + `ext:`, a term matches file names; modifiers alone
  find nothing): read only ancestors it names or the PR's own file (the
  search sees the default branch only). No answer (target not the default
  branch, search failed, more than 100 files) = probe every ancestor,
  capped by count (each a Bitbucket call on the worker), shallow first so a
  cut drops deep dirs, never a module root; the first failed read ends the
  lookup. Search answer (and "more than 100") memoized per commit like the
  probes. Only whole-PR lookups (review, mention) search; a task check or
  finding reply probes its file's ancestors: index lag, a file over 512
  KiB or one the PR adds is absent from the search, and a task resolved on
  that would be missing information taken for a removal. For the prompt
  that gap is accepted. Files
  kept only by the token limit; limit off (0) still caps nested alone at
  7000 (a wide PR overflowed the context otherwise). Memo key is the commit, never a
  TTL or the last reviewed commit (a file added in an unseen commit is a new
  head anyway); a failed read is never remembered. Footer names the nested
  files applied (user, 2026-11-22: the one "was used" line allowed, root-only
  PRs get none) and the size warning counts root + nested. A lookup cut
  short (cap, failed read) is one footer line, never paths: most probed
  dirs hold no file, a path list named ones that do not exist.
- Blocking rules (user, 2026-11-15): code decides which rules block
  (`[blocking]` line prefix in the TARGET branch's root AGENTS.md, never
  the PR's: the gated branch must not lift its gate; plus the nested ones
  at the PR head, user 2026-11-22, a PR dropping its own nested rule is
  accepted. A nested rule covers its dir and below only, checked by code;
  out of scope = `downgraded_unknown_rule`, no outcome of its own.
  `ExtractBlockingRulesFrom`: root first, wrapped lines joined, fences
  skipped, at most 10 shared, ids `B<n>` per review, never in posted text:
  `RuleIDStripper`, findings, summary and focus), the model only names the rule a finding violates
  (`blocking_rule`); a violation needs no failing input (prompt, user
  2026-12-15). `CheckBlocking` is blunt: id known, `issue`,
  confidence >= 90; else a plain comment, never a drop. At most 3 tasks a
  review; cap and switches apply before the sort, then a task sorts first
  so the comment cap never cuts one (a downgraded claim takes no slot
  ahead of its peers); a 4xx-refused
  task posts as a comment, any other failure fails like a comment (the
  task may exist). Every claim is one log line, posted or not, and its
  rule text + outcome are on the findings row (threshold to be tuned on
  them). A task is a finding: deduped, resolved = settled like a resolved
  thread, never re-posted; a fixed claim resolves the task even when the
  reply failed (the row is stamped either way); a noergler-committed fix
  resolves its task too (the thread stays open, user 2026-11-13; a
  stamped row leaves every later review, an open task would block
  unseen). A rule gone from the
  target's AGENTS.md (reworded counts; past the cap of 10 does not)
  resolves its open tasks, only when that file was read for sure (a fetch
  fault is not "no rules") and no AGENTS.md above the task's file at the PR
  head marks it, each read for sure (the row keeps the text, not the file
  it came from; a sibling's same text does not cover it; error, over 32
  KiB or cut = kept). Probed per task file, memoized, any file of the PR or
  not; such a row (`rule_removed`) holds back no new
  task, judged after the cap and switches. Disputes change nothing.
  Same switches as the SNAPSHOT task, off = no task call, the finding
  posts as a comment. `{blocking_rules}` sits right after
  `{repo_instructions}` (prefix cache).
- Merge-conflict offer (user, 2026-11-14): a completed review under the cost
  cap checks the merge status and, on a conflict, runs a request's
  `mergeConflict` (its depths, no model, no commit, a stage's timeout).
  It only offers, never pushes: a comment of its own mentioning the author,
  recorded as a bot reply (a plain reply under it reaches the bot),
  `pull_requests.conflict_offer_comment_id` the open one, at most one open;
  withdrawn (thread resolved) once no offer holds, at the cap, or when
  noergler pushed the merge; a later conflict offered anew. Past the
  bounds no comment. A failed check is unknown, never none: the open offer
  stays (else a flaky check withdraws and reposts it). A read failure of
  the open offer posts nothing (no double). Checks are remembered per PR by
  both heads, in memory. Known limit: a review that stops before `post`
  (nothing reviewable, diff too large) leaves an open offer as it is.
- Dispute signals (user, 2026-10-31): a `disputes` reply whose
  `agents_md_line` passes `CheckAgentsMDLine` is one occurrence. Read and
  written on the finding-reply path only; never in `review.txt`, the Q&A,
  a mention or Almanach; never drops or softens a finding. Scoped by the
  route's team and the repo; counted per distinct PR inside
  `dispute_signal_window_days` (expiry is a WHERE, rows stay). The bullet is
  posted only at `dispute_signal_threshold` PRs, never below; the model's
  `matches_signal` counts only if it names the list the prompt showed.
  Posted = recorded, nothing posted = nothing recorded. A purge deletes the
  scope's signals with its PRs.
- Every reply the bot posts is stored (`bot_replies`, by comment id, with
  its PR). A plain reply directly under one is a Q&A from anyone, like a
  reply under the summary (user, 2026-10-22), matched from the DB, never by
  fetching the parent; the finding-thread answer included (decided), except
  the PR author's reply there, which is a reply on its finding. Never
  on a PR whose summary was deleted: a plain reply never reactivates, only
  an `@mention`. A stopped PR answers them and stays stopped. One that
  tags someone else is never answered (Webhook, user 2026-11-16).
- Stop by command (user, 2026-11-04): "stop monitoring", "Höre auf, diesen
  PR zu beobachten" stops reviews on push; summary, Q&A, riptide and the
  Almanach send at merge carry on. `ignored_at` stays the one flag,
  `ignore_reason` says which: `stopped` keeps the summary and overview on
  resume, `summary_deleted` forgets both (the comment is gone). The last
  word wins: a deletion turns a stop into `summary_deleted`, a stop turns
  a deleted summary into `stopped` (summary forgotten), else the next
  question would undo the stop. `ignore_reason` is set iff `ignored_at` is
  (CHECK). Replies, questions and language switches are answered on a
  stopped PR, never a review. A short command is decided by code
  (`stopRequest`), before the cost cap, no model call; anything else goes
  through the Q&A's `stop_reviewing` tool, which the model proposes and
  `stopIntent` checks against the commenter's own text. A stopped PR comes
  back on a review or resume request only, never on a question (a deleted
  summary still comes back on any mention); elsewhere a resume phrase is a
  question, never a paid review. Anyone who comments may stop. "No more"
  wording and longer orders need a target (reviewing, prüfen, beobachten),
  never a code verb ("checks", "prüft"): statements about code say "no
  longer" as often; stop word and target at most 3 words apart (resume: 1),
  quoted code (`stop()`) never counts. Banner order is fixed: cost and
  stale, rate-limit, stopped, handoff (the cost and stale strippers read
  the top only). The stopped banner is removed on resume, before the review,
  so a failed review's stale banner cannot leave it standing; the resume's
  summary fetch is the deletion check the push guard skips on a stopped PR.
- Third `ignore_reason`, `rate_limited` (user, 2026-11-30): a review whose
  prompt is above `trust.threshold` hit the rate limit twice in a row on
  the PR (`rate_limit_failures`: consecutive failures above the threshold,
  reset to 0 by a successful review). Never lifted: no command, no push, no
  mention; `Reactivate` refuses it, a stop or a deleted summary never
  overwrites it, only SQL. The banner is posted on the failure that
  reaches 2, after `MarkRateLimited` succeeded (a failed mark posts
  nothing), never from the counter alone; a later push re-places it when
  the summary lacks it. It sits with cost and stale, above stopped and
  handoff. On such a PR every mention, and every plain finding reply that
  would reach the model (author lists and the fix-only second pass still
  filter first), gets a fixed text, no model call, no review (the
  author-only answer stays). A Q&A or finding reply that hits the rate
  limit, on any PR, says the model is busy where an answer was owed (never
  on a fix-only pass) and never counts.
- Q&A on a reply: the immediate parent goes into the prompt as untrusted
  data, below the diff (prefix cache), capped; never the stored summary
  (the `pr_findings` tool reads finding rows, headlines capped, no dispute,
  no evidence, its texts marked as data);
  a failed fetch answers without it. Another person's parent: no name, the
  asker is not the one answered (user, 2026-10-20), and `guardName` cuts a
  leading address to the parent's author; the asker's own parent keeps the
  name. A code block the parent leaves open is closed with its own fence.
- Q&A on a code line: the prompt names the line (below the diff, prefix
  cache). On a file the Q&A does not show (skipped: `.json`, lockfiles;
  oversized), only that line's hunk is added, cut to a window, every line
  capped; never the whole file (megabytes), never a change to the review's
  filter. An anchor counted on another commit names its file only, no
  excerpt: its number points at other code. Without it, "was macht diese
  Option?" on `package.json` got "the diff doesn't show enough" (2026-12-17).
- Author's first name: questions (Q&A, `question` replies),
  `acknowledges` and `disputes` may use it, when natural, never must;
  `other` never (prompt asks, `guardName` cuts a leading one on
  `other`); reviews never; extracted by code
  from the operator pattern, single-case parts title-cased; never stored or
  logged.
- Language: a review is the PR author's, a Q&A the asker's; resolved user ->
  team -> `de`, failing open to the team. Set for the commenter alone, by an
  exact keyword or by `set_my_language` when their own text names the
  language as a full word (never "en"/"de" there); a switch never stamps a
  finding or reactivates an ignored PR. Prompts, enums,
  keys and logs stay English; `{output_language}` above "## Untrusted
  input"; `SwissSS` on model prose only, never code or `suggestion`. Evals
  pin `en`. Every banner marker exists per language.
- No em dash in anything posted (user, 2026-10-28): the Reviewer's client
  is wrapped (`outgoing`), so every comment write goes through
  `render.NoEmDash`, which leaves fences and inline code alone. Post only
  through `r.bitbucket`; a banner marker never holds an em dash, and a
  rendered body compared with a fetched one goes through `NoEmDash` first.
- Model prose is hard-wrapped (`WrapProse`, Bitbucket shows every newline):
  summary, inline findings and replies alike (user, 2026-10-28; replies in
  `outgoing`), lists at the prose width, never earlier. So are the fixed
  notices posted as their own comment (user, 2026-11-23); a banner put on a
  summary stays one row, its stripper matches that row, and the
  further-reading links stay whole. Fences (``` and
  ~~~, read the same by `NoEmDash`), indented code, headings, quotes and
  table rows pass through unbroken.
- `.properties` size gate is NOT in `IsReviewable` (the rollup must count the
  file).
- Test screenshots (user, 2026-10-28): summary only, never a finding (evals
  score the line, by keyword, never as one). A code bug a screenshot also
  shows stays a finding, on the code (EVALS: split experiment). Images ride
  the review call, in a second user message after the prompt (never inside
  it: prefix cache), only on a vision profile. List = the whole PR's, from
  its changes; before
  = the PR's base, never the target's tip; a line is stored per pair by blob
  id and reused, never re-sent or re-read; pixel diff and crop in code, never
  by the model. A screenshot left out is logged and its line says why; a
  removed one gets no line (user, 2026-10-28: noise), nor one the model
  marks `visible: false` (user, 2026-10-30: «kein klarer visueller
  Unterschied» lines are noise), stored as '' like same pixels; only a
  literal false hides, never on an added one. Visible drift no code
  explains keeps its line. At most 10 pairs a call (a changed pair takes 2
  of the 20 reads). The model groups screenshots per change, in `ids`
  (user, 2026-11-02: asked per screenshot it reworded each sentence for its
  screen, so eight lines of one change never folded); across calls by the
  shown sentences riding the screenshot turn, never the prompt (prefix
  cache), never stale pairs from earlier pushes. Identical lines fold
  at render only (user, 2026-10-30): exact text after whitespace, never a
  fuzzy match, never a status line; the store keeps one line per pair. Not
  a drop, so no log line: every screenshot is still named or counted on its
  line.

## Evals

- `cmd/evals` exit 1 = a seeded bug missed OR any finding on a clean control OR a
  blocking task no case asked for OR a kept `fixed` claim no case asked
  for (it resolves a live bug's thread) OR an earlier finding raised again
  (a case's `repeats`); two consecutive reds are the signal,
  one is noise; the exit code stays strict. A blocking expectation is
  caught only by a claim `CheckBlocking` accepts (production's check);
  `-samples`/`-confirm` do not score blocking.
- No model or level default in code (`corpus/series.yaml`); one pair per
  series.
- Scoring stays blunt (file + line window + keyword); the corpus keeps a case
  with no expected findings.
- Incremental cases go through production's renderers and checks
  (`AssembleReviewPrompt` blocks, `AddContextDiff`, `ValidateFixed`), never
  a copy; a closed earlier finding loses its id as in `asPosted`. Not
  production's `dedupe`: a repeat is the model's, scored as a finding.
- Merge-conflict evals (`-conflicts`, corpus `conflicts/`, never `corpus/`):
  the picked text against texts the case accepts, never the ids, read by
  production's `merge.ReadAnswer`. Exit 1 = a `wrong`: a valid answer
  production would push that no text accepts, or any valid answer on a
  control. A case's conflicts are what `merge.Merge3` shows (test).
- A result file is public: no address, key, team or repo name. A failed call
  is recorded by its kind (`errText`), never its text; the team of an
  instance run is in the log only.
- The UI shows runs and starts none (user, 2026-12-30). An instance run is
  `noergler evals`, typed by the operator; its calls go to `eval_runs`,
  never `review_runs` or `llm_calls`: they are in no cost figure. A complete
  run exits 0, red or not, a failed one 2 (user, 2027-01-01): exec shows a 1
  as a failed command, and a kept run read as a crash.
- An instance run brings its own gateway key, on stdin: never a fallback to
  the team's (user, 2026-12-30), never a flag, never stored or logged.
- An instance run's calls skip the gateway's response cache
  (`FreshAnswers`), a review's never do: four repeats in a row came back in
  0.3 s each, the same answer and cost, and read as confirmation
  (2027-01-01). LiteLLM's field, so not in `cmd/evals`: its host may be
  a vendor's.
- `eval_runs.report` stays the exact bytes: the download is committed as it
  is, and a run is recognised as shipped by them.
- Runs are listed by day, then `created_at`, never by number across models:
  the number counts per model and level, so a later first run of another
  model sank below repeats and read as missing (user, 2027-01-01). A trial
  is never the run the page opens on, and carries no mark (user,
  2027-01-01: "unnötig").
- Shipped runs load on the page's first request, never at boot. What a file
  does not record shows as not recorded, never as zero.
- Every figure of a run comes from `evals.TallyOf` (per case: `Score`), never
  counted in the API or the browser: two figures side by side must come from
  one rule.
- What a run used is shown per case: cost, in cents like all money though a
  cheap model's reads 0.00 (user, 2027-01-01), and output tokens, both of the
  scored attempt alone (production never redraws). No score like bugs per
  token (user, 2027-01-01): it rewards a model that thinks less and
  misses more, and hides false alarms. Vendors count tokens differently, so
  they compare within one model only.

## llmwire

- Capabilities checked at startup against the profile, never probed. Tests
  assert intent, never a vendor's wire spelling, level name or rate.
- Per-team key via `Config.Lookup`; `Config.APIKey` stays empty. No-auth
  gateways unsupported.
- Context window: the profile never overrides the gateway's limit. Keep
  `ListModels` warnings.

## Adapters

- Success = 2xx, not `< 400` (a redirect must not read as success).
- `getTextCapped`: status before the cap, then Content-Length, then the read.
- Incremental diff = PR `/diff?sinceId&untilId`, never `compare/diff`; only
  while the last reviewed commit is still one of the PR's commits (exact SHA)
  and no merge commit lies in the range, else full.
- Jira is never a boot or review blocker (user, 2026-11-07): down at startup
  = warning (5 s probe); down in a review (refused, DNS, any non-404
  status, timeout) = no ticket check, footer and prompt say so, never "no
  ticket", no retry. Lookup bounded to 10 s: it runs on the worker. 404 is
  noise off a branch name (Jira 404s hidden issues too): silent. 403 = the
  account is refused, not the ticket.
- RE2: `\w \b \d \s` are ASCII. Use `[\pL\pN_]`, `(?:^|[^\pL\pN_])`,
  `\p{Nd}`, `[\s\p{Zs}]`, and check both directions. No lookaround: write
  boundary chars back.

## Webhook and HTTP

- Check order, never tidied: path team -> ping before the body -> raw body ->
  test-connection -> HMAC (hex strings, constant-time, uppercase fails) ->
  `pr:` prefix off the RAW json (never `Decode` first) -> validate -> repo
  from toRef then fromRef -> ownership -> exclude_repos (review-starting
  events and comments) -> exclude_source/target_branches (review-starting
  events only, never comments: a mention still answers; an excluded repo
  wins, user 2026-10-20) -> own Bitbucket account blocked (200 ignored; new
  work only: review events, comments, `pr:modified`; lifecycle passes) ->
  source branch prefix in `REVIEW_IGNORE_SOURCE_BRANCH_PREFIXES` (200
  ignored, every event, lifecycle and comments included) -> dispatch.
- The mention gate is the route's; `HandleMention` does not check. One
  exception, on the worker: a reply directly under the stored summary or
  under a stored bot reply is a mention, from anyone (user, 2026-10-19,
  2026-10-22); nested under either, not. The PR author under noergler's
  finding-thread answer is a reply on that finding instead (2026-11-13).
  A reply without `@bot` that tags anyone else (`MentionsOther`, code
  blanked) is ignored at the route, on every thread, before any of this:
  addressed to them, not the bot (user, 2026-11-16). Beats the author-only
  answer too. `@bot` tagged as well = a mention as before.
- `pr:modified` is never a review and never warns: only draft -> ready
  (`previousDraft` true, `draft` false) and a new target (`previousTarget`,
  the SNAPSHOT task alone) are queued, every other edit is ignored. Drafts are reviewed (user, 2026-10-22: a draft is the bot's
  turn, ready the humans'); never add a draft guard.
- 404/503 for a slug before 401. `/onboard` and the settings PUT decode the
  body AFTER auth.
- Response bodies are structs, never maps (`encoding/json` sorts map keys).
- One `teams.Runtime` snapshot per request. `UpdateSettings` mirrors both
  author lists onto the live Reviewer (it copies `config.Review` by value),
  not `exclude_repos` or the branch lists; `Reconcile` runs before any Reviewer is built; the
  onboarding orchestrators never mutate their team.
- `agents_md_name`: read through `Reviewer.mdName`, never `cfg` (the PUT
  mirrors it). The nested memo key carries the name: a rename at the same
  commit must not answer with the old name's files. One name per team,
  root and subdirectories alike, never a fallback to `AGENTS.md` (user,
  2026-11-23).
- Self-service handlers and `api/openapi.yaml` change together. Nullable =
  `type: [x, "null"]`, never `oneOf` with null.
- Dashboard: unauthenticated by design (the ingress is the boundary).
  `ui/src/routing.ts` and the `web/embed.go` allowlist are one list, plus one
  pattern (`/prs/{link token}` with an optional `/runs/{n}`, the same regex
  on both sides). The chart series ramp is CVD-validated: never re-picked by
  eye.
- PR page and its run pages: keyed only by `pull_requests.link_token` (16 B
  crypto/rand; rows from before 0015 a UUID's 122 bits; base64url, 22
  chars), linked only from the PR's summary comment; a run is
  `/prs/{token}/runs/{n}`, n its number in the PR's history (the row's life,
  as `prCostSQL`, any team), never a database id. The PR
  page is one shell: its rail links the PR and each run, and a run is a pane
  in it; nothing else on the dashboard links either. No token in any response or app log (`httpapi.logPath` masks
  it; the ingress log sees the path). Malformed, unknown, out-of-range n: one
  404. Old `/runs/{attempt token}` links 404 (user, 2026-10-20); the attempt
  column stays, unread. Posted and fixed findings: headline only, the text is
  on the PR (user, 2026-10-19); unposted findings and pre-existing bugs with
  their text, quoted code and file:line, on the run page only; never a secret
  (`inference.HasSecret`), discount or margin.
- PR page sums only what adds up (user, 2026-10-20): cost = `PRCost`, tokens
  and time over runs, waits one total (the step timeline stays per run, never
  summed). Lines and files = `Pipeline.PRScope` of the latest review, null
  ("—") when it did not read the whole diff; never an older run's (an
  earlier commit), never a sum of increments, and how it was derived never
  reaches the page. Files tab = every file any run listed.
- Metrics "lines reviewed" (user, 2026-11-11) = `reviewed_lines_*`, the
  files the prompt carried (never size-gated or over-budget ones), summed
  over incremental runs plus each PR's first run (`spendCTE`). A sum of
  increments on purpose, unlike the PR page: a full re-review (mention,
  rebase) re-reads counted lines and adds none, so it leans low, never high.
  NULL before 0029, never backfilled (detail cannot tell sent from named);
  the tile says how many runs that leaves out, a dash when all of them.
- Dashboard text only through `ui/src/i18n` (i18next): `de` mirrors `en`
  (`satisfies Catalog`, same placeholders), Swiss German, no `ß`. Language =
  the header switch's stored choice (`localStorage["lang"]`, same key and
  markup as ../riptide), else browser `de*` -> German, else English (user,
  2026-11-15). Counts and dates always Swiss (`locale()`: de-CH/en-CH,
  dates by explicit fields, never `dateStyle`), only words follow the
  language; never the browser's locale. Money stays its ungrouped string.
  Review text (findings, replies) stays in the language it was
  produced in; the UI labels skip reasons by code, the server's label only as fallback.
- Pill words start with a capital in both languages, `OK` not `Ok`, the
  unknown-code fallback too (user, 2026-10-26).

## Review pipeline

- `Options.Owns` re-asked at the start of `prepare` and `post`.
- A keyword mention is a staged review; a Q&A mention stages its gateway
  call (a tool loop) and posts back on the worker. Neither writes a run.
- Tool loop with read tools (`toolrounds.go`), review and Q&A: each gateway
  step on the pool, the reads on the worker between two steps, one
  Bitbucket request at most per tool call, never retried, never paged. Every
  stage reports `handedOff`, so the PR's hold lasts until the last one has
  posted. `Owns` re-asked before the reads: given up = nothing read or
  posted, the paid rounds recorded (review: a skipped attempt; Q&A: its
  call rows). At most 12 calls and 2 searches a loop (constants, never
  settings). The read tools go out only with `ContextToolHeadroomTokens`
  (34 000) free under the fit ceiling: no file is dropped to make that room,
  screenshots are fitted beside it. A review with the switch off, no tool
  support or no room = one plain call and one log line why. On by
  default (`REVIEW_CONTEXT_TOOLS`, team `context_tools`; approved
  2026-12-25). `ToolOverflow` is an error, never
  the "too large" notice: the PR fitted.
- Mention tools: the PR, team and user come from the webhook, never a model
  argument; output is an explicit allowlist struct (author lists by name,
  decided; never env names, keys, tokens, hosts, riptide URL, disable
  reasons); claims and the exclude lists from the live snapshot, never the
  Reviewer's `cfg` copy. `Run` never calls Bitbucket, except the three read
  tools: marked `Worker`, the loop hands them back and they run on the
  worker.
  `set_my_language` accepts only when the commenter's own text names the
  language and asks (a switch word, or a comment of four words or fewer);
  the posting stage stores it, with the confirmation, only when an answer
  posts. At most `MaxToolRounds` rounds of `MaxToolCallsPerTurn` calls, then
  one round with `tool_choice: none`, tools still defined; every call id
  gets a result. A profile without `none` (llmwire refuses it there) gets
  `auto` again, and a call made in the final round is not run. Tool support
  is read off the profile at startup, never required: without it a Q&A is
  one plain call.
- Self-help tools (`noergler_help`, `api_reference`, `team_cost`): offered
  in the mention Q&A tool loop only; no review, finding reply, fix,
  merge-conflict or Almanach call gets them or their text, and no other
  prompt carries handbook text (decided, 2026-12-18). Read-only, under the
  mention-tools rules above.
- Handbook (`backend/internal/prompts/help/`, compiled in) = what a PR user
  or team admin can know and do, never operator knowledge: the mention-tools
  ban list holds, the instance URL excepted; no public URL configured ->
  `$NOERGLER_URL`, never a guessed host. It changes in the same change as the
  behaviour it describes. The `faq_*` topics are generated from the dashboard
  FAQ, never written by hand; the UI golden fails when they drift.
- `api_reference` = an excerpt of the published `api/openapi.yaml`, never a
  second description of the API; operations enumerated from the spec. It
  never calls the API and writes nothing; a change needs the team secret.
- `team_cost`: the team from the webhook, never a model argument; days 7, 30
  or 90; same window and figure as the team's "by team" row (`spendCTE`,
  Almanach and key spend out). Any commenter on one of the team's PRs may
  read that team's cost, never another team's (decided, 2026-12-18).
- Each result of the three is capped at 1500 tokens (tests), never cut
  silently; `ToolHeadroomTokens` stays 4000 so the tools that read no code
  do not drop earlier on large PRs: there the read tools (34 000) go first.
- A Q&A on a PR with no reviewable files or a diff over the size limit goes
  to the model, a note with the reason in place of the diff, tools offered;
  no answer -> the fixed sentence with the reason. Any other diff fetch
  error: unanswered. The cost cap applies as everywhere.
- Draft -> ready handoff: no model call, no run, no attempt. Open = unfixed
  in the DB and the Bitbucket thread unresolved; unreadable counts open,
  deleted closed; findings unreadable from the DB leave the summary as it
  is (never safeDB there: its "none" reads as "all closed"). Banner below cost and stale (their strippers look only at
  the top); nothing open writes nothing but the removal of an old banner.
- HTTP totals logged once at the end of `post`, never deferred in the entry.
  `post` runs on the review's ctx, never the job's.
- The plan across stages carries no file bodies and no raw diff. Two
  exceptions, part of the conversation like the prompt: the cropped
  screenshot images (at most `MaxVisualImages` pairs, downscaled), and the
  tool history (messages and lines read, bounded by
  `ContextToolHeadroomTokens`). A merge-conflict request
  carries its merged files and the tree's entries, never the fetch: the
  repo is detached (`gitrepo.Repo.Detach`) before `Stage`.
- Git fetch and push are Bitbucket calls: on the worker, each worker stage
  bounded (`conflictStageTimeout`), a fetch bounded in wire bytes and in
  inflated bytes held (`MaxInflated`; the pack inflates many times over),
  a shallower fetch let go before a deeper one. A review's offer check
  fetches at the end of `post`, after the run's record (no stage of the
  review), on the worker too: one stage's timeout, one check fetching
  process-wide (`offerSlot`; a busy slot is unknown, not waited for: every
  team's reviews may end at once, each fetch up to `MaxInflated`), nothing
  kept after it. Through the
  adapter's HTTP client and go-git's session API, never `git.Remote` (its
  transport is a process-wide registry). Never a client timeout, never a
  redirect (go-git's policy `NoFollowRedirects` on top of the adapter's).
- Team semaphore before the global one, released in reverse.
- `Queue.Stop` settles on "nothing runnable", not "no key held".
- Pool work after a post (a call that posts nothing to Bitbucket) is
  `Spawn`, never a second `Stage`: Stage's tail ends the PR hold, so a Stage
  from inside post would drop the hold mid-call and later release a key a
  newer review holds. `Spawn` never touches `inflight`, so the PR's purge,
  decline, merge and next review run beside it. A spawned fn therefore:
  re-asks `Owns` and the PR's state right before every write, as `post`
  does; opens its own `httpstats` scope and logs it (the review's totals
  line is already out); and captures only the few fields it needs, built
  before Spawn, never the plan, the result or a diff. The one exception is
  the Almanach note's replayed conversation (the review prompt string and
  the model's answer): that is what the cache serves, and one prompt per
  spawned call is the documented cost of the piggyback.
- `OutcomeError` posts no notice and writes no run row (its attempt and run
  detail are written).
- `OutcomeRateLimited` (a 429, a frame with code `rate_limit_exceeded`,
  or an in-stream frame with code `429` or type `throttling_error`, the
  LiteLLM proxy's spelling, which llmwire files as upstream; never one
  naming a budget) is its own
  outcome: as `OutcomeError` at or below `trust.threshold`; above it, the
  `rate_limited` ignore (Prompt and findings).
- PR diff fingerprint: SHA-256 of the full, unfiltered PR diff without
  hunk-header line numbers, and without the `index` line of a file with
  hunks; a file with none (binary, mode-only, pure rename) keeps it, its blob
  ids being the only trace of a content change. File headers, hunk order,
  `+`/`-`, context lines and the function context after `@@` stay. A rebase
  that changes the context is reviewed. Accepted: the same change moved
  within one function under identical 3 context lines is not re-reviewed.
- The fingerprint belongs to the reviewed commit only: the PR head is read
  after the diff fetch; moved on, or cumulative diff unreadable -> NULL, and
  the next push is reviewed.
- Incremental path lost (`ErrHistoryRewritten`, merge commit in range, empty
  range diff) and the full diff's fingerprint equals the stored one: no
  review, no model call, no comment; skip reason `pr_diff_unchanged`.
  `last_reviewed_commit` moves to the pushed commit with the fingerprint only
  while the PR head is still that commit; head moved on or unread -> no
  write, pointer and fingerprint stay, the newer push's webhook decides.
  `ErrHistoryRewritten` wraps
  `ErrIncrementalDiffUnavailable`: a merge commit in range is not a rewrite.
- `rewrite_full_reviews` counts completed full reviews run because history
  was rewritten; never a target-branch merge, an unchanged-diff skip, a
  mention or a first review.
- Rewrite notice: counter >= 3, none on the PR yet, none to the pusher in
  the last 7 days (instance-wide, across PRs and teams). Pusher = the
  webhook actor, keyed by the payload's immutable Bitbucket user id (the
  name only tags); never the author as a stand-in. No actor or no id -> no
  notice, no reservation, a log line. Count only, never an amount; language
  user -> team -> de. A reply under it without a mention stays unanswered.
- Both notice slots reserved before the post (parallel PRs never
  double-post); a failed post releases both; a DB error means no notice
  (fail closed). Accepted: a failure after Bitbucket already posted can
  bring a second notice.

## Almanach

- The feed is per team, opt-in by the `almanach:` block; no block, no call,
  no row. The token is the team's identity at Almanach; the payload never
  names a team.
- A note never enters a prompt that reviews code. It is German always
  (`lang.SwissSS` in the validator), repo-scoped, and checked bluntly: shape,
  secret scan on prose only (names and paths are not prose), caps on the
  shape (name length, files, items per list) and on the whole note, never
  on prose: the note is documentation, its length follows the content, the
  total is the ceiling (user, 2026-10-28: "it's a live wiki", no sentence
  or paragraph quota). Over a cap the whole note drops, never truncated.
- The note call is a continuation of the review conversation (system,
  prompt, the final answer verbatim, the note turn), one call, strict
  schema, no retry, after the review posted; never the review's tool rounds.
  Whether the prefix cache serves it is measured on
  `almanach_calls.cache_read_tokens`, not assumed (user, 2026-10-28:
  welcome, not a dealbreaker).
- Every call leaves an `almanach_calls` row with a `note_status`, whatever
  became of the note. That ledger counts toward nothing else (Money).
- Merge stamps and sends; no model call. Emitted is marked after a 2xx, per
  run id. A merge during an in-flight round stamps and leaves the emit to the
  round, which sends its own note only: the drain of up to ten is a worker
  job, never a pool job. In flight is a count per PR, not a flag. Declined
  and deleted drop a note that is not final. A spawned round's own writes go
  through the store's PR-state guard: a declined, deleted or purged PR gets
  no note row back (`no_row`); a store fault is `store_failed`, never
  `no_row`.

## Store

- `review_runs` = successes only; failures and skips are `review_attempts`,
  written fail-open. A mention writes no attempt. `rate_limited` is an
  attempt outcome of its own, never folded into `error`.
- `ignore_reason = 'rate_limited'` is terminal: every UPDATE that clears or
  rewrites the ignore (`Reactivate`, `MarkStopped`, `MarkIgnored`) excludes
  it in its WHERE.
- A post is a finding or a blocking task, never both, in every count (user,
  2026-11-17: "entweder is es ein finding oder ein blocking task"):
  `findings_posted` leaves the run's tasks out, `tasks_posted` holds them.
  A task Bitbucket refused went up as a comment and is a finding. riptide's
  `total_findings_count` alone adds tasks back: its consumers read it so.
  Same for every act the metrics count: a SNAPSHOT task is a task, a fix
  or merge-conflict request noergler takes on a fix (a `finding_fixes` row,
  never an engagement too), a review asked by mention a run. One it only
  answers, never a fix row (not the PR's author, already applied), is an
  engagement: every comment that tags noergler or replies to it counts
  once, under one kind. `activity_events` holds one row per Bitbucket
  comment, so a replayed event or a task taken over never counts twice; a
  failed engagement handled again takes the later outcome.
- `llm_calls` = what the AI Gateway reported per call, written after its
  attempt and apart from it (a refused call row never loses the attempt's
  billed cost). A review has one row per round, unique on attempt + `round`
  (1-based); a row the database refuses leaves a gap in the numbers, the
  later ones are still written.
  Its cost is detail, never summed beside runs/attempts. A lane
  the gateway did not send is NULL, never 0. No discount/margin column
  (decided).
- Run detail `tool_calls`: tool, target, outcome, size; never a result's
  content; a secret-like target is withheld (it is the model's own text).
- `ClaimRollup` stamps `riptide_emitted_at` in the statement that reads the
  snapshot. Never hang the decline-stamp clear on the reopen's review.
- `almanach_notes`: one row per PR, replaced by run id (the round ran
  unheld), stamps set once by finalize and never touched by a round, a stub
  when finalize beats the first round (only for a PR with a row), emitted
  marked after a 2xx and never before, for the run id that was sent
  (Almanach dedupes; a lost note is the real cost). Delete never drops a
  final note. No FK to `pull_requests`: a final note survives
  `PurgeProject` until emitted; the purge drops the rest. The team slug
  follows the latest round. The review cost a note reports is `prCostSQL`.
- `reviewed_diff_sha256` is written in the same statement as
  `last_reviewed_commit`, never alone; a pointer moved without one clears
  it. A skip that writes the prior pointer back leaves it untouched.
  `rewrite_notices(user_id, last_notice_at)` and
  `pull_requests.rewrite_notice_at` are reserved in one transaction.

## Ops

- The PR diff is uncapped by default; the webhook and file bodies stay capped.
- Splunk-reserved keys renamed `splunk_<key>`, `timestamp` first.

## Diff engine

- The two header counting rules disagree on `\ No newline`: both required,
  never unify.
- Line splitting differs per call site on purpose (`\n` vs `splitlines()`).
- Search budget per review (user, 2026-12-25): four code searches, two by
  code (unchanged callers; nested rules files, user 2026-12-14, memoized per
  commit) and at most two by the model (`search_code`). All on the worker,
  never retried, never paged. A Q&A: one by code (rules files), two by the
  model.
- Unchanged-caller search: at most one per review, only for a PR into the
  default branch (the search indexes that branch alone); the PR's own files are
  left out, old paths of moved files included (the default branch holds
  their old version);
  unknown PR files (incremental, whole-PR diff unread) = no search, never
  the push's files in their place: an earlier push's file would read as
  unchanged. Code picks these names and lines,
  never the model; the lines are evidence, never an anchor. Fault or no
  search on the instance = no block, the review goes on.
