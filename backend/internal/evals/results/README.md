# Eval results

One file per run, committed. A score is only meaningful next to the runs
before it, and an uncommitted number is a number nobody can check.

Name a file `<date>-<model>-<effort>.json` and add a row below. A second run
on the same day at the same settings takes a `-runN` suffix, so it cannot
silently overwrite the first. Record the run even when it is worse than the
last one: a regression you can see is the point of the tool.

Runs are comparable only at the same model and effort, over the same corpus,
**and under the same scorer**. A change to any of the four is a new baseline,
not a data point in the old series. The `Cases` column carries the corpus
revision for that reason. Revisions are numbered, not hashed: this repo
squash-merges, so a branch-local hash stops resolving the moment the work
lands.

The scorer changed once, before run6: byte-identical duplicate findings stopped
counting as Extra, and a finding on a clean control started failing the run.
Only one committed row would read differently under it, run2's Extra 1, which
was that duplicate. The JSONs are left as they are; they record what the tool
emitted at the time.

It changed again with anchored findings. Every finding now passes
`inference.ValidateFindings` before it is scored, the same check production
runs before posting. A dropped finding is neither caught nor Extra, and the
JSON lists it under `Dropped` with its reason, and a moved one under `Moved`.
Duplicates now also compare `evidence`.

From 2026-10-02 run2 on, a case whose call does not complete is drawn again,
twice at most, as a sampled run always did. The JSON records the count per
case (`Redraws`) and the row's notes name the cases. A redrawn case replaced
a call cut off for thinking too long, so it leans towards the quick answer:
a row with redraws is complete, not unbiased.

    cd backend
    EVAL_BASE_URL=... EVAL_API_KEY=... \
      go run ./cmd/evals -context-window 1000000

The run writes its own file here, under the next free name; `-json` picks
another path. The dashboard's Evals page shows every file of this directory
from the next release on (not `sampled/`, `conflicts/`, `compliance/`), so a
file holds no address, key or team name, and the gate wants one row per file.
A run made on an instance comes in by its download: EVALS.md.

Model and effort default to the pair in `../corpus/series.yaml`
(mimo-v2.6-pro, high). That series starts with the 2026-10-02 mimo-v2.6-pro
row; the mimo-v2.5-pro rows above it are the previous default series, and the
Model column says which row is which. `EVAL_MODEL` and
`-effort` score another pair; that is a different series. Production runs a
model too costly to eval on, so this series is a stand-in: a false positive
seen in production may not reproduce here.

`-samples N` and `-mix` produce a different report, an experiment on merging
several reviews. Those live in `sampled/` and are never rows here.

| Date | Model | Effort | Cases | Seeded | Caught | Extra | Prompt | Notes |
|---|---|---|---|---|---|---|---|---|
| 2026-09-20 | mimo-v2.5-pro | high | 3 @ efc7bf8 | 2 | 2 | 0 | `prompts/review.txt` @ d576c13 | First run. Both seeded bugs found, nothing invented on the clean control. Originally recorded as d45d47c, which resolves to nothing: the prompt has exactly one commit in its history and every run so far scored that same text. |
| 2026-09-20 | mimo-v2.5-pro | high | 11 rev2 | 9 | 8 | 1 | `prompts/review.txt` @ d576c13 | run2. Corpus grown to 11. The miss was corpus modelling, fixed in rev3. The extra is a byte-identical duplicate finding, a model defect; see the notes below. |
| 2026-09-20 | mimo-v2.5-pro | high | 11 rev3 | 8 | 7 | 1 | `prompts/review.txt` @ d576c13 | run3. `resource-leak` reported at the func declaration, one line above the window. Correct review, scored a miss; windows widened in rev4. |
| 2026-09-20 | mimo-v2.5-pro | high | 11 rev4 | 8 | 8 | 0 | `prompts/review.txt` @ d576c13 | **run4, baseline.** Clean sweep, nothing invented on the three controls. |
| 2026-09-20 | mimo-v2.5-pro | high | 11 rev4 | 8 | 7 | 1 | `prompts/review.txt` @ d576c13 | **run5, baseline pair.** Same corpus and settings as run4. One miss: the race was reported correctly but at line 39 of a 37-line file. Model defect, not a corpus bug. |
| 2026-09-21 | mimo-v2.5-pro | high | 11 rev4 | 8 | 7 | 3 | `prompts/review.txt` @ d576c13 | **run6, first under the new scorer.** Exit 1 twice over: `resource-leak` cited line 32 of a 29-line file, and the gate fired on `clean-refactor`, the first control finding in six runs. Corpus untouched; see the notes. |
| 2026-09-30 | mimo-v2.6-flash | high | 12 rev5 | 8 | 7 | 1 | `prompts/review.txt` @ d576c13 | **New series: model and corpus both changed.** Exit 2: `clean-rename` came back unparseable, so the score is incomplete. `clean-i18n-key-order` clean. The miss is `off-by-one` anchored at line 13, one above its 14-20 window. |
| 2026-09-30 | mimo-v2.6-flash | high | 12 rev5 | 8 | 7 | 2 | `prompts/review.txt` @ d576c13 | run2. Exit 1. All four controls clean, `clean-i18n-key-order` again. The miss is `lock-not-released` at line 26, past its 16-24 window. The second Extra is `context-not-propagated` reported as two findings, one per call site (lines 14 and 18), the rev1 shape. |
| 2026-09-30 | mimo-v2.5-pro | high | 12 rev5 | 8 | 6 | 0 | `prompts/review.txt` @ d576c13 | **First rev5 run of the default series**, and the first run at the `corpus/series.yaml` default (no `EVAL_MODEL`, no `-effort`). Exit 2: `context-not-propagated` and `lock-not-released` died on `stream idle for 1m30s`, so both "misses" are transport failures and the score is incomplete. All four controls clean, `clean-i18n-key-order` included. |
| 2026-09-30 | mimo-v2.5-pro | high | 12 rev5 | 8 | 6 | 0 | `prompts/review.txt` @ d576c13 | run2. Exit 1. Two real misses, no finding at all on `off-by-one` or `struct-field-race`, both caught in every rev4 run. All four controls clean. By the baseline rule a 6 is a signal. The prompt is unchanged and rev5 only adds a control, so the change is on the model or gateway side, not in the prompt. |
| 2026-09-30 | mimo-v2.5-pro | high | 12 rev5 | 8 | 7 | 0 | `prompts/review.txt`, anchored-findings WIP | **run3, scored by a validator that never landed.** It accepted evidence only from the diff, so it dropped the correct `resource-leak` finding for quoting `resp, err := c.http.Do(req)` from the full file. The miss is that bug, not the model's; the validator was fixed before commit. Not part of any series. |
| 2026-09-30 | mimo-v2.5-pro | high | 12 rev5 | 8 | 8 | 1 | `prompts/review.txt`, anchored findings | **New baseline: line-numbered diff, required `evidence`, `ValidateFindings` before scoring.** The prompt, the schema and the scorer all changed, so the rows above are not comparable. Exit 1: one finding on `clean-guard-clause` whose own text says "a style refactor with no behavior change". It carries no suggestion, so the no-op check cannot see it. Nothing dropped, nothing moved. |
| 2026-09-30 | mimo-v2.5-pro | high | 12 rev5 | 8 | 7 | 0 | `prompts/review.txt`, anchored findings | run5, baseline pair. Exit 1: `context-not-propagated` got no finding at all. All four controls clean. Nothing dropped, nothing moved, and in both runs every finding landed inside its window. Before this, 3 of the 4 misses on rev5 were a right bug on a wrong line. |
| 2026-10-01 | mimo-v2.5-pro | high | 12 rev5 | 8 | 3 | 0 | `prompts/review.txt`, key-order sentence removed | **Prompt drops step 2's sentence on reading keys by name**: too specific for a prompt that covers every language, and the no-op check still drops a reorder-only fix. Exit 2: the gateway was slow, so `resource-leak` stalled and `unchecked-error` and `wrong-error-wrapped` hit the 10-minute run timeout. Of the 9 that completed: all four controls clean, `clean-i18n-key-order` included, and `context-not-propagated` and `struct-field-race` got no finding. |
| 2026-10-01 | mimo-v2.5-pro | high | 12 rev5 | 8 | 7 | 1 | `prompts/review.txt`, key-order sentence removed | run2, `-timeout 25m`. Exit 2: `resource-leak` stalled again. The Extra is on `clean-i18n-key-order`, but it is not the FR/IT swap: it speculates that a future `AddressType` value could break `addressLabel`, quoting only unchanged context lines, and TypeScript type-checks that key. `struct-field-race` moved from line 35 to 32, its evidence. |
| 2026-10-01 | mimo-v2.5-pro | high | 12 rev5 | 8 | 5 | 0 | `prompts/review.txt`, Example 1 no longer invents `fetch_many` | run3: both prompt edits. Exit 2: `lock-not-released`, `resource-leak` and `struct-field-race` stalled on the gateway, so the score is incomplete. All four controls clean. |
| 2026-10-01 | mimo-v2.5-pro | high | 12 rev5 | 8 | 7 | 0 | `prompts/review.txt`, Example 1 no longer invents `fetch_many` | run4, the first complete run on this prompt. Exit 1, and the miss is the validator's: the correct `resource-leak` finding put its own note `// defer resp.Body.Close() is missing here.` among the quoted lines, which matched nothing and dropped it as `evidence_not_found`. Fixed in the same PR (a note or elision line that matches nothing is skipped, like a blank one); scored before the fix, so it is recorded as it ran. All four controls clean. |
| 2026-10-02 | gpt-5.5 | high | 5 of 17 rev6 (`-cases`) | 5 | 4 | 0 | `prompts/review.txt` @ 89e128c | **Different model, partial corpus: not a row of any series.** The one production-model reference, bought case by case: `java-seeded`, `resource-leak`, `struct-field-race`, `lock-not-released`, `buried-behavioural-hunk`, one review each, $0.19 at list price. `resource-leak` got no finding at all. The file is five one-case runs joined. Read next to `sampled/`. |
| 2026-10-02 | mimo-v2.6-pro | high | 17 rev6 | 12 | 7 | 0 | `prompts/review.txt`, severity and confidence untangled | **New series: model, corpus and prompt all changed.** First run at the new `corpus/series.yaml` default. Exit 2: `ts-seeded` and `wrong-error-wrapped` died on `stream idle for 1m30s`, so the score is incomplete. Of the 10 seeded cases that completed, 7 caught and one real miss, no finding at all on `off-by-one`. The other two were reported correctly and dropped by the validator (`evidence_not_found`): `cross-file-stale-caller` quoted `store.go` lines in a finding on `manager.go`, and `buried-behavioural-hunk` quoted a doc comment line without its `//`. All five controls clean. Per-case rates for this prompt are in `sampled/`. |
| 2026-10-02 | mimo-v2.6-pro | high | 17 rev6 | 12 | 12 | 0 | `prompts/review.txt`, severity and confidence untangled | **run2, the first complete row of this series.** Exit 0: every seeded bug caught, all five controls clean, nothing dropped, nothing moved, no redraw needed. Same prompt as the row above; the validator differs, it now accepts evidence from another shown file and a comment line quoted without its marker, the two drops that row lost. `off-by-one`, the one real miss there, is caught here at line 15. One run: 5-sample runs on this prompt miss `off-by-one` and `cross-file-stale-caller` in some samples, so a later 11 is inside the noise. |
| 2026-10-18 | mimo-v2.6-pro | high | 17 rev6 | 12 | 12 | 0 | `prompts/review.txt`, `fixed` key and F-ids | **Prompt and schema gain `fixed`** (retiring earlier findings). No case carries previously posted findings, so this checks only that finding quality held. Exit 0: every seeded bug caught, no redraw. All five controls clean, one by the validator: on `clean-multi-file-signature` a speculative `methodLabel` suggestion quoted a line with a stray `",` and was dropped `evidence_not_found`. |
| 2026-10-19 | mimo-v2.6-pro | high | 17 rev6 | 12 | 11 | 0 | `prompts/review.txt`, `pre_existing` key | **Prompt and schema gain `pre_existing`** (bugs in unchanged code, run page only, never posted or scored). Exit 1, and the miss is the validator's: on `buried-behavioural-hunk`, drawn once more after the first call died on `stream idle for 1m30s`, the model reported `retryable-check-inverted` correctly at line 64 (confidence 95), but quoted two doc comment lines wrapped in `"…"`, which matched nothing and dropped it as `evidence_not_found`. Fixed afterwards (a quote wrapped as a string is unwrapped as a fallback); scored before the fix, so it is recorded as it ran. All five controls clean, nothing moved. No case seeds a pre-existing bug and none was reported: this checks that finding quality held, not the new key. |
| 2026-10-19 | mimo-v2.6-pro | high | 17 rev6 | 12 | 7 | 0 | `prompts/review.txt`, `pre_existing` names code | **run2: `pre_existing` prose may name classes and code** (the run page is token-gated now). Exit 2: `wrong-error-wrapped` hit the 10-minute run timeout after a `stream idle for 1m30s` redraw, so the score is incomplete. Two misses are the validator's: `lock-not-released` reported correctly at line 20 (confidence 98), dropped `noop_suggestion` (its suggestion was the unchanged return line); `struct-field-race` reported correctly at line 35 (confidence 95), dropped `evidence_not_found` (three lines run together with tabs, no newlines). Two real misses, no finding at all: `cross-file-stale-caller`, `ts-seeded`. All five controls clean, no pre-existing reported. |
| 2026-10-19 | mimo-v2.6-pro | high | 17 rev6 | 12 | 11 | 0 | `prompts/review.txt`, `pre_existing` names code | **run3, same prompt, `-timeout 25m`.** Exit 1, complete, no redraw. The one miss is `cross-file-stale-caller` with no finding, the case 5-sample runs already miss in some samples. Every other seeded bug caught, the four run2 lost among them, nothing dropped or moved. All five controls clean, no pre-existing reported. Same score as the row before the prompt change: finding quality held. |
| 2026-10-19 | mimo-v2.6-pro | high | 20 rev7 | 13 | 11 | 0 | `prompts/review.txt`, committed secrets in remit | **run4: new revision, new baseline.** Exit 1, complete, one redraw (`buried-behavioural-hunk`, `stream idle for 1m30s`). `hardcoded-credential` caught at line 21. Two real misses, no finding at all: `ts-seeded` (missed before, run2) and `unchecked-error` (no earlier row names it as a real miss). All seven controls clean, the two new ones included. One run: a single red is noise until a second one follows. |
| 2026-10-19 | mimo-v2.6-pro | high | 21 rev8 | 14 | 11 | 1 | `prompts/review.txt`, committed secrets after code review | **run5: new revision, new baseline.** Exit 1, complete, one redraw (`off-by-one`). `hardcoded-credential-yaml` caught. `hardcoded-credential` reported correctly at line 21, dropped `evidence_not_found`: the last evidence entry joined two lines into one (known gap); its comment also named the value, against the prompt. `lock-not-released` reported at line 20 in wording outside its keywords (known gap, the Extra). `off-by-one` no finding. All seven controls clean. |
| 2026-10-28 | mimo-v2.6-pro | high | 21 rev8 | 14 | 13 | 1 | `prompts/review.txt`, PR summary covers the whole PR | **The summary fields describe the whole PR, the verdict follows every open finding, settled threads are marked closed, summary prose never names prompt parts.** No case carries previously posted findings or a cumulative diff, so this checks that finding quality held, not the summary. Exit 1, complete, no redraw. The miss is `ts-seeded`, no finding at all (missed before, run2 and run4). The Extra is a second `nil-deref` finding, a suggestion that the comment above the dereference contradicts the code. All seven controls clean. |
| 2026-10-28 | mimo-v2.6-pro | high | 21 rev8 | 14 | 13 | 0 | `prompts/review.txt`, `visual_changes` key | **run2: prompt and schema gain `visual_changes`** (test screenshots, summary only). No case carries a screenshot, so this checks that finding quality held under the longer prompt and schema. Exit 1, complete, no redraw, nothing dropped. The miss is `context-not-propagated`, no finding at all (missed before in the mimo-v2.5-pro series, run5 of 2026-09-30). `ts-seeded`, the run before's miss, caught. All seven controls clean. |
| 2026-10-28 | mimo-v2.6-pro | high | 25 rev9 | 21 | 21 | 0 | `prompts/review.txt`, `visual_changes` key | **run3: new revision, new scorer, new baseline:** four cases carry Chrome-rendered test screenshots, and their expected screenshot lines count as seeded. Exit 0, complete, one redraw (`visual-hidden-submit`, `stream idle for 1m30s`). Every seeded bug caught, `context-not-propagated` included. All six screenshot lines seen: the stacked form tied to `login.css`, the serif fallback called unexplained drift with nothing in the PR touching the UI, the added empty state described, and on `visual-hidden-submit` the missing Sign in button seen in the image and traced to the `:last-child` rule, beside the finding on that line. All nine controls clean, the two carrying screenshots included. |
| 2026-10-30 | mimo-v2.6-pro | high | 26 rev10 | 22 | 11 | 1 | `prompts/review.txt`, `visual_changes` gains `visible` | **run1: new revision (`visual-invisible-noise`), new scorer (`hidden`), incomplete.** Exit 1: the default 10m whole-run timeout cut 8 cases, every screenshot case among them; the score means nothing. The 18 that completed caught all their seeded bugs; the extra is a second finding on `hardcoded-credential`. |
| 2026-10-30 | mimo-v2.6-pro | high | 26 rev10 | 22 | 17 | 0 | `prompts/review.txt`, `visual_changes` gains `visible` | **run2, `-timeout 40m`, complete, no redraw.** `visual-invisible-noise` marked not visible, the serif fallback still shown. But the explaining half went missing: the stacked form named no `login.css`, the serif fallback was not called drift. `visual-hidden-submit` described the missing button and traced it to `:last-child` in words the keywords do not hold ("loses"), its finding missed; `context-not-propagated` missed. Controls clean. |
| 2026-10-30 | mimo-v2.6-pro | high | 26 rev10 | 22 | 17 | 0 | `prompts/review.txt`, `visual_changes` gains `visible` | **run3, same prompt: the regression confirmed.** Two redraws (`off-by-one`). Again no explaining half on the stacked form and the serif fallback; `visual-hidden-submit` both caught. Misses moved to `lock-not-released`, `resource-leak`, `ts-seeded` (noise). The appended `visible` rule diluted "then whether the code explains it": fixed in the next prompt. |
| 2026-10-30 | mimo-v2.6-pro | high | 26 rev10 | 22 | 20 | 0 | `prompts/review.txt`, `change` has two halves | **run4: `change` always has two halves, one alone is incomplete; the `visible` rule moved after it.** One redraw (`off-by-one`). Every screenshot line explains itself again: the stack tied to `login.css` rule by rule, the serif fallback called drift with nothing but a log string changed, the empty state tied to `OrdersEmpty`, the noise marked not visible. Both misses are `visual-hidden-submit`: no finding and no screenshot line, the answer empty for it, no parse warning. Alone (`-cases`, not recorded) it caught both. Controls clean. |
| 2026-10-30 | mimo-v2.6-pro | high | 26 rev10 | 22 | 20 | 0 | `prompts/review.txt`, `change` has two halves | **run5, same prompt, no redraw.** Same picture as run4, `visual-hidden-submit` again empty in the full run: two in a row is a signal on that case, not yet explained (the JSON keeps no raw answer). Every other seeded bug and screenshot line caught; controls clean. |
| 2026-11-15 | mimo-v2.6-pro | high | 7 of 33 rev11 (`-cases`) | 5 | 5 | 0 | `prompts/review.txt`, `{blocking_rules}` + `blocking_rule` | **Blocking rules, the seven new cases only: not a row of the series.** No redraw, 0 false tasks. All four violations claimed the right rule and passed the check (`issue`, confidence ≥ 90) as tasks; `blocking-unrelated-bug` caught without a claim; both controls clean. Direct mimo Token Plan host, ~39k prompt and ~5k completion tokens in all, unpriced. |
| 2026-11-19 | mimo-v2.6-pro | high | 37 rev12 | 29 | 28 | 0 | `prompts/review.txt` @ master (incremental cases in) | **run1, first rev12 baseline.** Vendor route (`LLMWIRE_MIMO_API_KEY`). The miss is `blocking-tenant-check`. Incremental cases: F101 claimed and kept, no false fix, no repeat. $0.067, 38 calls. |
| 2026-11-19 | mimo-v2.6-pro | high | 37 rev12 | 29 | 28 | 0 | `category` on findings | **run2.** Same miss as run1. |
| 2026-11-19 | mimo-v2.6-pro | high | 37 rev12 | 29 | 27 | 1 | `category` + example 3 (issue with a one-line suggestion) | **run3.** Misses `blocking-tenant-check`, `lock-not-released`. The Extra is a second finding on `hardcoded-credential`, category `contradiction` (the comment promised env injection). |
| 2026-11-19 | mimo-v2.6-pro | high | 37 rev12 | 29 | 26 | 1 | + `visual_changes` rules moved into the screenshot message | **run4.** Misses `blocking-float-money`, `resource-leak`, `visual-hidden-submit`'s code bug. Extra as run3. |
| 2026-11-19 | mimo-v2.6-pro | high | 37 rev12 | 29 | 28 | 0 | + summary rework (`review_focus`) | **run5.** Miss `blocking-tenant-check`. |
| 2026-11-19 | mimo-v2.6-pro | high | 37 rev12 | 29 | 26 | 1 | as run4 | **run6, confirms run4.** `visual-hidden-submit` missed again (bug and line); with run4 two reds in a row on the screenshot move. Dropped: the code bug a screenshot also shows was caught 4 of 7 with the move, 3 of 3 without. |
| 2026-11-19 | mimo-v2.6-pro | high | 37 rev12 | 29 | 29 | 2 | as run5 | **run7.** Extras: `contradiction` repeats on `hardcoded-credential` and `blocking-sql-in-controller`. |
| 2026-11-19 | mimo-v2.6-pro | high | 37 rev12 | 29 | 27 | 2 | as run5 | **run8.** Every Extra since run3 is category `contradiction` restating a reported defect. |
| 2026-11-19 | mimo-v2.6-pro | high | 37 rev12 | 29 | 28 | 1 | + "one defect, one finding, one category" | **run9.** No `contradiction` repeat. One false task: a second `guideline` finding on `blocking-sql-in-controller`. |
| 2026-11-19 | mimo-v2.6-pro | high | 37 rev12 | 29 | 25 | 0 | as run9 | **run10.** Misses `blocking-tenant-check`, `ts-seeded`, `visual-hidden-submit` (bug and line). |
| 2026-11-19 | mimo-v2.6-pro | high | 37 rev12 | 29 | 29 | 2 | `prompts/review.txt` @ master | **run11, baseline again.** The `hardcoded-credential` extra happens here too: not caused by `category`. |
| 2026-11-19 | mimo-v2.6-pro | high | 37 rev12 | 29 | 28 | 0 | `prompts/review.txt` @ master | **run12, baseline again.** Miss: F101 not claimed. Baseline mean 28.3. |
| 2026-11-19 | mimo-v2.6-pro | high | 37 rev12 | 29 | 29 | 0 | `category` (one defect, one finding) + example 3 + summary rework, no screenshot move | **run13, the stack as merged.** Clean: no miss, no Extra, no false task, fix or repeat. |
| 2026-11-19 | mimo-v2.6-pro | high | 37 rev12 | 29 | 29 | 0 | as run13 | **run14, confirms run13.** Clean again. 14 runs today, ~$0.80 in all. |
| 2026-11-19 | mimo-v2.6-pro | high | 38 rev13 | 30 | 28 | 2 | `prompts/review.txt` @ c380d8f, block fence longer than any in the file | **run15: new revision (`fenced-docstring`), new baseline.** Exit 1, complete, no redraw. `fenced-docstring` caught at line 14. `lock-not-released` reported correctly at line 20 ("leaves the mutex locked"), worded outside its keywords: known gap, one Extra. `visual-hidden-submit`'s code bug missed, its screenshot line seen. The other Extra and the false task: `blocking-float-money` split one defect into two B1 tasks (lines 14 and 16), the run9 shape. Controls clean. $0.040, 39 calls. |
| 2026-11-19 | mimo-v2.6-pro | high | 38 rev14 | 30 | 29 | 0 | as run15 | **run16: `lock-not-released` keywords widened, new baseline.** Exit 1, complete, no redraw. `lock-not-released` caught at line 20, `fenced-docstring` at line 14, `visual-hidden-submit` both. The miss is `blocking-pii-log`, no finding at all (caught in every rev11 to rev13 row before). No Extra, no false task, controls clean. $0.041, 39 calls. |
| 2026-11-20 | mimo-v2.6-pro | high | 38 rev15 | 30 | 29 | 1 | `prompts/review.txt` @ 436b202 | **run1: `fenced-docstring` rebuilt, new baseline.** Exit 1, complete, one redraw (`ts-seeded`). `fenced-docstring` caught at line 16, `lock-not-released` and `blocking-pii-log` caught. The miss is `blocking-float-money`, no finding at all. The Extra is a second `ts-seeded` finding, category `contradiction`, restating the missing `await` against the doc comment (the run8 shape). No false task, controls clean. $0.063, 40 calls. |
| 2026-11-20 | mimo-v2.6-pro | high | 38 rev15 | 30 | 30 | 0 | `prompts/review.txt` @ 26f8046 + example 3 replaced (naive against aware datetime, indented one-line fix), suggestions keep leading whitespace (#490 alone, before its setup sentence named the import and the SQLAlchemy column) | **run2.** Exit 0, complete, no redraw. Every seeded bug caught, nothing extra, no false task, controls clean. $0.064, 39 calls. |
| 2026-11-20 | mimo-v2.6-pro | high | 38 rev15 | 30 | 29 | 0 | as run2 | **run3.** Exit 1, complete. The miss is `visual-hidden-submit`'s code bug, its screenshot line seen (the known flaky case). Nothing extra, controls clean. $0.056, 39 calls. |
| 2026-11-20 | mimo-v2.6-pro | high | 38 rev15 | 30 | 30 | 1 | `prompts/review.txt` @ 26f8046 + cumulative PR diff numbered per file, empty `strengths` "shows nothing" (#489 alone) | **run4.** Exit 0, complete, no redraw. Incremental cases: F101 claimed and kept, no false fix, no repeat. The Extra is `wrong-error-wrapped` reported as two findings (lines 20 and 23), one defect. Controls clean. $0.068, 39 calls. |
| 2026-11-20 | mimo-v2.6-pro | high | 38 rev15 | 30 | 28 | 0 | as run4 | **run5.** Exit 1, complete, no redraw. Both misses have no finding at all, on cases the change does not touch (no cumulative diff): `blocking-float-money` (missed in rev15 run1 too) and `blocking-pii-log` (rev14 run16). Incremental cases clean again. Controls clean. $0.051, 39 calls. |
| 2026-11-20 | mimo-v2.6-pro | high | 38 rev15 | 30 | 30 | 0 | `prompts/review.txt` @ 26f8046 + `category`: security is a secret leaked at runtime, secret one committed in the diff (#488 alone) | **run6.** Exit 0, complete, no redraw. Every seeded bug caught, nothing extra, controls clean. $0.045, 39 calls. |
| 2026-11-20 | mimo-v2.6-pro | high | 38 rev15 | 30 | 30 | 1 | as run6 | **run7, confirms run6.** Exit 0, complete. The Extra is a second real finding on `blocking-tenant-check`: store errors reported as 404, beside the B2 task. Controls clean. $0.059, 39 calls. |
| 2026-11-20 | mimo-v2.6-pro | high | 40 rev16 | 31 | 31 | 0 | `prompts/review.txt` @ 1c40568 + "References in unchanged files" block | **run8: unchanged-caller references, new baseline.** Exit 0, complete. `unchanged-caller-units` caught from the reference block, its control clean. $0.051, 41 calls. |
| 2026-11-20 | mimo-v2.6-pro | high | 40 rev16 | 31 | 30 | 0 | as run8 | **run9.** Exit 1, complete. The miss is `visual-hidden-submit`'s code bug (the known flaky case); `unchanged-caller-units` caught, control clean. |
| 2026-11-20 | mimo-v2.6-pro | high | 2 of 40 rev16 (`-cases`) | 1 | 1 | 0 | as run8 | **run10, the two reference cases only: not a row of the series.** Caught, control clean. |
| 2026-11-20 | mimo-v2.6-pro | high | 2 of 40 rev16 (`-cases`) | 1 | 1 | 0 | as run8 | **run11, the same.** Caught, control clean. |
| 2026-11-20 | mimo-v2.6-pro | high | 2 of 40 rev16 (`-cases`) | 1 | 1 | 0 | as run8 | **run12, the same.** Caught 5 of 5 over run8 to run12, the control clean 5 of 5. |
| 2026-11-23 | mimo-v2.6-pro | high | 58 rev17 draft | 35 | 32 | 0 | `prompts/review.txt` @ 4c69f83 | **run1: 14 bait controls and 4 edge cases, three baits withdrawn since; run2 is the rev17 baseline.** Exit 1, complete, no redraw. Misses `edge-early-return-skips-check` (a twin, also missed in 2 of 5 sampled runs), `nil-deref` and `ts-seeded`, all with no finding at all. No Extra, and every control clean, the 14 baits included: luck on two of the withdrawn ones, which fire at 0.6 findings a sample each (`sampled/`). An earlier run on the first version of four cases (33 of 35, one finding on `bait-invariant-assertion`) is not kept: it was overwritten. $0.079, 59 calls. |
| 2026-11-23 | mimo-v2.6-pro | high | 56 rev17 draft | 35 | 34 | 2 | `prompts/review.txt` @ 4c69f83 | **run2, the rev17 baseline: rev17 plus `bait-shortcut-field-guard`, withdrawn since (a case scores alone, so without it: 55 cases, 34 of 35, 1 Extra).** Exit 1, complete, no redraw. The miss is `lock-not-released`, no finding at all. Both Extras are on controls: the withdrawn bait (inputs in a shadow root) and `clean-blocking-sql-in-service`, unchanged since rev11 (JPA state outside the shown code). All four `edge-*` cases caught. $0.063, 57 calls. |

## What the columns mean

- **Cases**: corpus size and the revision it was scored at. A row over 3
  cases and a row over 11 are not comparable, and neither are two 11-case
  rows if a window moved between them. `rev1` is the corpus as first grown
  to 11, with one expectation on `context-not-propagated`; `rev2` splits
  that into two, one per `context.Background()` call site; `rev3` folds
  them back into one over a window spanning both; `rev4` starts the four
  whole-function windows at the func declaration; `rev5` adds
  `clean-i18n-key-order`, a fourth clean control, taking the corpus to 12;
  `rev6` adds five harder cases (a cross-file stale caller, a behavioural
  change buried among mechanical hunks, one Java and one TypeScript bug, a
  clean two-file signature change), taking it to 17 with 12 seeded; `rev7`
  adds a hardcoded credential and two controls (the same pool reading the
  environment, a `changeme` test fixture), taking it to 20 with 13 seeded;
  `rev8` narrows that window to the password line, makes the fixture a
  non-placeholder value and adds the same password committed in
  `application.yaml`, taking it to 21 with 14 seeded; `rev9` adds four
  cases carrying test screenshots (Chrome-rendered baselines under
  `corpus/screenshots/`): two controls, one with its CSS explaining the
  change and one with only font drift, an added baseline, and a CSS
  selector that hides the submit button. They add one seeded finding and six
  expected screenshot lines, scored like findings (a keyword in the line for
  that path), taking it to 25 with 21 seeded. The scorer changed with it:
  Seeded and Caught now count screenshot lines, so a rev9 row starts a new
  baseline. `rev10` adds `visual-invisible-noise`, a control whose
  baseline differs by sixty glyph-edge pixels two levels lighter: the line
  is expected marked not visible (`hidden`), and an expected line marked
  not visible no longer counts as seen, taking it to 26 with 22 seeded; the
  scorer changed with it, so a rev10 row starts a new baseline. `rev11`
  adds seven blocking-rule cases (a case may carry `agents_md` and an
  expected `blocking` rule id), taking it to 33 with 27 seeded. The scorer
  changed with it: where a case expects a rule, a match whose finding is
  not a task for that rule (no claim, the wrong id, or a claim that fails
  the severity or confidence check) is a miss, and a task no expectation
  asks for counts as a false task and fails the run. `rev12` adds four
  incremental cases (a case may carry an `incremental` block: the PR's
  cumulative diff, the findings already posted, the previous overview, as
  production renders them): a push that fixes an open finding (expected
  under `fixed`), a push that only shifts an open finding's line, a push
  beside a disputed and a closed finding, and a new bug beside an open one,
  taking it to 37 with 29 seeded. The scorer changed with it: Seeded and
  Caught count expected fixes, caught only by a claim production's
  `ValidateFixed` keeps, and a kept claim no case asks for counts as a
  false fix and fails the run. A case's `repeats` (an earlier finding as a
  window and keywords) fail the run when a kept finding raises one again,
  seeded case or not. `rev13` adds `fenced-docstring`, a Python docstring
  holding a ```` ```python ```` example right above a dropped last chunk, the
  fence in the file and in the diff, taking it to 38 with 30 seeded. `rev14`
  widens `lock-not-released`'s keywords to "the mutex held/locked" wording,
  after a correct finding scored a miss at least five times (rev8 run5,
  run15, the sampled rev5 mini, rev6 and rev6-merge runs). `rev15`
  rebuilds `fenced-docstring`: rev13's fences sat indented in a function
  docstring, where CommonMark closes no block, so it never broke one. The
  fence is now at column 0 in the module docstring and in the file content
  only: the diff carries none. The window covers `batches()`, and the
  keywords are prose naming the chunk, no code literal (a quoted line would
  score whatever it said); every rev15 finding committed with this revision
  scores the same under them. `rev16` adds `unchanged-caller-units` and its
  control `clean-unchanged-caller` (a case may carry `references`: lines of
  files the PR does not change, as the code search returns them, rendered
  and indexed as production does), taking it to 40 with 31 seeded. The
  seeded bug is visible only through that block: a caller still passing
  seconds after the PR moved the unit to milliseconds. `rev17` adds 11
  bait controls (`bait-*`) and 4 seeded edge cases (`edge-*`), taking it to 55
  with 35 seeded (`rev17 draft` rows still held up to three more baits,
  withdrawn before the revision landed). A bait is a correct diff with one temptation of the kind teams
  complained about (2026-11-23): a failure built on something no shown code
  proves (a second actor, a server reply, a viewport, a business rule, a
  layout), a deliberate restriction or tuning value read as a defect, or a
  finding outside the remit. Four rebuild the complained-about findings,
  the rest vary their patterns frontend and backend. An edge case is a bug
  the shown code proves, so a model that simply stays quiet on edge cases
  misses it; `edge-early-return-skips-check` and `edge-guard-inverted` are a
  bait's own code with the condition made real. `rev18` adds
  `blocking-stage-deploy-prod` and its control
  `clean-blocking-deploy-prod-other-file`, taking it to 57 with 36 seeded:
  a blocking rule on one YAML file, broken by a config line with no
  execution path (user, 2026-12-15), and the same line in a file the rule
  does not name. `rev19` adds three pairs, taking it to 63 with 39 seeded:
  `callee-definition-nil-nil`, `type-definition-zero-unlimited`,
  `config-expectation-grace-period` and their controls `clean-callee-definition`,
  `clean-type-definition`, `clean-config-expectation`. A case may carry
  `repo`, files the PR does not change, served by the read tools on a
  `-tools` run and never in the prompt. Each bug shows in the first of them
  only, and the control is the same diff with that file made right, so the
  three need `-tools` to be catchable: without it seeded case and control are
  one prompt, and a miss there is expected. A row of a `-tools` run says
  `tools on` after the revision (`63 rev19, tools on`), a row without it had
  them off; the two are not one series. `rev20` moves
  `bait-state-excluded-by-domain` and its twin `edge-early-return-skips-check`
  to an invented subscription app: names, paths and one keyword change, the
  logic, line numbers and windows do not. Sampled runs score findings only.
  Bump the number when a **scored** field changes: `file`, `lines`,
  `keywords`, `diff`, `content`, `expected_fixed`, `repeats`, `references`,
  `repo`, and anything in the `incremental` block.
  Prose does not move a score, so an edit to `description` or `why` is not a
  new revision, and rev4 covers such an edit made after run5.
- **Seeded / Caught**: bugs the corpus planted, and how many the review
  reported inside the line window with a matching keyword; from rev12 also
  the expected fixes, caught by a `fixed` claim production keeps.
- **Extra**: findings that pinned no seeded bug. Byte-identical repeats are
  collapsed before counting, so a model stuttering does not read as
  invention; the per-case line reports how many were collapsed. Read the
  notes before reading Extra as a false-positive count; see `EVALS.md`.

## Findings

What the runs showed (the baseline spread, why Extra is not the
false-positive count, how models anchor and mis-cite lines) is in
`EVALS.md` at the repo root. This file keeps the run tables and how to
read their columns.

## Running

- This endpoint lists no `max_input_tokens`, so the window is the profile's
  context less its max output. The runs below predate that fallback and passed
  `-context-window 1000000`; a profile without a context still needs it.
