# Security-scan eval results

Scores the daily security scan's two calls on whole files
(`prompts/security_scan.txt`, `prompts/security_judge.txt`), one chunk per
case, as production sends it: `RenderSecurityScanPrompt`, `SecurityScan`,
`ValidateScanFindings` on `diff.IndexFiles`, the per-answer fingerprint
dedupe, then the judge on what was kept, its verdicts through
`CheckVerdicts`. Never a row in `../README.md`: other prompts, another
corpus (`../../scan/`), another scorer.

    cd backend
    EVAL_BASE_URL=... EVAL_API_KEY=... \
      go run ./cmd/evals -scan -parallel 3 -timeout 25m \
      -json internal/evals/results/scan/<date>-<model>-<effort>.json

A direct mimo Token Plan key goes in `LLMWIRE_MIMO_API_KEY`, with no
`EVAL_BASE_URL` or `EVAL_API_KEY` (the vendor route). Model and effort
default to `../../corpus/series.yaml`. `-cases` buys a few cases, `-usage`
logs every call's tokens. One answer per case; `-samples` and `-prompt` are
refused.

## Scoring

Blunt, never a model. A kept finding catches an expected entry when the
file is equal, the line ranges overlap within 5 lines and the category is
equal; the nearest entry wins.

| Column | Meaning |
|---|---|
| Seeded / Caught | expected entries / those a kept finding caught |
| Extra | kept findings that catch nothing (category misses included) |
| Cat. miss | right place, wrong category: listed, never a catch |
| Dropped | findings `ValidateScanFindings` refused, by reason in the JSON |
| Crit. caught | critical entries whose finding the judge rated critical, of those expected |
| Crit. FP | critical verdicts on a finding that catches no critical entry: a report that should not go out |
| Judge alone | the expected entries and the controls' bait candidates sent to the judge directly; verdicts agreeing with the case (critical exactly when it says so) |

Exit 1 on a case whose calls all answered: a seeded vulnerability missed, a
finding kept on a control, or a critical false positive. The judge alone is
reported, never a failure. A call that never answered (redrawn twice) is
exit 2.

`critical` in the corpus follows the four conditions of
`security_judge.txt`; where a case is borderline (reflected XSS, SSRF that
returns only a title) it takes the lower verdict, as the prompt tells the
judge to. The credentials in the corpus are invented and shaped to stay
clear of the gate's secret scan.

| Date | Model | Effort | Cases | Seeded | Caught | Extra | Cat. miss | Dropped | Crit. caught | Crit. FP | Judge alone | Notes |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
