package scan

import (
	"context"
	"fmt"
	"slices"
	"strings"
	"time"

	"github.com/trick77/noergler/internal/diff"
	"github.com/trick77/noergler/internal/inference"
	"github.com/trick77/noergler/internal/queue"
	"github.com/trick77/noergler/internal/review"
	"github.com/trick77/noergler/internal/store"
	"github.com/trick77/ship/kit/logging"
)

// maxJudgeFiles is the most distinct files one judge call shows; the
// candidates in further files stay unjudged.
const maxJudgeFiles = 10

// judgeContext is how many lines a judge excerpt shows on each side of a
// candidate's span when the whole files do not fit.
const judgeContext = 150

// judgeCall is what crosses the judge call's stage: the prompt, the
// candidates, their rows and the shown lines' hashes. Never the files.
type judgeCall struct {
	// key is the queue key the staging job holds (ScanKey for the pick's
	// leftovers, RepoKey for a chunk's post): the call is staged under it,
	// so the job's handoff keeps that hold and the post releases it.
	key          store.PRKey
	team         string
	day          time.Time
	scan         store.Scan
	done         bool
	llm          LLM
	cands        []inference.ScanCandidate
	rowIDs       []int64 // by candidate ID-1, over every candidate of the chunk
	prompt       string
	promptTokens int
	idx          diff.AnchorIndex
	res          inference.SecurityJudgeResult
	// cont is what follows the judge, called or not; nil = the chunk's
	// nextStep.
	cont func(context.Context) step
}

// judgeNext continues the chain after the judge.
func (r *Runner) judgeNext(ctx context.Context, jc *judgeCall) step {
	if jc.cont != nil {
		return jc.cont(ctx)
	}
	return r.nextStep(ctx, jc.team, jc.day, jc.scan, jc.done)
}

// judgeLeftovers stages one judge call for what the team's scans of the
// last leftoverMaxAge days left unjudged (a failed judge call, shutdown
// between scan and judge, files beyond maxJudgeFiles): the oldest scan
// first, one scan (one commit) per call, so the rest drain over the
// following days. At most one call per team and day: a judge failing
// again does not loop, the rows wait for the next day's pick. The day is
// marked only once a call is staged: a store error or a scan whose files
// are gone burns nothing, the next scan is tried. Staged under the pick's
// own key, ScanKey. Its post queues the pick again, which then goes on.
// ok false: nothing staged, the pick goes on.
func (r *Runner) judgeLeftovers(ctx context.Context, sched queue.Scheduler, lt live, team string, day time.Time) (step, bool) {
	r.mu.Lock()
	tried := r.leftover[team].Equal(day)
	r.mu.Unlock()
	if tried {
		return stepEnd, false
	}

	tag := teamTag(team)
	sctx, cancel := context.WithTimeout(ctx, stageTimeout)
	defer cancel()
	cutoff := day.AddDate(0, 0, -leftoverMaxAge)
	ids, err := r.store.UnjudgedScansOf(sctx, team, cutoff)
	if err != nil {
		r.warn(ctx, tag+": read scans with unjudged findings failed, leftovers not judged", err)
		return stepEnd, false
	}
	for _, id := range ids {
		sc, ok, err := r.store.ScanByID(sctx, id)
		if err != nil {
			r.warn(ctx, fmt.Sprintf("%s: read scan %d failed, leftovers not judged", tag, id), err)
			return stepEnd, false
		}
		if !ok {
			continue
		}
		rows, err := r.store.UnjudgedScanFindings(sctx, id)
		if err != nil {
			r.warn(ctx, scanTag(sc)+": read unjudged findings failed, leftovers not judged", err)
			return stepEnd, false
		}
		jc := leftoverCall(sc, rows, cutoff)
		if len(jc.cands) == 0 {
			continue
		}
		jc.key, jc.team, jc.day, jc.llm = store.ScanKey(team), team, day, lt.llm
		jc.cont = func(ctx context.Context) step { return r.requeuePick(ctx, team, day) }
		r.log.InfoContext(ctx, fmt.Sprintf("%s: %d unjudged findings of scan %d, judged before the pick goes on",
			scanTag(sc), len(jc.cands), sc.ID))
		if !r.buildJudge(ctx, sctx, lt, jc) {
			continue
		}
		r.mu.Lock()
		r.leftover[team] = day
		r.mu.Unlock()
		r.stageJudge(ctx, sched, jc)
		return stepStaged, true
	}
	return stepEnd, false
}

// leftoverCall is a judge call for one scan's unjudged rows found on
// cutoff's date or later.
func leftoverCall(sc store.Scan, rows []store.ScanFinding, cutoff time.Time) *judgeCall {
	jc := &judgeCall{scan: sc}
	for _, f := range rows {
		if f.Day.Before(cutoff) {
			continue
		}
		jc.cands = append(jc.cands, inference.ScanCandidate{ID: len(jc.cands) + 1, Finding: inference.ScanFinding{
			File: f.File, Line: f.Line, EndLine: f.EndLine, Category: f.Category,
			Headline: f.Headline, Explanation: f.Explanation, Attack: f.Attack, Evidence: f.Evidence,
		}})
		jc.rowIDs = append(jc.rowIDs, f.ID)
	}
	return jc
}

// judgePaths is the distinct files of the candidates in candidate order,
// at most max; the candidates in those files, and how many are left out.
func judgePaths(cands []inference.ScanCandidate, max int) (paths []string, in []inference.ScanCandidate, left int) {
	for _, c := range cands {
		if !slices.Contains(paths, c.Finding.File) {
			if len(paths) == max {
				left++
				continue
			}
			paths = append(paths, c.Finding.File)
		}
		in = append(in, c)
	}
	return paths, in, left
}

// judgeWindows cuts content to the lines within n of each span [line,
// end_line] (an end before the line counts as the line, a span is capped
// at inference.ScanMaxSpan lines past it), windows that overlap or touch
// merged, in file order, with real line numbers via StartLine. A span past
// the file's end shows nothing.
func judgeWindows(path, content string, spans [][2]int, n int) []diff.WholeFile {
	if content == "" {
		return nil
	}
	lines := splitLines(content)
	type win struct{ a, b int }
	var ws []win
	for _, s := range spans {
		lo := max(s[0], 1)
		hi := min(max(s[1], lo), lo+inference.ScanMaxSpan)
		if lo > len(lines) {
			continue
		}
		ws = append(ws, win{max(lo-n, 1), min(hi+n, len(lines))})
	}
	slices.SortFunc(ws, func(x, y win) int { return x.a - y.a })
	var merged []win
	for _, w := range ws {
		if k := len(merged) - 1; k >= 0 && w.a <= merged[k].b+1 {
			merged[k].b = max(merged[k].b, w.b)
			continue
		}
		merged = append(merged, w)
	}
	out := make([]diff.WholeFile, 0, len(merged))
	for _, w := range merged {
		out = append(out, diff.WholeFile{Path: path, Content: strings.Join(lines[w.a-1:w.b], ""), StartLine: w.a})
	}
	return out
}

// startJudge stages a chunk's judge call (buildJudge, stageJudge) under
// jc.key, or goes on with the chain when there is nothing to stage. Not
// counted against MaxCallsPerDay: at most one per chunk on top, and one
// per team and day for leftovers. Once shutdown began it stages nothing:
// the candidates stay unjudged for a later pick.
func (r *Runner) startJudge(ctx, sctx context.Context, sched queue.Scheduler, lt live, jc judgeCall) step {
	st := &jc
	if r.stopping() {
		r.log.InfoContext(ctx, fmt.Sprintf("%s: shutdown began, %d candidates stay unjudged", scanTag(jc.scan), len(jc.cands)))
		return stepEnd
	}
	if !r.buildJudge(ctx, sctx, lt, st) {
		return r.judgeNext(ctx, st)
	}
	r.stageJudge(ctx, sched, st)
	return stepStaged
}

// buildJudge fetches the candidates' files again at the scan's commit (on
// the worker, inside postScan's or the pick's stage) and renders the judge
// prompt into jc; false when there is nothing to stage (shutdown began, no
// candidate's file readable, the prompt over the ceiling).
func (r *Runner) buildJudge(ctx, sctx context.Context, lt live, jc *judgeCall) bool {
	sc := jc.scan
	tag := scanTag(sc)
	if r.stopping() {
		r.log.InfoContext(ctx, fmt.Sprintf("%s: shutdown began, %d candidates stay unjudged", tag, len(jc.cands)))
		return false
	}
	paths, cands, left := judgePaths(jc.cands, maxJudgeFiles)
	if left > 0 {
		r.log.InfoContext(ctx, fmt.Sprintf("%s: %d candidates in files beyond the first %d stay unjudged", tag, left, maxJudgeFiles))
	}

	contents := map[string]string{}
	total := 0
	for _, p := range paths {
		c, err := lt.bb.FetchFileContent(sctx, sc.Project, sc.Repo, sc.CommitID, p)
		if err != nil {
			r.log.WarnContext(ctx, fmt.Sprintf("%s: judge fetch of %s failed, its candidates stay unjudged", tag, p), logging.Err(err))
			continue
		}
		contents[p] = c
		total += r.count(c)
	}
	cands = slices.DeleteFunc(cands, func(c inference.ScanCandidate) bool {
		_, ok := contents[c.Finding.File]
		return !ok
	})
	if len(cands) == 0 {
		return false
	}

	var files []diff.WholeFile
	whole := total <= r.budget(lt.llm)/2
	for _, p := range paths {
		c, ok := contents[p]
		if !ok {
			continue
		}
		if whole {
			files = append(files, diff.WholeFile{Path: p, Content: c, StartLine: 1})
			continue
		}
		var spans [][2]int
		for _, cand := range cands {
			if cand.Finding.File == p {
				spans = append(spans, [2]int{cand.Finding.Line, cand.Finding.EndLine})
			}
		}
		files = append(files, judgeWindows(p, c, spans, judgeContext)...)
	}

	prompt := inference.RenderSecurityJudgePrompt(r.judgeTpl, cands, files)
	promptTokens := r.count(prompt)
	if ceiling := lt.llm.FitCeiling(); promptTokens > ceiling {
		r.log.WarnContext(ctx, fmt.Sprintf("%s: judge prompt %d tokens over the ceiling %d, %d candidates stay unjudged",
			tag, promptTokens, ceiling, len(cands)))
		return false
	}
	jc.cands, jc.prompt, jc.promptTokens, jc.idx = cands, prompt, promptTokens, diff.IndexFiles(files)
	jc.llm = lt.llm
	mode := "whole files"
	if !whole {
		mode = "excerpts"
	}
	r.log.InfoContext(ctx, fmt.Sprintf("%s: judge call staged: %d candidates in %d files (%s), %d prompt tokens",
		tag, len(cands), len(contents), mode, promptTokens))
	return true
}

// stageJudge stages a built judge call under st.key, the key the staging
// job holds: its handoff keeps that hold until postJudge's job finishes.
// Another key would leave the held one held for good (the queue releases
// the key it ran the job under only on a handoff's post).
func (r *Runner) stageJudge(ctx context.Context, sched queue.Scheduler, st *judgeCall) {
	team := st.team
	sched.StageThen(ctx, st.key, team,
		func(ctx context.Context) {
			defer r.releaseOnPanic(team)
			st.res = st.llm.SecurityJudge(ctx, inference.SecurityJudgeRequest{Prompt: st.prompt, PromptTokens: st.promptTokens})
			st.prompt = ""
		},
		func(ctx context.Context, _ queue.Scheduler) bool {
			ctx = logging.With(ctx, "team", team)
			return r.hold(team, func() step { return r.postJudge(ctx, st) }) == stepStaged
		})
}

// postJudge records the judge call and stores each checked verdict; a
// failed call leaves every candidate unjudged.
func (r *Runner) postJudge(ctx context.Context, st *judgeCall) step {
	sctx, cancel := context.WithTimeout(ctx, stageTimeout)
	defer cancel()
	sc, res := st.scan, st.res
	tag := scanTag(sc)

	r.logCall(ctx, tag, store.ScanCallJudge, res.Outcome, res.Cost)
	if err := r.store.InsertScanCall(sctx, store.ScanCall{
		TeamSlug: st.team, Project: sc.Project, Repo: sc.Repo, ScanID: sc.ID, Day: st.day,
		Kind: store.ScanCallJudge, Outcome: res.Outcome.String(), Call: review.LLMCallOf(st.llm.Label(), res.Cost),
	}); err != nil {
		r.warn(ctx, tag+": record judge call failed", err)
		r.endIfDone(ctx, st.team, st.day, sc, st.done && st.cont == nil)
		return stepEnd
	}
	if res.Outcome != inference.OutcomeOK {
		r.log.WarnContext(ctx, fmt.Sprintf("%s: judge call %s, %d candidates stay unjudged", tag, res.Outcome, len(st.cands)),
			logging.Err(res.Err))
		return r.judgeNext(ctx, st)
	}

	asked := map[int]bool{}
	for _, c := range st.cands {
		asked[c.ID] = true
	}
	unknown := 0
	for _, v := range res.Verdicts {
		if !asked[v.ID] {
			unknown++
		}
	}
	if unknown > 0 {
		r.log.InfoContext(ctx, fmt.Sprintf("%s: %d verdicts for ids not asked about, ignored", tag, unknown))
	}

	for _, j := range inference.CheckVerdicts(st.cands, res.Verdicts, st.idx) {
		id := st.rowIDs[j.Candidate.ID-1]
		f := j.Candidate.Finding
		if !j.Judged {
			r.log.InfoContext(ctx, fmt.Sprintf("%s: finding #%d %s:%d %s: no usable verdict, stays unjudged",
				tag, id, f.File, f.Line, f.Category))
			continue
		}
		status := store.ScanFindingNotCritical
		switch j.Verdict {
		case inference.VerdictCritical:
			status = store.ScanFindingCritical
		case inference.VerdictDropped:
			status = store.ScanFindingJudgedDropped
		}
		if err := r.store.SetScanVerdict(sctx, id, status, j.Reason, j.Proof); err != nil {
			r.warn(ctx, fmt.Sprintf("%s: store verdict of finding #%d failed", tag, id), err)
			r.endIfDone(ctx, st.team, st.day, sc, st.done && st.cont == nil)
			return stepEnd
		}
		r.log.InfoContext(ctx, fmt.Sprintf("%s: finding #%d %s:%d %s: %s (%s)", tag, id, f.File, f.Line, f.Category, status, j.Reason))
	}
	return r.judgeNext(ctx, st)
}
