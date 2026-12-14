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
// end_line] (an end before the line counts as the line), windows that
// overlap or touch merged, in file order, with real line numbers via
// StartLine. A span past the file's end shows nothing.
func judgeWindows(path, content string, spans [][2]int, n int) []diff.WholeFile {
	if content == "" {
		return nil
	}
	lines := splitLines(content)
	type win struct{ a, b int }
	var ws []win
	for _, s := range spans {
		lo, hi := max(s[0], 1), max(s[1], s[0])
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

// startJudge fetches the candidates' files again at the scan's commit (on
// the worker, inside postScan's stage) and stages the judge call. Not
// counted against MaxCallsPerDay: at most one per chunk on top.
func (r *Runner) startJudge(ctx, sctx context.Context, sched queue.Scheduler, lt live, jc judgeCall) step {
	sc := jc.scan
	tag := scanTag(sc)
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
		return r.nextStep(ctx, jc.team, jc.day, sc, jc.done)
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
		return r.nextStep(ctx, jc.team, jc.day, sc, jc.done)
	}
	jc.cands, jc.prompt, jc.promptTokens, jc.idx = cands, prompt, promptTokens, diff.IndexFiles(files)
	jc.llm = lt.llm
	mode := "whole files"
	if !whole {
		mode = "excerpts"
	}
	r.log.InfoContext(ctx, fmt.Sprintf("%s: judge call staged: %d candidates in %d files (%s), %d prompt tokens",
		tag, len(cands), len(contents), mode, promptTokens))
	st := &jc
	team := jc.team
	sched.StageThen(ctx, store.RepoKey(sc.Project, sc.Repo), team,
		func(ctx context.Context) {
			defer r.releaseOnPanic(team)
			st.res = st.llm.SecurityJudge(ctx, inference.SecurityJudgeRequest{Prompt: st.prompt, PromptTokens: st.promptTokens})
			st.prompt = ""
		},
		func(ctx context.Context, sched queue.Scheduler) bool {
			ctx = logging.With(ctx, "team", team)
			return r.hold(team, func() step { return r.postJudge(ctx, st) }) == stepStaged
		})
	return stepStaged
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
		return stepEnd
	}
	if res.Outcome != inference.OutcomeOK {
		r.log.WarnContext(ctx, fmt.Sprintf("%s: judge call %s, %d candidates stay unjudged", tag, res.Outcome, len(st.cands)),
			logging.Err(res.Err))
		return r.nextStep(ctx, st.team, st.day, sc, st.done)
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
			return stepEnd
		}
		r.log.InfoContext(ctx, fmt.Sprintf("%s: finding #%d %s:%d %s: %s (%s)", tag, id, f.File, f.Line, f.Category, status, j.Reason))
	}
	return r.nextStep(ctx, st.team, st.day, sc, st.done)
}
