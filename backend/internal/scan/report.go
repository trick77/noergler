package scan

import (
	"context"
	"fmt"
	"net/http"
	"strconv"
	"strings"
	"time"

	"github.com/trick77/noergler/internal/bitbucket"
	"github.com/trick77/noergler/internal/inference"
	"github.com/trick77/noergler/internal/render"
	"github.com/trick77/noergler/internal/store"
	"github.com/trick77/noergler/internal/teams"
	"github.com/trick77/noergler/internal/webhook"
	"github.com/trick77/ship/kit/logging"
)

// BranchPrefix starts the name of every scan PR's branch; the report
// day's date completes it.
const BranchPrefix = webhook.ScanBranchPrefix

// DayReportFailed is the day outcome when a report step failed for another
// reason than permission; what is left is reported on the next pick.
const DayReportFailed = "report_failed"

const (
	// reportRepoTimeout bounds one repo's report: its Bitbucket calls and
	// store writes, every finding's comment included.
	reportRepoTimeout = 2 * time.Minute
	// markerPath is the file the scan PR's one commit writes: a PR needs a
	// change, and this one touches no code.
	markerPath = ".noergler/security-scan.md"
	// maxExcerptLines caps a comment's code excerpt.
	maxExcerptLines = 12
)

// reportPending posts what is reportable for the team (critical findings
// not yet in a scan PR) and returns a day outcome override: "" (nothing to
// report, or all reported), store.ScanDayReportNoPermission when the bot
// may not write (wins), DayReportFailed when anything else failed. Runs on
// the worker; ctx carries team= and no stage deadline, so each repo gets
// its own.
//
// Every write is preceded by a look at what is there (the scan PR row, the
// branch, its head, the PR), so a crash or a network error at any step
// resumes on the next call without repeating a done step.
func (r *Runner) reportPending(ctx context.Context, team string, day time.Time) string {
	t, ok := r.teams(team)
	if !ok || t == nil {
		return ""
	}
	bb := t.Bitbucket()
	if bb == nil {
		return ""
	}
	sctx, cancel := context.WithTimeout(ctx, stageTimeout)
	fs, err := r.store.ReportableScanFindings(sctx, team)
	cancel()
	if err != nil {
		r.warn(ctx, teamTag(team)+": read reportable findings failed", err)
		return DayReportFailed
	}
	noPerm, failed := false, false
	for _, g := range byRepo(fs) {
		tag := store.RepoKey(g[0].Project, g[0].Repo).Tag()
		rctx, cancel := context.WithTimeout(ctx, reportRepoTimeout)
		step, err := r.reportRepo(rctx, bb, team, day, g)
		gone := false
		if bitbucket.Status(err) == http.StatusNotFound {
			gone = r.dropIfGone(rctx, bb, tag, g[0].Project, g[0].Repo)
		}
		cancel()
		switch {
		case err == nil, gone:
		case noPermission(err):
			noPerm = true
			r.log.WarnContext(ctx, fmt.Sprintf("%s: no permission to %s, findings stay unreported until the next day", tag, step),
				logging.Err(err))
		default:
			failed = true
			r.warn(ctx, fmt.Sprintf("%s: report failed at %s, resumed on the next pick", tag, step), err)
		}
	}
	switch {
	case noPerm:
		return store.ScanDayReportNoPermission
	case failed:
		return DayReportFailed
	}
	return ""
}

// dropIfGone follows a report step's 404: when the repo itself answers
// 404 (deleted or moved, not merely a missing branch, PR or file), its
// findings are given up and its live scan PR row closed, so a gone repo
// does not fail every day's report forever. True when dropped.
func (r *Runner) dropIfGone(ctx context.Context, bb teams.ScanBitbucket, tag, project, repo string) bool {
	if _, err := bb.RepoInfo(ctx, project, repo); bitbucket.Status(err) != http.StatusNotFound {
		return false
	}
	n, err := r.store.DropScanReport(ctx, project, repo)
	if err != nil {
		r.warn(ctx, tag+": repository gone, drop its findings failed", err)
		return false
	}
	r.log.InfoContext(ctx, fmt.Sprintf("%s: repository gone, %d findings no longer reportable", tag, n))
	return true
}

func noPermission(err error) bool {
	s := bitbucket.Status(err)
	return s == http.StatusUnauthorized || s == http.StatusForbidden
}

// byRepo splits findings ordered by project, repo into one slice per repo.
func byRepo(fs []store.ScanFinding) [][]store.ScanFinding {
	var out [][]store.ScanFinding
	for i, f := range fs {
		if i == 0 || f.Project != fs[i-1].Project || f.Repo != fs[i-1].Repo {
			out = append(out, nil)
		}
		out[len(out)-1] = append(out[len(out)-1], f)
	}
	return out
}

// byFingerprint groups one repo's findings by fingerprint, in order of
// first appearance: one group is one finding, posted once. A row with no
// fingerprint stands alone.
func byFingerprint(fs []store.ScanFinding) [][]store.ScanFinding {
	idx := map[string]int{}
	var out [][]store.ScanFinding
	for _, f := range fs {
		key := f.Fingerprint
		if key == "" {
			key = "#" + strconv.FormatInt(f.ID, 10)
		}
		i, ok := idx[key]
		if !ok {
			i = len(out)
			idx[key] = i
			out = append(out, nil)
		}
		out[i] = append(out[i], f)
	}
	return out
}

// reportRepo reports one repo's findings (ordered by id) in its scan PR,
// reused or opened. On failure it names the step.
func (r *Runner) reportRepo(ctx context.Context, bb teams.ScanBitbucket, team string, day time.Time, fs []store.ScanFinding) (string, error) {
	project, repo := fs[0].Project, fs[0].Repo
	tag := store.RepoKey(project, repo).Tag()
	scans := map[int64]store.Scan{}
	scanOf := func(id int64) (store.Scan, error) {
		if sc, ok := scans[id]; ok {
			return sc, nil
		}
		sc, ok, err := r.store.ScanByID(ctx, id)
		if err != nil {
			return store.Scan{}, err
		}
		if !ok {
			return store.Scan{}, fmt.Errorf("scan %d not found", id)
		}
		scans[id] = sc
		return sc, nil
	}
	// The newest finding's scan: the commit a new PR's branch starts at
	// and the default branch it targets.
	base, err := scanOf(fs[len(fs)-1].ScanID)
	if err != nil {
		return "read scan", err
	}

	row, ok, err := r.store.OpenScanPR(ctx, project, repo)
	if err != nil {
		return "read scan PR", err
	}
	prID := 0
	if ok && row.State == store.ScanPROpen && row.PRID != nil {
		closeAs := ""
		state, err := bb.PRState(ctx, project, repo, *row.PRID)
		switch {
		case bitbucket.Status(err) == http.StatusNotFound:
			closeAs = store.ScanPRDeleted
		case err != nil:
			return "read PR state", err
		case state == "OPEN":
			prID = *row.PRID
			r.log.InfoContext(ctx, fmt.Sprintf("%s: PR reused: #%d", tag, prID))
		case state == "DECLINED":
			closeAs = store.ScanPRDeclined
		case state == "MERGED":
			closeAs = store.ScanPRMerged
		default:
			return "read PR state", fmt.Errorf("PR #%d in unknown state %q", *row.PRID, state)
		}
		if closeAs != "" {
			if _, _, err := r.store.CloseScanPR(ctx, project, repo, *row.PRID, closeAs); err != nil {
				return "close scan PR", err
			}
			r.log.InfoContext(ctx, fmt.Sprintf("%s: scan PR #%d %s, a new one is opened", tag, *row.PRID, closeAs))
			if closeAs != store.ScanPRDeleted {
				// Best effort: a branch left behind costs nothing but
				// clutter, and a merged PR may have taken it already.
				if err := bb.DeleteBranch(ctx, project, repo, row.Branch); err != nil {
					r.log.InfoContext(ctx, tag+": delete scan branch "+row.Branch+" failed, left as is", logging.Err(err))
				}
			}
			ok = false
		}
	}
	if !ok {
		row = store.ScanPR{
			TeamSlug: team, Project: project, Repo: repo,
			Branch: BranchPrefix + day.Format("2006-01-02"), CommitID: base.CommitID, State: store.ScanPROpening,
		}
		// The row comes before the first Bitbucket write: a crash after
		// it resumes on this branch and commit.
		id, err := r.store.InsertScanPR(ctx, row)
		if err != nil {
			return "record scan PR", err
		}
		row.ID = id
	}
	if prID == 0 {
		var step string
		prID, step, err = r.openPR(ctx, bb, tag, row, base.Branch, day, base.CommitID)
		if err != nil {
			return step, err
		}
	}
	return r.postFindings(ctx, bb, tag, row.ID, prID, fs, scanOf)
}

// openPR brings the scan PR row (opening, or open with no PR id) to an
// open PR: branch, marker commit, PR, each only when it is not there yet.
// An opening row whose branch Bitbucket never got (nothing written yet) is
// moved to today's branch and the newest finding's commit first, so a row
// that failed on an earlier day does not open that day's branch at that
// day's commit.
func (r *Runner) openPR(ctx context.Context, bb teams.ScanBitbucket, tag string, row store.ScanPR, target string, day time.Time,
	commit string) (int, string, error) {
	project, repo := row.Project, row.Repo
	date := day.Format("2006-01-02")
	head, found, err := bb.BranchHead(ctx, project, repo, row.Branch)
	if err != nil {
		return 0, "read branch", err
	}
	if branch := BranchPrefix + date; !found && row.State == store.ScanPROpening && (row.Branch != branch || row.CommitID != commit) {
		if err := r.store.RefreshScanPR(ctx, row.ID, branch, commit); err != nil {
			return 0, "record scan PR", err
		}
		r.log.InfoContext(ctx, fmt.Sprintf("%s: scan PR row moved from branch %s to %s @ %s", tag, row.Branch, branch, commit))
		row.Branch, row.CommitID = branch, commit
		head, found, err = bb.BranchHead(ctx, project, repo, row.Branch)
		if err != nil {
			return 0, "read branch", err
		}
	}
	if !found {
		if err := bb.CreateBranch(ctx, project, repo, row.Branch, row.CommitID); err != nil {
			return 0, "create branch", err
		}
		head = row.CommitID
	}
	// A head past the scanned commit is the marker commit, already made.
	if head == row.CommitID {
		source := row.CommitID
		_, err := bb.FetchFileContent(ctx, project, repo, row.CommitID, markerPath)
		switch {
		case bitbucket.Status(err) == http.StatusNotFound:
			source = "" // a new file
		case err != nil:
			return 0, "read marker", err
		}
		if _, err := bb.EditFile(ctx, project, repo, row.Branch, markerPath, source,
			"chore: security scan marker "+date, []byte(markerContent(date, row.CommitID))); err != nil {
			return 0, "commit marker", err
		}
	}

	prID, state, found, err := bb.PRByBranch(ctx, project, repo, row.Branch)
	if err != nil {
		return 0, "find PR", err
	}
	if found && state == "OPEN" {
		r.log.InfoContext(ctx, fmt.Sprintf("%s: PR reused: #%d", tag, prID))
	} else {
		info, err := bb.RepoInfo(ctx, project, repo)
		if err != nil {
			return 0, "read repo", err
		}
		reviewers, err := bb.DefaultReviewers(ctx, project, repo, info.ID, row.Branch, target)
		if noPermission(err) {
			return 0, "read default reviewers", err
		}
		if err != nil {
			r.log.WarnContext(ctx, tag+": default reviewers unreadable, PR opened without reviewers", logging.Err(err))
			reviewers = nil
		}
		bot := bb.BotUsername()
		var keep []string
		for _, u := range reviewers {
			if !strings.EqualFold(u, bot) {
				keep = append(keep, u)
			}
		}
		pr := bitbucket.NewPR{
			Title:       "Security scan findings " + date,
			Description: prDescription,
			FromBranch:  row.Branch, ToBranch: target, Reviewers: keep,
		}
		prID, err = bb.CreatePR(ctx, project, repo, pr)
		if s := bitbucket.Status(err); s >= 400 && s < 500 && !noPermission(err) && len(pr.Reviewers) > 0 {
			// A reviewer Bitbucket refuses (no access, deleted) fails the
			// whole create: once more without any.
			r.log.WarnContext(ctx, fmt.Sprintf("%s: PR refused with %d reviewers (HTTP %d), opened without: it may reach nobody",
				tag, len(pr.Reviewers), s), logging.Err(err))
			pr.Reviewers = nil
			prID, err = bb.CreatePR(ctx, project, repo, pr)
		}
		if err != nil {
			return 0, "create PR", err
		}
		r.log.InfoContext(ctx, fmt.Sprintf("%s: PR created: #%d, %d reviewers", tag, prID, len(pr.Reviewers)))
	}
	if err := r.store.SetScanPROpen(ctx, row.ID, prID); err != nil {
		return 0, "record scan PR", err
	}
	return prID, "", nil
}

// postFindings posts one general comment per finding and stamps its rows
// right after.
func (r *Runner) postFindings(ctx context.Context, bb teams.ScanBitbucket, tag string, rowID int64, prID int,
	fs []store.ScanFinding, scanOf func(int64) (store.Scan, error)) (string, error) {
	files := map[[2]string]*string{} // commit, path -> content; nil = unreadable
	for _, g := range byFingerprint(fs) {
		f := g[len(g)-1] // the newest row's text
		for _, x := range g {
			f.HasSecret = f.HasSecret || x.HasSecret
		}
		sc, err := scanOf(f.ScanID)
		if err != nil {
			return "read scan", err
		}
		link := bb.BrowseURL(f.Project, f.Repo, f.File, sc.CommitID, f.Line)
		excerpt := ""
		if !f.HasSecret {
			k := [2]string{sc.CommitID, f.File}
			c, seen := files[k]
			if !seen {
				if body, err := bb.FetchFileContent(ctx, f.Project, f.Repo, sc.CommitID, f.File); err == nil {
					c = &body
				} else {
					r.log.InfoContext(ctx, fmt.Sprintf("%s: finding %d: file unreadable, comment without excerpt", tag, f.ID), logging.Err(err))
				}
				files[k] = c
			}
			if c != nil {
				excerpt = excerptOf(*c, f.Line, f.EndLine)
			}
			// The span may hold a secret the evidence does not quote.
			if excerpt != "" && inference.AnySecret(strings.Split(excerpt, "\n")...) {
				r.log.InfoContext(ctx, fmt.Sprintf("%s: finding %d: excerpt may carry a secret, comment without excerpt", tag, f.ID))
				excerpt = ""
			}
		}
		commentID, _, err := bb.PostPRComment(ctx, f.Project, f.Repo, prID, renderFinding(f, link, excerpt))
		if err != nil {
			return "post comment", err
		}
		// Stamped right after the post: a crash in between posts exactly
		// this one comment again on the next call. Accepted; a look-up of
		// the PR's comments before every post would cost a call per
		// finding for a window of a few milliseconds.
		for _, x := range g {
			if err := r.store.MarkScanFindingReported(ctx, x.ID, rowID, commentID); err != nil {
				return "stamp finding", err
			}
			r.log.InfoContext(ctx, fmt.Sprintf("%s: finding reported: %d in comment %d", tag, x.ID, commentID))
		}
	}
	return "", nil
}

// prDescription is the scan PR's fixed description.
const prDescription = "noergler's daily security scan found critical issues in this repository. " +
	"Each finding is a comment on this pull request.\n\n" +
	"This pull request changes no code: it only carries the findings. " +
	"Decline it once they are handled; do not merge it."

// markerContent is the marker file: fixed text, no finding details.
func markerContent(date, commit string) string {
	return "# noergler security scan\n\n" +
		"Scan date: " + date + "\n\n" +
		"Scanned commit: " + commit + "\n\n" +
		"This pull request only carries the findings of noergler's security scan as comments. " +
		"Decline it once they are handled; do not merge it.\n"
}

// excerptOf is lines line..end of content (end < line: line alone),
// capped at maxExcerptLines and at the file's end; "" when line is not in
// the file.
func excerptOf(content string, line, end int) string {
	ls := strings.Split(strings.TrimSuffix(content, "\n"), "\n")
	if line < 1 || line > len(ls) {
		return ""
	}
	end = max(end, line)
	end = min(end, line+maxExcerptLines-1, len(ls))
	out := ls[line-1 : end]
	for i, l := range out {
		out[i] = strings.TrimSuffix(l, "\r")
	}
	return strings.Join(out, "\n")
}

// renderFinding is one finding's PR comment. The excerpt is left out when
// the finding carries a secret: PR comments are mailed out. Prose goes
// through render like a review comment; the excerpt is code and stays as
// it is, in a fence longer than any backtick run in it.
func renderFinding(f store.ScanFinding, link, excerpt string) string {
	var b strings.Builder
	b.WriteString("**" + strings.Join(strings.Fields(render.NoEmDash(f.Headline)), " ") + "**\n\n")
	b.WriteString("Category: " + codeSpan(f.Category) + "\n\n")
	b.WriteString(render.NoEmDash(render.WrapProse(strings.TrimSpace(f.Explanation))) + "\n\n")
	b.WriteString(render.NoEmDash(render.WrapProse("Attack: "+strings.TrimSpace(f.Attack))) + "\n\n")
	lines := "line " + strconv.Itoa(f.Line)
	if f.EndLine > f.Line {
		lines = fmt.Sprintf("lines %d-%d", f.Line, f.EndLine)
	}
	b.WriteString(codeSpan(f.File) + ", " + lines + ": " + link + "\n")
	if excerpt != "" && !f.HasSecret {
		fence := strings.Repeat("`", max(3, longestRun(excerpt, '`')+1))
		b.WriteString("\n" + fence + "\n" + excerpt + "\n" + fence + "\n")
	}
	return b.String()
}

// codeSpan is s as inline code, delimited by a backtick run longer than
// any in s.
func codeSpan(s string) string {
	ticks := strings.Repeat("`", longestRun(s, '`')+1)
	if strings.HasPrefix(s, "`") || strings.HasSuffix(s, "`") {
		s = " " + s + " "
	}
	return ticks + s + ticks
}

// longestRun is the longest run of c in s.
func longestRun(s string, c byte) int {
	best, n := 0, 0
	for i := 0; i < len(s); i++ {
		if s[i] == c {
			n++
			best = max(best, n)
		} else {
			n = 0
		}
	}
	return best
}
