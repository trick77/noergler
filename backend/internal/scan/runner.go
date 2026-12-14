package scan

import (
	"context"
	"errors"
	"fmt"
	"log/slog"
	"net/http"
	"slices"
	"strings"
	"sync"
	"time"

	"github.com/trick77/noergler/internal/bitbucket"
	"github.com/trick77/noergler/internal/config"
	"github.com/trick77/noergler/internal/diff"
	"github.com/trick77/noergler/internal/inference"
	"github.com/trick77/noergler/internal/prompts"
	"github.com/trick77/noergler/internal/queue"
	"github.com/trick77/noergler/internal/review"
	"github.com/trick77/noergler/internal/store"
	"github.com/trick77/noergler/internal/teams"
	"github.com/trick77/ship/kit/logging"
)

// stageTimeout bounds each worker stage of the scan (pick, prepare, the
// posts), like a merge conflict's: every team's reviews wait behind it.
// prepare has three in a row: the listing (RepoInfo, ListFiles), the
// reads, the rest.
const stageTimeout = 60 * time.Second

// maxChunkFiles is the most files one chunk reads (Build's maxFiles).
const maxChunkFiles = 150

// Day outcomes the runner writes (security_scan_days.outcome).
const (
	DayCompleted   = "completed"
	DayBudgetSpent = "budget_spent"
	DayScanFailed  = "scan_failed"
	DayNoRepo      = "no_repo"
)

// Why a running scan was abandoned (security_scans.end_reason).
const (
	EndRepoGone   = "repo_gone"
	EndArchived   = "archived"
	EndNotClaimed = "not_claimed"
	EndCommitGone = "commit_gone"
	// EndNoAccess: the bot may not read the repo (401/403).
	EndNoAccess = "no_access"
	// EndReadFailed: reading the repo failed maxFailedAttempts times in a
	// row.
	EndReadFailed = "read_failed"
)

// SkipScanFailed is the skip reason of a chunk's files whose scan call
// failed maxFailedAttempts times in a row: the chunk is passed.
const SkipScanFailed = "scan_failed"

// maxFailedAttempts is how many failures in a row at one cursor (a repo
// read, or the scan call) a scan takes: each ends the day, the last gives
// the repo up (read) or passes the chunk (scan call), so one bad repo or
// chunk never holds the team's scan for good.
const maxFailedAttempts = 3

// leftoverMaxAge is how old an unjudged finding may be for the pick's
// leftover judge call: an older one is judged against a commit long
// replaced, maybe gone.
const leftoverMaxAge = 7

// scanSlack is the tokens the scan budget keeps free beside the template's
// count: the repo line that replaces its placeholder, and the tokenizer
// merging across the counted pieces. The ceiling check before the call is
// the last guard.
const scanSlack = 256

// Store is the part of the store the runner uses.
type Store interface {
	ClaimScanDay(ctx context.Context, team string, day time.Time) (bool, error)
	GetScanDay(ctx context.Context, team string, day time.Time) (store.ScanDay, bool, error)
	TakeScanCall(ctx context.Context, team string, day time.Time, max int) (bool, error)
	SetScanDayScan(ctx context.Context, team string, day time.Time, scanID int64) error
	FinishScanDay(ctx context.Context, team string, day time.Time, outcome string) error
	StartScan(ctx context.Context, sc store.Scan) (int64, error)
	RunningScan(ctx context.Context, team string) (store.Scan, bool, error)
	AdvanceScan(ctx context.Context, id int64, nextPath string, nextLine, scannedDelta, skippedDelta int) error
	CompleteScan(ctx context.Context, id int64, scannedDelta, skippedDelta int) error
	FailScan(ctx context.Context, id int64) (int, error)
	EndScan(ctx context.Context, id int64, status, endReason string) error
	UnjudgedScansOf(ctx context.Context, team string, since time.Time) ([]int64, error)
	UnjudgedScanFindings(ctx context.Context, scanID int64) ([]store.ScanFinding, error)
	LastScanByRepo(ctx context.Context, team string) (map[store.PRKey]time.Time, error)
	InsertScanCall(ctx context.Context, c store.ScanCall) error
	InsertScanFindings(ctx context.Context, fs []store.ScanFinding) ([]int64, error)
	ScanVerdicts(ctx context.Context, project, repo string, fingerprints []string) (map[string]store.ScanFinding, error)
	SetScanVerdict(ctx context.Context, id int64, status, judgeReason string, proof []string) error

	// The report (report.go).
	ScanByID(ctx context.Context, id int64) (store.Scan, bool, error)
	ReportableScanFindings(ctx context.Context, team string) ([]store.ScanFinding, error)
	MarkScanFindingReported(ctx context.Context, id, scanPRID int64, commentID int) error
	OpenScanPR(ctx context.Context, project, repo string) (store.ScanPR, bool, error)
	InsertScanPR(ctx context.Context, p store.ScanPR) (int64, error)
	RefreshScanPR(ctx context.Context, id int64, branch, commit string) error
	SetScanPROpen(ctx context.Context, id int64, prID int) error
	CloseScanPR(ctx context.Context, project, repo string, prID int, state string) (store.ScanPR, bool, error)
	DropScanReport(ctx context.Context, project, repo string) (int64, error)
}

// LLM is the team's gateway client as the scan uses it.
type LLM interface {
	Ready() bool
	FitCeiling() int
	Label() string
	SecurityScan(context.Context, inference.SecurityScanRequest) inference.SecurityScanResult
	SecurityJudge(context.Context, inference.SecurityJudgeRequest) inference.SecurityJudgeResult
}

// Submitter queues a job on the single worker.
type Submitter interface {
	SubmitJob(key store.PRKey, team, name string, fn queue.JobFunc) string
}

// Team is one team as the scan sees it, re-read at every stage (a settings
// PUT or a credentials push lands on the next stage). Bitbucket is nil
// before the team's accounts started; LLM must be a nil interface, never a
// nil pointer in one, when the team has no client.
type Team interface {
	Config() *config.Team
	Bitbucket() teams.ScanBitbucket
	LLM() LLM
	// BitbucketBlocked: the team's own account cannot be worked with. It
	// may recheck a rejected token against Bitbucket: asked on the worker
	// only.
	BitbucketBlocked(ctx context.Context) bool
}

// Options wire a Runner.
type Options struct {
	Store Store
	Queue Submitter
	// Teams looks a team up; false: unknown or disabled.
	Teams  func(slug string) (Team, bool)
	Count  func(string) int
	Config config.SecurityScan
	Log    *slog.Logger
	// ScanTemplate and JudgeTemplate: "" = the compiled-in prompts.
	ScanTemplate, JudgeTemplate string
	// Stopping is true once shutdown began: no further job is submitted.
	// nil = never.
	Stopping func() bool
}

// Runner is the worker-job chain of the daily security scan: for one team
// and scan day it picks or continues a repo and scans it chunk by chunk,
// every Bitbucket call on the worker and only the scan and judge calls on
// the pool. Each chunk's next job is queued at the back, so webhook
// reviews run in between.
//
// One chain per team in this process: Pick refuses while one runs. A
// restart starts with none, and Pick resumes the running scan. The
// scheduler keeps it to one chain process-wide through PickJob and Busy.
type Runner struct {
	store         Store
	queue         Submitter
	teams         func(string) (Team, bool)
	count         func(string) int
	cfg           config.SecurityScan
	log           *slog.Logger
	scanTpl       string
	judgeTpl      string
	scanTplTokens int
	stopping      func() bool

	mu     sync.Mutex
	active map[string]bool
	// leftover is the day each team's pick last staged a leftover judge
	// call: once per team and day, so a judge failing again never loops.
	leftover map[string]time.Time
	// noPerm is the day each team's pick found the report still without
	// permission: that day ends report_no_permission unless its own
	// closing report goes through.
	noPerm map[string]time.Time
	// slot is the process-wide scan slot a queued pick holds until it has
	// run; nil = free. slots numbers them.
	slot  *pickSlot
	slots uint64
}

// pickSlot is one queued pick's hold on the process-wide scan slot.
type pickSlot struct {
	token uint64
	day   time.Time
}

// New builds a Runner.
func New(o Options) *Runner {
	r := &Runner{
		store: o.Store, queue: o.Queue, teams: o.Teams, count: o.Count, cfg: o.Config, log: o.Log,
		scanTpl: o.ScanTemplate, judgeTpl: o.JudgeTemplate, stopping: o.Stopping,
		active: map[string]bool{}, leftover: map[string]time.Time{}, noPerm: map[string]time.Time{},
	}
	if r.scanTpl == "" {
		r.scanTpl = prompts.SecurityScan
	}
	if r.judgeTpl == "" {
		r.judgeTpl = prompts.SecurityJudge
	}
	if r.stopping == nil {
		r.stopping = func() bool { return false }
	}
	r.scanTplTokens = r.count(r.scanTpl)
	return r
}

// step is how a stage of the chain ended.
type step int

const (
	// stepEnd: the chain ends here (for now; a later Pick resumes).
	stepEnd step = iota
	// stepQueued: the next job is queued.
	stepQueued
	// stepStaged: a gateway call is staged; its post continues the chain.
	stepStaged
)

// claim marks the team's chain running; false when one already is.
func (r *Runner) claim(team string) bool {
	r.mu.Lock()
	defer r.mu.Unlock()
	if r.active[team] {
		return false
	}
	r.active[team] = true
	return true
}

func (r *Runner) release(team string) {
	r.mu.Lock()
	defer r.mu.Unlock()
	delete(r.active, team)
}

// Busy reports whether a scan chain runs (any team) or a pick for day is
// queued and has not run yet: the scheduler then queues nothing. A pick
// queued for another day counts as lost (its job never ran) and does not
// keep the slot, so a dropped job cannot block scans past its day.
func (r *Runner) Busy(day time.Time) bool {
	r.mu.Lock()
	defer r.mu.Unlock()
	return r.busyLocked(day)
}

func (r *Runner) busyLocked(day time.Time) bool {
	return len(r.active) > 0 || (r.slot != nil && r.slot.day.Equal(day))
}

// PickJob takes the process-wide scan slot for team's pick of day and
// returns the job to queue under store.ScanKey(team); false when Busy. The
// job gives the slot back when it returns or panics, by which time Pick
// holds the team's chain if it continues.
func (r *Runner) PickJob(team string, day time.Time) (queue.JobFunc, bool) {
	r.mu.Lock()
	if r.busyLocked(day) {
		r.mu.Unlock()
		return nil, false
	}
	r.slots++
	token := r.slots
	r.slot = &pickSlot{token: token, day: day}
	r.mu.Unlock()
	return func(ctx context.Context, sched queue.Scheduler) bool {
		defer r.freeSlot(token)
		return r.Pick(ctx, sched, team, day)
	}, true
}

// freeSlot gives the slot back unless a later pick took it over.
func (r *Runner) freeSlot(token uint64) {
	r.mu.Lock()
	defer r.mu.Unlock()
	if r.slot != nil && r.slot.token == token {
		r.slot = nil
	}
}

// hold runs one stage of the team's chain and releases the chain unless
// the stage queued or staged its successor. A panic releases it too, and
// goes on to the queue's recover.
func (r *Runner) hold(team string, fn func() step) (s step) {
	s = stepEnd
	defer func() {
		if s == stepEnd {
			r.release(team)
		}
	}()
	s = fn()
	return s
}

// live is a team's usable state at one stage.
type live struct {
	team Team
	cfg  *config.Team
	bb   teams.ScanBitbucket
	llm  LLM
}

// liveTeam re-reads the team; why is "" when the scan may run.
func (r *Runner) liveTeam(team string) (live, string) {
	t, ok := r.teams(team)
	if !ok || t == nil {
		return live{}, "team unknown or disabled"
	}
	cfg := t.Config()
	if cfg == nil || !cfg.Review.SecurityScan {
		return live{}, "security scan switched off"
	}
	bb := t.Bitbucket()
	if bb == nil {
		return live{}, "no Bitbucket account yet"
	}
	llm := t.LLM()
	if llm == nil || !llm.Ready() {
		return live{}, "model not ready"
	}
	return live{team: t, cfg: cfg, bb: bb, llm: llm}, ""
}

// budget is the files' budget of one chunk, counted as rendered (heading
// and line-number gutter included, RenderedCost): ChunkTokens, capped at
// what the model takes beside the template and scanSlack.
func (r *Runner) budget(llm LLM) int {
	b := llm.FitCeiling() - r.scanTplTokens - scanSlack
	if r.cfg.ChunkTokens > 0 && r.cfg.ChunkTokens < b {
		b = r.cfg.ChunkTokens
	}
	return b
}

func scanTag(sc store.Scan) string { return store.RepoKey(sc.Project, sc.Repo).Tag() }

func teamTag(team string) string { return store.ScanKey(team).Tag() }

func (r *Runner) warn(ctx context.Context, msg string, err error) {
	r.log.WarnContext(ctx, msg, logging.Err(err))
}

// Pick is the per-team job the scheduler queues under store.ScanKey(team):
// it claims or resumes the day, judges what earlier scans left unjudged
// (a staged call), and queues the first chunk job under
// store.RepoKey(project, repo). Returns JobFunc's handedOff: true when the
// leftover judge call is staged.
func (r *Runner) Pick(ctx context.Context, sched queue.Scheduler, team string, day time.Time) bool {
	ctx = logging.With(ctx, "team", team)
	if !r.claim(team) {
		r.log.InfoContext(ctx, teamTag(team)+": scan chain already running, pick skipped")
		return false
	}
	return r.hold(team, func() step { return r.pick(ctx, sched, team, day) }) == stepStaged
}

// pickJob is Pick queued from inside the chain (a repo abandoned, the
// next one the same day, the leftover judge done): the chain's claim is
// already held.
func (r *Runner) pickJob(team string, day time.Time) queue.JobFunc {
	return func(ctx context.Context, sched queue.Scheduler) bool {
		ctx = logging.With(ctx, "team", team)
		return r.hold(team, func() step { return r.pick(ctx, sched, team, day) }) == stepStaged
	}
}

func (r *Runner) pick(ctx context.Context, sched queue.Scheduler, team string, day time.Time) step {
	tag := teamTag(team)
	lt, why := r.liveTeam(team)
	if why != "" {
		r.log.InfoContext(ctx, tag+": "+why+", no scan")
		return stepEnd
	}
	// Here on the worker, not in the scheduler: the check may ask
	// Bitbucket. The day stays unclaimed, a later tick tries again.
	if lt.team.BitbucketBlocked(ctx) {
		r.log.InfoContext(ctx, tag+": own Bitbucket account blocked, day not claimed, no scan")
		return stepEnd
	}

	cctx, cancel := context.WithTimeout(ctx, stageTimeout)
	claimed, err := r.store.ClaimScanDay(cctx, team, day)
	if err == nil && !claimed {
		var d store.ScanDay
		var ok bool
		d, ok, err = r.store.GetScanDay(cctx, team, day)
		if err == nil && ok && d.FinishedAt != nil {
			cancel()
			r.log.InfoContext(ctx, tag+": scan day already finished")
			return stepEnd
		}
	}
	cancel()
	if err != nil {
		r.warn(ctx, tag+": claim scan day failed", err)
		return stepEnd
	}

	// What an earlier day left unreported (no permission, a failure) goes
	// out before anything is scanned, with no model call. Still no
	// permission: the scan goes on, and the day ends report_no_permission
	// unless its closing report goes through (finishDay), so the dashboard
	// keeps showing it.
	if r.reportPending(ctx, team, day) == store.ScanDayReportNoPermission {
		r.mu.Lock()
		r.noPerm[team] = day
		r.mu.Unlock()
	}

	if s, ok := r.judgeLeftovers(ctx, sched, lt, team, day); ok {
		return s
	}

	sctx, cancel := context.WithTimeout(ctx, stageTimeout)
	defer cancel()

	// The day's scan completed (the chain stopped between that and the
	// day's end: shutdown before the judge, a store error): the day ends
	// here, no second repo starts.
	if d, ok, err := r.store.GetScanDay(sctx, team, day); err != nil {
		r.warn(ctx, tag+": read scan day failed", err)
		return stepEnd
	} else if ok && d.ScanID != nil {
		sc, found, err := r.store.ScanByID(sctx, *d.ScanID)
		if err != nil {
			r.warn(ctx, tag+": read the day's scan failed", err)
			return stepEnd
		}
		if found && sc.Status == store.ScanCompleted {
			r.finishDay(ctx, team, day, &sc, DayCompleted)
			return stepEnd
		}
	}

	sc, ok, err := r.store.RunningScan(sctx, team)
	if err != nil {
		r.warn(ctx, tag+": read running scan failed", err)
		return stepEnd
	}
	if ok {
		if err := r.store.SetScanDayScan(sctx, team, day, sc.ID); err != nil {
			r.warn(ctx, scanTag(sc)+": record the day's scan failed", err)
			return stepEnd
		}
		r.log.InfoContext(ctx, fmt.Sprintf("%s: resuming scan at %s:%d (%d/%d files)",
			scanTag(sc), cursorPath(sc.NextPath), sc.NextLine, sc.FilesScanned, sc.FilesTotal))
		return r.submitChunk(ctx, team, day, sc)
	}

	repos, gone, err := Inventory(sctx, lt.bb, lt.cfg)
	if err != nil {
		r.warn(ctx, tag+": inventory failed", err)
		return stepEnd
	}
	for _, g := range gone {
		r.log.InfoContext(ctx, fmt.Sprintf("%s: claim %s not found or not readable in Bitbucket, not scanned", tag, g))
	}
	last, err := r.store.LastScanByRepo(sctx, team)
	if err != nil {
		r.warn(ctx, tag+": read last scans failed", err)
		return stepEnd
	}
	skip := map[store.PRKey]bool{}
	// transient counts repos passed over for this pick only: a read that
	// timed out or answered 5xx. Nothing is stored for them; when they are
	// all that is left, the day ends scan_failed, so the tick does not try
	// the same broken repo all day.
	transient := 0
	for {
		repo, ok := Next(repos, last, skip)
		if ok && sctx.Err() != nil {
			// The pick's deadline ran out: every further read would fail
			// the same way.
			ok = false
			transient++
		}
		if !ok {
			if ctx.Err() != nil || r.stopping() {
				r.log.InfoContext(ctx, tag+": pick cut short by shutdown, no scan started")
				return stepEnd
			}
			if transient > 0 {
				r.log.WarnContext(ctx, fmt.Sprintf("%s: no repo started, %d failed to read (%d in inventory, %d unusable)",
					tag, transient, len(repos), len(skip)-transient))
				r.finishDay(ctx, team, day, nil, DayScanFailed)
				return stepEnd
			}
			r.log.InfoContext(ctx, fmt.Sprintf("%s: no repo to scan (%d in inventory, %d unusable)", tag, len(repos), len(skip)))
			r.finishDay(ctx, team, day, nil, DayNoRepo)
			return stepEnd
		}
		key := store.RepoKey(repo.Project, repo.Slug)
		rtag := key.Tag()
		unusable := func(what string, err error) {
			skip[key] = true
			r.log.InfoContext(ctx, rtag+": "+what+", repo skipped today", logging.Err(err))
		}
		failed := func(what string, err error) {
			skip[key] = true
			transient++
			r.warn(ctx, rtag+": "+what+" failed, repo passed over in this pick", err)
		}

		ref, err := lt.bb.DefaultBranch(sctx, repo.Project, repo.Slug)
		if noPermission(err) {
			unusable("no read access", err)
			continue
		}
		if bitbucket.Status(err) == http.StatusNotFound {
			unusable("no default branch", err)
			continue
		}
		if err != nil {
			failed("read default branch", err)
			continue
		}
		branch := strings.TrimPrefix(ref, "refs/heads/")
		if branch == "" {
			unusable("no default branch", nil)
			continue
		}
		commit, found, err := lt.bb.BranchHead(sctx, repo.Project, repo.Slug, branch)
		if noPermission(err) {
			unusable("no read access", err)
			continue
		}
		if bitbucket.Status(err) == http.StatusNotFound || (err == nil && (!found || commit == "")) {
			unusable("default branch "+branch+" not found", err)
			continue
		}
		if err != nil {
			failed("read branch head", err)
			continue
		}
		files, err := lt.bb.ListFiles(sctx, repo.Project, repo.Slug, commit)
		if noPermission(err) {
			unusable("no read access", err)
			continue
		}
		if bitbucket.Status(err) == http.StatusNotFound {
			unusable("file list not found", err)
			continue
		}
		if err != nil {
			failed("list files", err)
			continue
		}
		sc := store.Scan{
			TeamSlug: team, Project: repo.Project, Repo: repo.Slug, Branch: branch, CommitID: commit,
			Status: store.ScanRunning, NextLine: 1, FilesTotal: len(Paths(files)),
		}
		id, err := r.store.StartScan(sctx, sc)
		if errors.Is(err, store.ErrScanRunning) {
			r.log.InfoContext(ctx, rtag+": another scan of the team is running, pick ends")
			return stepEnd
		}
		if err != nil {
			r.warn(ctx, rtag+": start scan failed", err)
			return stepEnd
		}
		sc.ID = id
		if err := r.store.SetScanDayScan(sctx, team, day, id); err != nil {
			r.warn(ctx, rtag+": record the day's scan failed", err)
			return stepEnd
		}
		r.log.InfoContext(ctx, fmt.Sprintf("%s: scan started at %s @ %s, %d files", rtag, branch, commit, sc.FilesTotal))
		return r.submitChunk(ctx, team, day, sc)
	}
}

func cursorPath(p string) string {
	if p == "" {
		return "<start>"
	}
	return p
}

// submitChunk queues the scan's next chunk at the back of the queue.
func (r *Runner) submitChunk(ctx context.Context, team string, day time.Time, sc store.Scan) step {
	if r.stopping() {
		r.log.InfoContext(ctx, scanTag(sc)+": shutdown began, scan paused")
		return stepEnd
	}
	r.queue.SubmitJob(store.RepoKey(sc.Project, sc.Repo), team, "scan-chunk", r.chunkJob(team, day))
	return stepQueued
}

// requeuePick queues a pick for the same day: the next repo.
func (r *Runner) requeuePick(ctx context.Context, team string, day time.Time) step {
	if r.stopping() {
		r.log.InfoContext(ctx, teamTag(team)+": shutdown began, pick not queued")
		return stepEnd
	}
	r.queue.SubmitJob(store.ScanKey(team), team, "scan-pick", r.pickJob(team, day))
	return stepQueued
}

func (r *Runner) chunkJob(team string, day time.Time) queue.JobFunc {
	return func(ctx context.Context, sched queue.Scheduler) bool {
		ctx = logging.With(ctx, "team", team)
		return r.hold(team, func() step { return r.prepare(ctx, sched, team, day) }) == stepStaged
	}
}

// chunkCall is what crosses the scan call's stage: the prompt, its count,
// the shown lines' hashes and the cursor to advance to. No file content
// beyond the prompt, which infer drops once sent.
type chunkCall struct {
	team         string
	day          time.Time
	scan         store.Scan
	llm          LLM
	prompt       string
	promptTokens int
	idx          diff.AnchorIndex
	files        []string // the chunk's paths, for the skip log of a passed chunk
	next         Cursor
	done         bool
	scanned      int
	skipped      int
	res          inference.SecurityScanResult
}

// prepare cuts the running scan's next chunk and stages its scan call.
func (r *Runner) prepare(ctx context.Context, sched queue.Scheduler, team string, day time.Time) step {
	// A chunk queued before shutdown began makes no call while the queue
	// drains: cursor and day stay, the next start resumes.
	if r.stopping() {
		r.log.InfoContext(ctx, teamTag(team)+": shutdown began, scan paused")
		return stepEnd
	}
	lt, why := r.liveTeam(team)
	if why != "" {
		r.log.InfoContext(ctx, teamTag(team)+": "+why+", scan paused")
		return stepEnd
	}
	sctx, cancel := context.WithTimeout(ctx, stageTimeout)
	defer cancel()

	d, ok, err := r.store.GetScanDay(sctx, team, day)
	if err != nil {
		r.warn(ctx, teamTag(team)+": read scan day failed", err)
		return stepEnd
	}
	if !ok || d.FinishedAt != nil {
		r.log.InfoContext(ctx, teamTag(team)+": scan day finished, chain ends")
		return stepEnd
	}
	sc, ok, err := r.store.RunningScan(sctx, team)
	if err != nil {
		r.warn(ctx, teamTag(team)+": read running scan failed", err)
		return stepEnd
	}
	if !ok {
		r.log.InfoContext(ctx, teamTag(team)+": no running scan, chain ends")
		return stepEnd
	}
	tag := scanTag(sc)

	info, err := lt.bb.RepoInfo(sctx, sc.Project, sc.Repo)
	switch {
	case bitbucket.Status(err) == http.StatusNotFound:
		return r.abandon(ctx, sctx, team, day, sc, EndRepoGone)
	case noPermission(err):
		return r.abandon(ctx, sctx, team, day, sc, EndNoAccess)
	case err != nil:
		return r.readFailed(ctx, team, day, sc, "read repo", err)
	case info.Archived:
		return r.abandon(ctx, sctx, team, day, sc, EndArchived)
	case !Eligible(lt.cfg, info):
		return r.abandon(ctx, sctx, team, day, sc, EndNotClaimed)
	}
	files, err := lt.bb.ListFiles(sctx, sc.Project, sc.Repo, sc.CommitID)
	switch {
	case bitbucket.Status(err) == http.StatusNotFound:
		return r.abandon(ctx, sctx, team, day, sc, EndCommitGone)
	case noPermission(err):
		return r.abandon(ctx, sctx, team, day, sc, EndNoAccess)
	case err != nil:
		return r.readFailed(ctx, team, day, sc, "list files", err)
	}

	budget := r.budget(lt.llm)
	if budget <= 0 {
		r.log.WarnContext(ctx, fmt.Sprintf("%s: model fits no chunk (ceiling %d), scan paused", tag, lt.llm.FitCeiling()))
		return stepEnd
	}
	// The reads have a deadline of their own, apart from the listing's: a
	// large repo's listing does not eat the reads' time. Build cuts the
	// chunk short when it runs out after a file was read.
	read := func(ctx context.Context, path string) (string, error) {
		return lt.bb.FetchFileContent(ctx, sc.Project, sc.Repo, sc.CommitID, path)
	}
	rctx, rcancel := context.WithTimeout(ctx, stageTimeout)
	ch, err := Build(rctx, Paths(files), Cursor{Path: sc.NextPath, Line: sc.NextLine}, budget, RenderedCost(r.count), read, maxChunkFiles)
	rcancel()
	// The rest of the stage (store writes, the call's staging) gets its
	// own deadline too: the listing's or the reads' may be spent.
	pctx, pcancel := context.WithTimeout(ctx, stageTimeout)
	defer pcancel()
	if noPermission(err) {
		return r.abandon(ctx, pctx, team, day, sc, EndNoAccess)
	}
	if err != nil {
		// Nothing read: one failed attempt, a read deadline included (a
		// hopeless repo is given up after maxFailedAttempts).
		return r.readFailed(ctx, team, day, sc, "cut chunk", err)
	}
	if ctx.Err() != nil || r.stopping() {
		r.log.InfoContext(ctx, tag+": shutdown began, scan paused")
		return stepEnd
	}
	if ch.Cut {
		r.log.InfoContext(ctx, fmt.Sprintf("%s: read deadline reached, chunk cut short before %s", tag, cursorPath(ch.Next.Path)))
	}
	for _, s := range ch.Skipped {
		r.log.InfoContext(ctx, fmt.Sprintf("%s: skipped %s: %s", tag, s.Path, s.Reason))
	}
	sctx = pctx

	if len(ch.Files) == 0 {
		r.log.InfoContext(ctx, tag+": chunk holds no file to scan, no call")
		if err := r.advance(ctx, sctx, &sc, ch.Next, ch.Done, ch.Scanned, len(ch.Skipped)); err != nil {
			return stepEnd
		}
		return r.nextStep(ctx, team, day, sc, ch.Done)
	}

	prompt := inference.RenderSecurityScanPrompt(r.scanTpl, fmt.Sprintf("%s/%s @ %s", sc.Project, sc.Repo, sc.CommitID), ch.Files)
	promptTokens := r.count(prompt)
	if ceiling := lt.llm.FitCeiling(); promptTokens > ceiling {
		r.log.WarnContext(ctx, fmt.Sprintf("%s: prompt %d tokens over the ceiling %d, chunk skipped, no call", tag, promptTokens, ceiling))
		for _, f := range ch.Files {
			r.log.InfoContext(ctx, fmt.Sprintf("%s: skipped %s: %s", tag, f.Path, SkipTooLarge))
		}
		if err := r.advance(ctx, sctx, &sc, ch.Next, ch.Done, 0, len(ch.Skipped)+ch.Scanned); err != nil {
			return stepEnd
		}
		return r.nextStep(ctx, team, day, sc, ch.Done)
	}

	took, err := r.store.TakeScanCall(sctx, team, day, r.cfg.MaxCallsPerDay)
	if err != nil {
		r.warn(ctx, tag+": take scan call failed", err)
		return stepEnd
	}
	if !took {
		r.log.InfoContext(ctx, tag+": day's scan calls used up")
		r.finishDay(ctx, team, day, &sc, DayBudgetSpent)
		return stepEnd
	}

	var paths []string
	for _, f := range ch.Files {
		paths = append(paths, f.Path)
	}
	st := &chunkCall{
		team: team, day: day, scan: sc, llm: lt.llm,
		prompt: prompt, promptTokens: promptTokens, idx: diff.IndexFiles(ch.Files), files: paths,
		next: ch.Next, done: ch.Done, scanned: ch.Scanned, skipped: len(ch.Skipped),
	}
	r.log.InfoContext(ctx, fmt.Sprintf("%s: scan call staged: %d files from %s:%d, %d prompt tokens",
		tag, len(ch.Files), cursorPath(sc.NextPath), sc.NextLine, promptTokens))
	sched.StageThen(ctx, store.RepoKey(sc.Project, sc.Repo), team,
		func(ctx context.Context) {
			defer r.releaseOnPanic(team)
			st.res = st.llm.SecurityScan(ctx, inference.SecurityScanRequest{Prompt: st.prompt, PromptTokens: st.promptTokens})
			st.prompt = ""
		},
		func(ctx context.Context, sched queue.Scheduler) bool {
			ctx = logging.With(ctx, "team", team)
			return r.hold(team, func() step { return r.postScan(ctx, sched, st) }) == stepStaged
		})
	return stepStaged
}

// releaseOnPanic ends the chain when an infer panics: the queue then runs
// no post, so nothing else would.
func (r *Runner) releaseOnPanic(team string) {
	if p := recover(); p != nil {
		r.release(team)
		panic(p)
	}
}

// readFailed follows a failed read of the running scan's repo (timeout,
// 5xx): one more failure at the cursor; the day ends scan_failed, so the
// tick does not retry it all day, and the next day resumes. The
// maxFailedAttempts-th gives the repo up and picks the next the same day.
// A read cut short by shutdown counts nothing.
func (r *Runner) readFailed(ctx context.Context, team string, day time.Time, sc store.Scan, what string, err error) step {
	tag := scanTag(sc)
	if ctx.Err() != nil || r.stopping() {
		r.log.InfoContext(ctx, tag+": "+what+" cut short by shutdown, scan paused", logging.Err(err))
		return stepEnd
	}
	// A fresh deadline: the stage's may be what ran out.
	fctx, cancel := context.WithTimeout(ctx, stageTimeout)
	defer cancel()
	n, ferr := r.store.FailScan(fctx, sc.ID)
	if ferr != nil {
		r.warn(ctx, tag+": "+what+" failed, counting it failed too", ferr)
		return stepEnd
	}
	sc.FailedAttempts = n
	if n >= maxFailedAttempts {
		r.log.WarnContext(ctx, fmt.Sprintf("%s: %s failed %d times in a row, repo given up", tag, what, n), logging.Err(err))
		return r.abandon(ctx, fctx, team, day, sc, EndReadFailed)
	}
	r.log.WarnContext(ctx, fmt.Sprintf("%s: %s failed (%d of %d), scan resumes next day", tag, what, n, maxFailedAttempts),
		logging.Err(err))
	r.finishDay(ctx, team, day, &sc, DayScanFailed)
	return stepEnd
}

// abandon ends the running scan and queues a pick for the same day.
func (r *Runner) abandon(ctx, sctx context.Context, team string, day time.Time, sc store.Scan, reason string) step {
	if err := r.store.EndScan(sctx, sc.ID, store.ScanAbandoned, reason); err != nil {
		r.warn(ctx, scanTag(sc)+": abandon scan failed", err)
		return stepEnd
	}
	r.log.InfoContext(ctx, fmt.Sprintf("%s: scan abandoned: %s, %d/%d files", scanTag(sc), reason, sc.FilesScanned, sc.FilesTotal))
	return r.requeuePick(ctx, team, day)
}

// advance moves the cursor past a handled chunk, or completes the scan
// when it was the last, counts and status in one write (CompleteScan).
// Done's zero cursor is never stored: a completed scan keeps the last
// chunk's start. sc is updated to match.
func (r *Runner) advance(ctx, sctx context.Context, sc *store.Scan, next Cursor, done bool, scanned, skipped int) error {
	if !done {
		if err := r.store.AdvanceScan(sctx, sc.ID, next.Path, next.Line, scanned, skipped); err != nil {
			r.warn(ctx, scanTag(*sc)+": advance cursor failed", err)
			return err
		}
		sc.NextPath, sc.NextLine = next.Path, next.Line
		sc.FilesScanned += scanned
		sc.FilesSkipped += skipped
		return nil
	}
	if err := r.store.CompleteScan(sctx, sc.ID, scanned, skipped); err != nil {
		r.warn(ctx, scanTag(*sc)+": complete scan failed", err)
		return err
	}
	sc.FilesScanned += scanned
	sc.FilesSkipped += skipped
	sc.Status = store.ScanCompleted
	r.log.InfoContext(ctx, fmt.Sprintf("%s: scan completed, %d scanned and %d skipped of %d files",
		scanTag(*sc), sc.FilesScanned, sc.FilesSkipped, sc.FilesTotal))
	return nil
}

// postScan records the scan call, its findings and the cursor, then
// stages the judge or queues the next chunk.
func (r *Runner) postScan(ctx context.Context, sched queue.Scheduler, st *chunkCall) step {
	sctx, cancel := context.WithTimeout(ctx, stageTimeout)
	defer cancel()
	sc, res := st.scan, st.res
	tag := scanTag(sc)

	r.logCall(ctx, tag, store.ScanCallScan, res.Outcome, res.Cost)
	if err := r.store.InsertScanCall(sctx, store.ScanCall{
		TeamSlug: st.team, Project: sc.Project, Repo: sc.Repo, ScanID: sc.ID, Day: st.day,
		Kind: store.ScanCallScan, Outcome: res.Outcome.String(), Call: review.LLMCallOf(st.llm.Label(), res.Cost),
	}); err != nil {
		r.warn(ctx, tag+": record scan call failed", err)
		return stepEnd
	}

	var cands []inference.ScanCandidate
	var rowIDs []int64
	switch res.Outcome {
	case inference.OutcomeOK:
		var err error
		cands, rowIDs, err = r.storeFindings(ctx, sctx, st)
		if err != nil {
			return stepEnd
		}
	case inference.OutcomeUnparseable, inference.OutcomeTooLarge:
		r.log.WarnContext(ctx, fmt.Sprintf("%s: scan call %s, chunk passed with no findings", tag, res.Outcome), logging.Err(res.Err))
	default:
		return r.scanFailed(ctx, sctx, st)
	}

	if err := r.advance(ctx, sctx, &sc, st.next, st.done, st.scanned, st.skipped); err != nil {
		return stepEnd
	}
	if len(cands) == 0 {
		return r.nextStep(ctx, st.team, st.day, sc, st.done)
	}
	lt, why := r.liveTeam(st.team)
	if why != "" {
		r.log.InfoContext(ctx, fmt.Sprintf("%s: %s, %d candidates stay unjudged", tag, why, len(cands)))
		r.endIfDone(ctx, st.team, st.day, sc, st.done)
		return stepEnd
	}
	// The post runs under the repo's key: the judge is staged under it.
	return r.startJudge(ctx, sctx, sched, lt, judgeCall{
		key: store.RepoKey(sc.Project, sc.Repo), team: st.team, day: st.day, scan: sc, done: st.done, llm: lt.llm,
		cands: cands, rowIDs: rowIDs,
	})
}

// endIfDone finishes the day when the chain stops early after the scan's
// last chunk, so no later pick starts a second repo that day. Not during
// shutdown: the pick after the restart finishes it.
func (r *Runner) endIfDone(ctx context.Context, team string, day time.Time, sc store.Scan, done bool) {
	if done && ctx.Err() == nil && !r.stopping() {
		r.finishDay(ctx, team, day, &sc, DayCompleted)
	}
}

// scanFailed follows a failed scan call: one more failure at the cursor,
// and the day ends scan_failed. Below maxFailedAttempts the chunk is
// scanned again the next day; at it the chunk is passed, its files logged
// and counted as skipped, so a chunk the model never answers does not hold
// the scan for good.
func (r *Runner) scanFailed(ctx, sctx context.Context, st *chunkCall) step {
	sc, res := st.scan, st.res
	tag := scanTag(sc)
	n, err := r.store.FailScan(sctx, sc.ID)
	if err != nil {
		r.warn(ctx, tag+": count the failed scan call failed", err)
	}
	if err != nil || n < maxFailedAttempts {
		r.log.WarnContext(ctx, fmt.Sprintf("%s: scan call %s (%d of %d), chunk scanned again next day",
			tag, res.Outcome, n, maxFailedAttempts), logging.Err(res.Err))
		r.finishDay(ctx, st.team, st.day, &sc, DayScanFailed)
		return stepEnd
	}
	r.log.WarnContext(ctx, fmt.Sprintf("%s: scan call %s, %d failures in a row: chunk passed", tag, res.Outcome, n),
		logging.Err(res.Err))
	for _, p := range slices.Compact(slices.Clone(st.files)) {
		r.log.InfoContext(ctx, fmt.Sprintf("%s: skipped %s: %s", tag, p, SkipScanFailed))
	}
	if err := r.advance(ctx, sctx, &sc, st.next, st.done, 0, st.skipped+st.scanned); err != nil {
		return stepEnd
	}
	r.finishDay(ctx, st.team, st.day, &sc, DayScanFailed)
	return stepEnd
}

// storeFindings validates the scan's findings and writes them: drops with
// their reason, repeats of a judged fingerprint with the row they repeat,
// the rest unjudged. It returns the judge's candidates (ID = position
// 1..n) and their rows' ids, index ID-1.
func (r *Runner) storeFindings(ctx, sctx context.Context, st *chunkCall) ([]inference.ScanCandidate, []int64, error) {
	sc := st.scan
	tag := scanTag(sc)
	v := inference.ValidateScanFindings(st.res.Findings, st.idx)
	row := func(f inference.ScanFinding, status string) store.ScanFinding {
		return store.ScanFinding{
			ScanID: sc.ID, TeamSlug: st.team, Project: sc.Project, Repo: sc.Repo, Day: st.day,
			File: f.File, Line: f.Line, EndLine: f.EndLine, Category: f.Category,
			Headline: f.Headline, Explanation: f.Explanation, Attack: f.Attack, Evidence: f.Evidence,
			HasSecret: inference.ScanHasSecret(f), Status: status,
		}
	}
	var rows []store.ScanFinding
	for _, d := range v.Dropped {
		r.log.InfoContext(ctx, fmt.Sprintf("%s: finding dropped: %s (%q:%d %s)", tag, d.Reason, d.Finding.File, d.Finding.Line, d.Finding.Category))
		fr := row(d.Finding, store.ScanFindingDroppedValidation)
		reason := d.Reason
		fr.DropReason = &reason
		// A secret in the text: the row's text carries it, not only the
		// evidence.
		fr.HasSecret = fr.HasSecret || d.Reason == inference.ScanDropSecretInText
		rows = append(rows, fr)
	}

	type keptFinding struct {
		f  inference.ScanFinding
		fp string
	}
	var kept []keptFinding
	seen := map[string]bool{}
	var fps []string
	for _, f := range v.Kept {
		fp := inference.ScanFingerprint(sc.Project, sc.Repo, f)
		if seen[fp] {
			r.log.InfoContext(ctx, fmt.Sprintf("%s: finding dropped: same fingerprint as an earlier one in this answer (%q:%d %s)", tag, f.File, f.Line, f.Category))
			continue
		}
		seen[fp] = true
		fps = append(fps, fp)
		kept = append(kept, keptFinding{f, fp})
	}
	known, err := r.store.ScanVerdicts(sctx, sc.Project, sc.Repo, fps)
	if err != nil {
		r.warn(ctx, tag+": read earlier verdicts failed", err)
		return nil, nil, err
	}
	var cands []inference.ScanCandidate
	candRow := map[int]int{} // candidate position -> index in rows
	for _, k := range kept {
		if prev, ok := known[k.fp]; ok {
			fr := row(k.f, store.ScanFindingRepeat)
			fr.Fingerprint = k.fp
			id := prev.ID
			fr.RepeatOf = &id
			r.log.InfoContext(ctx, fmt.Sprintf("%s: finding repeats #%d (%s), not judged again: %s:%d %s",
				tag, prev.ID, prev.Status, k.f.File, k.f.Line, k.f.Category))
			rows = append(rows, fr)
			continue
		}
		fr := row(k.f, store.ScanFindingUnjudged)
		fr.Fingerprint = k.fp
		cands = append(cands, inference.ScanCandidate{ID: len(cands) + 1, Finding: k.f})
		candRow[len(cands)] = len(rows)
		rows = append(rows, fr)
	}
	if len(rows) == 0 {
		r.log.InfoContext(ctx, tag+": no findings in chunk")
		return nil, nil, nil
	}
	ids, err := r.store.InsertScanFindings(sctx, rows)
	if err != nil {
		r.warn(ctx, tag+": store findings failed", err)
		return nil, nil, err
	}
	rowIDs := make([]int64, len(cands))
	for i := range cands {
		rowIDs[i] = ids[candRow[i+1]]
	}
	r.log.InfoContext(ctx, fmt.Sprintf("%s: %d findings: %d dropped, %d repeats, %d for the judge",
		tag, len(st.res.Findings), len(v.Dropped), len(rows)-len(v.Dropped)-len(cands), len(cands)))
	return cands, rowIDs, nil
}

// logCall logs a gateway call's outcome and cost, like a review's.
func (r *Runner) logCall(ctx context.Context, tag, kind string, outcome inference.Outcome, cost inference.CallCost) {
	line, warn := cost.LogLine()
	msg := fmt.Sprintf("%s: %s call %s, %s", tag, kind, outcome, line)
	if warn {
		r.log.WarnContext(ctx, msg)
		return
	}
	r.log.InfoContext(ctx, msg)
}

// nextStep follows a fully handled chunk: the day ends with a completed
// scan; else the next chunk is queued at the back, unless shutdown began
// or the team's scan is off now.
func (r *Runner) nextStep(ctx context.Context, team string, day time.Time, sc store.Scan, done bool) step {
	if done {
		r.finishDay(ctx, team, day, &sc, DayCompleted)
		return stepEnd
	}
	if r.stopping() {
		r.log.InfoContext(ctx, scanTag(sc)+": shutdown began, scan paused")
		return stepEnd
	}
	if _, why := r.liveTeam(team); why != "" {
		r.log.InfoContext(ctx, scanTag(sc)+": "+why+", scan paused")
		return stepEnd
	}
	return r.submitChunk(ctx, team, day, sc)
}

// finishDay reports what is pending, then stamps the day finished. A
// report outcome (no permission, report failed) wins over the scan's; no
// permission at the day's pick wins unless this report went through.
func (r *Runner) finishDay(ctx context.Context, team string, day time.Time, sc *store.Scan, outcome string) {
	tag := teamTag(team)
	if sc != nil {
		tag = scanTag(*sc)
	}
	r.mu.Lock()
	noPerm := r.noPerm[team].Equal(day)
	delete(r.noPerm, team)
	r.mu.Unlock()
	if o := r.reportPending(ctx, team, day); o != "" {
		outcome = o
		if noPerm {
			outcome = store.ScanDayReportNoPermission
		}
	}
	sctx, cancel := context.WithTimeout(ctx, stageTimeout)
	defer cancel()
	if err := r.store.FinishScanDay(sctx, team, day, outcome); err != nil {
		r.warn(ctx, tag+": finish scan day failed", err)
		return
	}
	used := 0
	if d, ok, err := r.store.GetScanDay(sctx, team, day); err == nil && ok {
		used = d.CallsUsed
	}
	scanned, total := 0, 0
	if sc != nil {
		scanned, total = sc.FilesScanned, sc.FilesTotal
	}
	r.log.InfoContext(ctx, fmt.Sprintf("%s: day finished: %s, %d/%d calls, %d/%d files",
		tag, outcome, used, r.cfg.MaxCallsPerDay, scanned, total))
}
