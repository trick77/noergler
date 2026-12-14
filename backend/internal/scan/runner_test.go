package scan

import (
	"context"
	"fmt"
	"io"
	"log/slog"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/trick77/noergler/internal/bitbucket"
	"github.com/trick77/noergler/internal/config"
	"github.com/trick77/noergler/internal/inference"
	"github.com/trick77/noergler/internal/queue"
	"github.com/trick77/noergler/internal/store"
	"github.com/trick77/noergler/internal/teams"
)

// ---- fake store ----

type fakeStore struct {
	days     map[string]*store.ScanDay // team|date
	scans    []*store.Scan
	calls    []store.ScanCall
	findings []*store.ScanFinding
	prs      []*store.ScanPR
	clock    time.Time
	failCall bool // InsertScanCall fails
	// failUnjudged: the next UnjudgedScansOf fails, once.
	failUnjudged bool
	// onFinish is called after a day is finished; nil = nothing.
	onFinish func()
	// event records the report's store writes into the harness's one
	// ordered log of calls; nil = none.
	event func(string)
}

func (s *fakeStore) record(e string) {
	if s.event != nil {
		s.event(e)
	}
}

func (s *fakeStore) ScanByID(_ context.Context, id int64) (store.Scan, bool, error) {
	if id < 1 || int(id) > len(s.scans) {
		return store.Scan{}, false, nil
	}
	return *s.scans[id-1], true, nil
}

// live reports whether the scan PR row id is opening or open.
func (s *fakeStore) live(id int64) bool {
	for _, p := range s.prs {
		if p.ID == id {
			return p.State == store.ScanPROpening || p.State == store.ScanPROpen
		}
	}
	return false
}

// ReportableScanFindings is the store's query: critical (or a repeat of a
// critical row), unreported, no row of the same fingerprint in a live
// scan PR; by project, repo, id.
func (s *fakeStore) ReportableScanFindings(_ context.Context, team string) ([]store.ScanFinding, error) {
	var out []store.ScanFinding
	for _, f := range s.findings {
		if f.TeamSlug != team || f.ReportedAt != nil {
			continue
		}
		critical := f.Status == store.ScanFindingCritical ||
			(f.Status == store.ScanFindingRepeat && f.RepeatOf != nil && s.findings[*f.RepeatOf-1].Status == store.ScanFindingCritical)
		if !critical {
			continue
		}
		inLive := false
		for _, x := range s.findings {
			if x.Project == f.Project && x.Repo == f.Repo && x.Fingerprint == f.Fingerprint && x.ScanPRID != nil && s.live(*x.ScanPRID) {
				inLive = true
			}
		}
		if !inLive {
			out = append(out, *f)
		}
	}
	slices.SortStableFunc(out, func(a, b store.ScanFinding) int {
		return strings.Compare(a.Project+"\x00"+a.Repo, b.Project+"\x00"+b.Repo)
	})
	return out, nil
}

func (s *fakeStore) MarkScanFindingReported(_ context.Context, id, scanPRID int64, commentID int) error {
	f := s.findings[id-1]
	at := s.tick()
	cid := int64(commentID)
	f.ScanPRID, f.CommentID, f.ReportedAt = &scanPRID, &cid, &at
	s.record(fmt.Sprintf("Mark %d", id))
	return nil
}

func (s *fakeStore) OpenScanPR(_ context.Context, project, repo string) (store.ScanPR, bool, error) {
	for _, p := range s.prs {
		if p.Project == project && p.Repo == repo && s.live(p.ID) {
			return *p, true, nil
		}
	}
	return store.ScanPR{}, false, nil
}

// InsertScanPR refuses a second live row of the repo, like the partial
// unique index.
func (s *fakeStore) InsertScanPR(ctx context.Context, p store.ScanPR) (int64, error) {
	if _, ok, _ := s.OpenScanPR(ctx, p.Project, p.Repo); ok {
		return 0, fmt.Errorf("duplicate key value violates unique constraint \"security_scan_prs_live_idx\"")
	}
	p.ID = int64(len(s.prs) + 1)
	p.State = store.ScanPROpening
	p.PRID = nil
	p.CreatedAt = s.tick()
	s.prs = append(s.prs, &p)
	s.record("InsertScanPR " + p.Branch + "@" + p.CommitID)
	return p.ID, nil
}

func (s *fakeStore) SetScanPROpen(_ context.Context, id int64, prID int) error {
	p := s.prs[id-1]
	p.PRID, p.State = &prID, store.ScanPROpen
	s.record(fmt.Sprintf("SetScanPROpen %d #%d", id, prID))
	return nil
}

// CloseScanPR is the store's: the row closed, and every unreported
// critical or repeat row of the repo whose fingerprint is in the PR
// stamped in it with no comment.
func (s *fakeStore) CloseScanPR(_ context.Context, project, repo string, prID int, state string) (store.ScanPR, bool, error) {
	for _, p := range s.prs {
		if p.Project == project && p.Repo == repo && p.PRID != nil && *p.PRID == prID && s.live(p.ID) {
			at := s.tick()
			p.State, p.ClosedAt = state, &at
			inPR := map[string]bool{}
			for _, f := range s.findings {
				if f.ScanPRID != nil && *f.ScanPRID == p.ID {
					inPR[f.Fingerprint] = true
				}
			}
			for _, f := range s.findings {
				if f.Project == project && f.Repo == repo && f.ReportedAt == nil && inPR[f.Fingerprint] &&
					(f.Status == store.ScanFindingCritical || f.Status == store.ScanFindingRepeat) {
					id := p.ID
					f.ReportedAt, f.ScanPRID, f.CommentID = &at, &id, nil
				}
			}
			s.record(fmt.Sprintf("CloseScanPR #%d %s", prID, state))
			return *p, true, nil
		}
	}
	return store.ScanPR{}, false, nil
}

// RefreshScanPR is the store's: an opening row only.
func (s *fakeStore) RefreshScanPR(_ context.Context, id int64, branch, commit string) error {
	p := s.prs[id-1]
	if p.State == store.ScanPROpening {
		p.Branch, p.CommitID = branch, commit
	}
	s.record("RefreshScanPR " + branch + "@" + commit)
	return nil
}

// DropScanReport is the store's: unreported critical and repeat rows of
// the repo stamped with no PR and no comment, a live scan PR row deleted.
func (s *fakeStore) DropScanReport(_ context.Context, project, repo string) (int64, error) {
	var n int64
	for _, f := range s.findings {
		if f.Project == project && f.Repo == repo && f.ReportedAt == nil &&
			(f.Status == store.ScanFindingCritical || f.Status == store.ScanFindingRepeat) {
			at := s.tick()
			f.ReportedAt, f.ScanPRID, f.CommentID = &at, nil, nil
			n++
		}
	}
	for _, p := range s.prs {
		if p.Project == project && p.Repo == repo && s.live(p.ID) {
			at := s.tick()
			p.State, p.ClosedAt = store.ScanPRDeleted, &at
		}
	}
	s.record(fmt.Sprintf("DropScanReport %s/%s %d", project, repo, n))
	return n, nil
}

func newFakeStore() *fakeStore {
	return &fakeStore{days: map[string]*store.ScanDay{}, clock: time.Date(2026, 1, 1, 0, 0, 0, 0, time.UTC)}
}

func dayKey(team string, day time.Time) string { return team + "|" + day.Format("2006-01-02") }

func (s *fakeStore) tick() time.Time { s.clock = s.clock.Add(time.Second); return s.clock }

func (s *fakeStore) ClaimScanDay(_ context.Context, team string, day time.Time) (bool, error) {
	k := dayKey(team, day)
	if _, ok := s.days[k]; ok {
		return false, nil
	}
	s.days[k] = &store.ScanDay{TeamSlug: team, Day: day, ClaimedAt: s.tick()}
	return true, nil
}

func (s *fakeStore) GetScanDay(_ context.Context, team string, day time.Time) (store.ScanDay, bool, error) {
	d, ok := s.days[dayKey(team, day)]
	if !ok {
		return store.ScanDay{}, false, nil
	}
	return *d, true, nil
}

func (s *fakeStore) TakeScanCall(_ context.Context, team string, day time.Time, max int) (bool, error) {
	d, ok := s.days[dayKey(team, day)]
	if !ok || d.FinishedAt != nil || d.CallsUsed >= max {
		return false, nil
	}
	d.CallsUsed++
	return true, nil
}

func (s *fakeStore) SetScanDayScan(_ context.Context, team string, day time.Time, id int64) error {
	if d, ok := s.days[dayKey(team, day)]; ok {
		d.ScanID = &id
	}
	return nil
}

func (s *fakeStore) FinishScanDay(_ context.Context, team string, day time.Time, outcome string) error {
	if d, ok := s.days[dayKey(team, day)]; ok && d.FinishedAt == nil {
		at := s.tick()
		d.FinishedAt, d.Outcome = &at, &outcome
		if s.onFinish != nil {
			s.onFinish()
		}
	}
	return nil
}

func (s *fakeStore) StartScan(_ context.Context, sc store.Scan) (int64, error) {
	for _, x := range s.scans {
		if x.TeamSlug == sc.TeamSlug && x.Status == store.ScanRunning {
			return 0, store.ErrScanRunning
		}
	}
	sc.ID = int64(len(s.scans) + 1)
	sc.Status = store.ScanRunning
	sc.StartedAt = s.tick()
	s.scans = append(s.scans, &sc)
	return sc.ID, nil
}

func (s *fakeStore) RunningScan(_ context.Context, team string) (store.Scan, bool, error) {
	for _, x := range s.scans {
		if x.TeamSlug == team && x.Status == store.ScanRunning {
			return *x, true, nil
		}
	}
	return store.Scan{}, false, nil
}

func (s *fakeStore) AdvanceScan(_ context.Context, id int64, path string, line, scanned, skipped int) error {
	x := s.scans[id-1]
	if x.Status == store.ScanRunning {
		x.NextPath, x.NextLine = path, line
		x.FilesScanned += scanned
		x.FilesSkipped += skipped
		x.FailedAttempts = 0
	}
	return nil
}

func (s *fakeStore) FailScan(_ context.Context, id int64) (int, error) {
	x := s.scans[id-1]
	if x.Status != store.ScanRunning {
		return 0, nil
	}
	x.FailedAttempts++
	return x.FailedAttempts, nil
}

func (s *fakeStore) CompleteScan(_ context.Context, id int64, scanned, skipped int) error {
	x := s.scans[id-1]
	if x.Status == store.ScanRunning {
		x.FilesScanned += scanned
		x.FilesSkipped += skipped
		x.FailedAttempts = 0
		x.Status = store.ScanCompleted
	}
	return nil
}

func (s *fakeStore) UnjudgedScansOf(_ context.Context, team string, since time.Time) ([]int64, error) {
	if s.failUnjudged {
		s.failUnjudged = false
		return nil, fmt.Errorf("boom")
	}
	var out []int64
	for _, f := range s.findings {
		if f.TeamSlug == team && f.Status == store.ScanFindingUnjudged && !f.Day.Before(since) && !slices.Contains(out, f.ScanID) {
			out = append(out, f.ScanID)
		}
	}
	slices.Sort(out)
	return out, nil
}

func (s *fakeStore) UnjudgedScanFindings(_ context.Context, scanID int64) ([]store.ScanFinding, error) {
	var out []store.ScanFinding
	for _, f := range s.findings {
		if f.ScanID == scanID && f.Status == store.ScanFindingUnjudged {
			out = append(out, *f)
		}
	}
	return out, nil
}

func (s *fakeStore) EndScan(_ context.Context, id int64, status, reason string) error {
	x := s.scans[id-1]
	if x.Status == store.ScanRunning {
		x.Status = status
		if reason != "" {
			x.EndReason = &reason
		}
	}
	return nil
}

func (s *fakeStore) LastScanByRepo(_ context.Context, team string) (map[store.PRKey]time.Time, error) {
	out := map[store.PRKey]time.Time{}
	for _, x := range s.scans {
		k := store.RepoKey(x.Project, x.Repo)
		if x.TeamSlug == team && x.StartedAt.After(out[k]) {
			out[k] = x.StartedAt
		}
	}
	return out, nil
}

func (s *fakeStore) InsertScanCall(_ context.Context, c store.ScanCall) error {
	if s.failCall {
		return fmt.Errorf("boom")
	}
	s.calls = append(s.calls, c)
	return nil
}

func (s *fakeStore) InsertScanFindings(_ context.Context, fs []store.ScanFinding) ([]int64, error) {
	var ids []int64
	for _, f := range fs {
		f.ID = int64(len(s.findings) + 1)
		s.findings = append(s.findings, &f)
		ids = append(ids, f.ID)
	}
	return ids, nil
}

func (s *fakeStore) ScanVerdicts(_ context.Context, project, repo string, fps []string) (map[string]store.ScanFinding, error) {
	out := map[string]store.ScanFinding{}
	for _, f := range s.findings {
		if f.Project != project || f.Repo != repo || !slices.Contains(fps, f.Fingerprint) {
			continue
		}
		switch f.Status {
		case store.ScanFindingJudgedDropped, store.ScanFindingNotCritical, store.ScanFindingCritical:
			out[f.Fingerprint] = *f // ascending ids: the last wins
		}
	}
	return out, nil
}

func (s *fakeStore) SetScanVerdict(_ context.Context, id int64, status, reason string, proof []string) error {
	f := s.findings[id-1]
	f.Status, f.Proof = status, proof
	f.JudgeReason = &reason
	return nil
}

// ---- fake Bitbucket ----

type fakeRepo struct {
	archived bool
	gone     bool // RepoInfo 404
	branch   string
	commit   string
	files    map[string]string
	commits  map[string]bool // commits ListFiles knows; nil = only commit
	listErr  error

	// The report's side.
	id        int
	refs      map[string]string // branches beside branch: name -> head
	reviewers []string
	prs       []*fakePR
}

// fakePR is a PR the report opened (or a test put there); id = index+1.
type fakePR struct {
	from, to, title, desc string
	reviewers             []string
	state                 string
	comments              []string
}

type fakeBB struct {
	teams.ScanBitbucket
	h        *harness
	project  string
	repos    map[string]*fakeRepo
	fetches  []string
	failFrom map[string]int // path -> the first fetch (1-based) that fails with a 500
	// errs is each method's scripted answers, one per call in order
	// (nil = the call works); past the end every call works.
	errs     map[string][]error
	comments int // the last comment id handed out
	marks    int // marker commits made
	// listDelay and readDelay are how long ListFiles and each
	// FetchFileContent take (synctest only).
	listDelay, readDelay time.Duration
}

// wait is a call taking d, cut short when ctx ends first. Meant for a
// synctest bubble.
func wait(ctx context.Context, d time.Duration) error {
	if d <= 0 {
		return nil
	}
	select {
	case <-time.After(d):
		return nil
	case <-ctx.Done():
		return ctx.Err()
	}
}

func (b *fakeBB) onWorker(what string) {
	if b.h.inInfer && !b.h.async {
		b.h.t.Errorf("Bitbucket %s called while an infer runs", what)
	}
	b.h.bbCalls++
}

// call records a report call in the harness's event log and returns its
// scripted error.
func (b *fakeBB) call(method, detail string) error {
	b.onWorker(method)
	b.h.events = append(b.h.events, strings.TrimSpace(method+" "+detail))
	q := b.errs[method]
	if len(q) == 0 {
		return nil
	}
	b.errs[method] = q[1:]
	return q[0]
}

func status(code int) error { return &bitbucket.StatusError{Method: "X", Path: "/x", Status: code} }

func (b *fakeBB) BotUsername() string { return "noergler-bot" }

func (b *fakeBB) BrowseURL(project, repo, path, at string, line int) string {
	return fmt.Sprintf("https://bb.example/projects/%s/repos/%s/browse/%s?at=%s#%d", project, repo, path, at, line)
}

func (b *fakeBB) CreateBranch(_ context.Context, project, slug, name, start string) error {
	if err := b.call("CreateBranch", name+"@"+start); err != nil {
		return err
	}
	r, err := b.repo(project, slug)
	if err != nil {
		return err
	}
	if r.refs == nil {
		r.refs = map[string]string{}
	}
	r.refs[name] = start
	return nil
}

func (b *fakeBB) DeleteBranch(_ context.Context, project, slug, name string) error {
	if err := b.call("DeleteBranch", name); err != nil {
		return err
	}
	r, err := b.repo(project, slug)
	if err != nil {
		return err
	}
	if _, ok := r.refs[name]; !ok {
		return status(404)
	}
	delete(r.refs, name)
	return nil
}

func (b *fakeBB) EditFile(_ context.Context, project, slug, branch, path, source, _ string, _ []byte) (string, error) {
	if err := b.call("EditFile", fmt.Sprintf("%s %s source=%q", branch, path, source)); err != nil {
		return "", err
	}
	r, err := b.repo(project, slug)
	if err != nil {
		return "", err
	}
	if _, ok := r.refs[branch]; !ok {
		return "", status(404)
	}
	b.marks++
	commit := fmt.Sprintf("m%d", b.marks)
	r.refs[branch] = commit
	return commit, nil
}

func (b *fakeBB) DefaultReviewers(_ context.Context, project, slug string, repoID int, from, to string) ([]string, error) {
	if err := b.call("DefaultReviewers", fmt.Sprintf("%d %s->%s", repoID, from, to)); err != nil {
		return nil, err
	}
	r, err := b.repo(project, slug)
	if err != nil {
		return nil, err
	}
	return r.reviewers, nil
}

func (b *fakeBB) CreatePR(_ context.Context, project, slug string, pr bitbucket.NewPR) (int, error) {
	if err := b.call("CreatePR", fmt.Sprintf("%s->%s reviewers=%s", pr.FromBranch, pr.ToBranch, strings.Join(pr.Reviewers, ","))); err != nil {
		return 0, err
	}
	r, err := b.repo(project, slug)
	if err != nil {
		return 0, err
	}
	r.prs = append(r.prs, &fakePR{from: pr.FromBranch, to: pr.ToBranch, title: pr.Title, desc: pr.Description,
		reviewers: pr.Reviewers, state: "OPEN"})
	return len(r.prs), nil
}

func (b *fakeBB) PRState(_ context.Context, project, slug string, prID int) (string, error) {
	if err := b.call("PRState", fmt.Sprintf("#%d", prID)); err != nil {
		return "", err
	}
	r, err := b.repo(project, slug)
	if err != nil {
		return "", err
	}
	if prID < 1 || prID > len(r.prs) {
		return "", status(404)
	}
	return r.prs[prID-1].state, nil
}

func (b *fakeBB) PRByBranch(_ context.Context, project, slug, branch string) (int, string, bool, error) {
	if err := b.call("PRByBranch", branch); err != nil {
		return 0, "", false, err
	}
	r, err := b.repo(project, slug)
	if err != nil {
		return 0, "", false, err
	}
	for i := len(r.prs) - 1; i >= 0; i-- {
		if r.prs[i].from == branch {
			return i + 1, r.prs[i].state, true, nil
		}
	}
	return 0, "", false, nil
}

func (b *fakeBB) PostPRComment(_ context.Context, project, slug string, prID int, text string) (int, int, error) {
	if err := b.call("PostPRComment", fmt.Sprintf("#%d", prID)); err != nil {
		return 0, 0, err
	}
	r, err := b.repo(project, slug)
	if err != nil {
		return 0, 0, err
	}
	if prID < 1 || prID > len(r.prs) {
		return 0, 0, status(404)
	}
	r.prs[prID-1].comments = append(r.prs[prID-1].comments, text)
	b.comments++
	return b.comments, 0, nil
}

func (b *fakeBB) repo(project, slug string) (*fakeRepo, error) {
	r, ok := b.repos[slug]
	if project != b.project || !ok || r.gone {
		return nil, &bitbucket.StatusError{Status: 404}
	}
	return r, nil
}

func (b *fakeBB) ListProjectRepos(_ context.Context, project string) ([]bitbucket.Repo, error) {
	b.onWorker("ListProjectRepos")
	var out []bitbucket.Repo
	for slug, r := range b.repos {
		if !r.gone && project == b.project {
			out = append(out, bitbucket.Repo{Project: project, Slug: slug, Archived: r.archived})
		}
	}
	return out, nil
}

func (b *fakeBB) RepoInfo(_ context.Context, project, slug string) (bitbucket.Repo, error) {
	if err := b.call("RepoInfo", slug); err != nil {
		return bitbucket.Repo{}, err
	}
	r, err := b.repo(project, slug)
	if err != nil {
		return bitbucket.Repo{}, err
	}
	return bitbucket.Repo{ID: r.id, Project: project, Slug: slug, Archived: r.archived}, nil
}

func (b *fakeBB) DefaultBranch(_ context.Context, project, slug string) (string, error) {
	b.onWorker("DefaultBranch")
	r, err := b.repo(project, slug)
	if err != nil {
		return "", err
	}
	return "refs/heads/" + r.branch, nil
}

func (b *fakeBB) BranchHead(_ context.Context, project, slug, branch string) (string, bool, error) {
	if err := b.call("BranchHead", branch); err != nil {
		return "", false, err
	}
	r, err := b.repo(project, slug)
	if err != nil {
		return "", false, err
	}
	if head, ok := r.refs[branch]; ok {
		return head, true, nil
	}
	if branch != r.branch || r.commit == "" {
		return "", false, nil
	}
	return r.commit, true, nil
}

func countOf(ss []string, s string) int {
	n := 0
	for _, x := range ss {
		if x == s {
			n++
		}
	}
	return n
}

func (b *fakeBB) known(r *fakeRepo, commit string) bool {
	if r.commits != nil {
		return r.commits[commit]
	}
	return commit == r.commit
}

func (b *fakeBB) ListFiles(ctx context.Context, project, slug, at string) ([]string, error) {
	b.onWorker("ListFiles")
	if err := wait(ctx, b.listDelay); err != nil {
		return nil, err
	}
	r, err := b.repo(project, slug)
	if err != nil {
		return nil, err
	}
	if r.listErr != nil {
		return nil, r.listErr
	}
	if !b.known(r, at) {
		return nil, &bitbucket.StatusError{Status: 404}
	}
	var out []string
	for p := range r.files {
		out = append(out, p)
	}
	return out, nil
}

func (b *fakeBB) FetchFileContent(ctx context.Context, project, slug, commit, path string) (string, error) {
	if err := b.call("FetchFileContent", path+"@"+commit); err != nil {
		return "", err
	}
	if err := wait(ctx, b.readDelay); err != nil {
		return "", err
	}
	b.fetches = append(b.fetches, path)
	if n := b.failFrom[path]; n > 0 && countOf(b.fetches, path) >= n {
		return "", &bitbucket.StatusError{Status: 500}
	}
	r, err := b.repo(project, slug)
	if err != nil {
		return "", err
	}
	c, ok := r.files[path]
	if !ok || !b.known(r, commit) {
		return "", &bitbucket.StatusError{Status: 404}
	}
	return c, nil
}

// ---- fake LLM ----

type fakeLLM struct {
	h        *harness
	ceiling  int
	scan     []inference.SecurityScanResult // scripted, in call order; past the end: OK, no findings
	judge    []inference.SecurityJudgeResult
	scanned  []string // prompts
	judged   []string
	scanFunc func(prompt string) inference.SecurityScanResult
}

func (l *fakeLLM) Ready() bool     { return true }
func (l *fakeLLM) FitCeiling() int { return l.ceiling }
func (l *fakeLLM) Label() string   { return "scan-model-medium" }

func (l *fakeLLM) SecurityScan(_ context.Context, req inference.SecurityScanRequest) inference.SecurityScanResult {
	if !l.h.inInfer && !l.h.async {
		l.h.t.Error("scan call outside an infer")
	}
	l.scanned = append(l.scanned, req.Prompt)
	if l.scanFunc != nil {
		return l.scanFunc(req.Prompt)
	}
	n := len(l.scanned) - 1
	if n < len(l.scan) {
		return l.scan[n]
	}
	return inference.SecurityScanResult{Findings: []inference.ScanFinding{}}
}

func (l *fakeLLM) SecurityJudge(_ context.Context, req inference.SecurityJudgeRequest) inference.SecurityJudgeResult {
	if !l.h.inInfer && !l.h.async {
		l.h.t.Error("judge call outside an infer")
	}
	l.judged = append(l.judged, req.Prompt)
	n := len(l.judged) - 1
	if n < len(l.judge) {
		return l.judge[n]
	}
	return inference.SecurityJudgeResult{Verdicts: []inference.JudgeVerdict{}}
}

// ---- fake team, queue, scheduler ----

type fakeTeam struct {
	cfg     *config.Team
	bb      *fakeBB
	llm     *fakeLLM
	blocked bool
	// blockedAsked counts BitbucketBlocked calls.
	blockedAsked int
}

func (t *fakeTeam) Config() *config.Team           { return t.cfg }
func (t *fakeTeam) Bitbucket() teams.ScanBitbucket { return t.bb }
func (t *fakeTeam) LLM() LLM                       { return t.llm }
func (t *fakeTeam) BitbucketBlocked(context.Context) bool {
	t.blockedAsked++
	return t.blocked
}

type queuedJob struct {
	key  store.PRKey
	name string
	fn   queue.JobFunc
}

type fakeQueue struct {
	jobs      []queuedJob
	submitted []string // "<name> <key tag>"
}

func (q *fakeQueue) SubmitJob(key store.PRKey, _, name string, fn queue.JobFunc) string {
	q.jobs = append(q.jobs, queuedJob{key, name, fn})
	q.submitted = append(q.submitted, name+" "+key.Tag())
	return queue.StatusQueued
}

// fakeSched runs infer, then post, synchronously.
type fakeSched struct {
	h      *harness
	stages []store.PRKey
}

func (s *fakeSched) Stage(ctx context.Context, key store.PRKey, team string, infer, post func(context.Context)) {
	s.StageThen(ctx, key, team, infer, func(ctx context.Context, _ queue.Scheduler) bool { post(ctx); return false })
}

func (s *fakeSched) StageThen(ctx context.Context, key store.PRKey, _ string, infer func(context.Context),
	post func(context.Context, queue.Scheduler) bool) {
	s.stages = append(s.stages, key)
	s.h.inInfer = true
	infer(ctx)
	s.h.inInfer = false
	post(ctx, s)
}

func (s *fakeSched) Spawn(context.Context, store.PRKey, string, string, func(context.Context)) {
	s.h.t.Error("Spawn not expected")
}

// ---- harness ----

const testTeamSlug = "team"

var (
	day1 = time.Date(2026, 12, 1, 0, 0, 0, 0, time.UTC)
	day2 = time.Date(2026, 12, 2, 0, 0, 0, 0, time.UTC)
)

type harness struct {
	t     *testing.T
	st    *fakeStore
	bb    *fakeBB
	llm   *fakeLLM
	team  *fakeTeam
	known bool
	q     *fakeQueue
	// sub, when set, is the runner's queue instead of q.
	sub      Submitter
	sched    *fakeSched
	stopping bool
	max      int
	chunk    int
	count    func(string) int // nil = one token per byte
	r        *Runner
	inInfer  bool
	// async: the jobs run on a real queue.Queue, whose pool runs the
	// infers; inInfer is not tracked then.
	async   bool
	bbCalls int
	// events is every Bitbucket call and report store write, in order.
	events []string
}

func newHarness(t *testing.T, repos map[string]*fakeRepo) *harness {
	h := &harness{t: t, st: newFakeStore(), q: &fakeQueue{}, known: true, max: 100, chunk: 200}
	h.st.event = func(e string) { h.events = append(h.events, e) }
	h.bb = &fakeBB{h: h, project: "P", repos: repos}
	h.llm = &fakeLLM{h: h, ceiling: 100_000}
	cfg := &config.Team{Slug: testTeamSlug, Projects: []config.ProjectScope{{Key: "P"}}}
	cfg.Review.SecurityScan = true
	h.team = &fakeTeam{cfg: cfg, bb: h.bb, llm: h.llm}
	h.sched = &fakeSched{h: h}
	h.newRunner()
	return h
}

// newRunner builds a fresh Runner on the same store: a restart.
func (h *harness) newRunner() {
	count := h.count
	if count == nil {
		count = func(s string) int { return len(s) }
	}
	var sub Submitter = h.q
	if h.sub != nil {
		sub = h.sub
	}
	h.r = New(Options{
		Store: h.st, Queue: sub,
		Teams: func(slug string) (Team, bool) {
			if slug != testTeamSlug || !h.known {
				return nil, false
			}
			return h.team, true
		},
		Count:         count,
		Config:        config.SecurityScan{MaxCallsPerDay: h.max, ChunkTokens: h.chunk},
		Log:           slog.New(slog.NewTextHandler(io.Discard, nil)),
		ScanTemplate:  "{scan_repo}\n{scan_files}",
		JudgeTemplate: "{judge_candidates}\n{judge_files}",
		Stopping:      func() bool { return h.stopping },
	})
}

func (h *harness) pick(day time.Time) {
	h.t.Helper()
	// fakeSched runs a staged call and its post inline: a handoff is fine.
	h.r.Pick(context.Background(), h.sched, testTeamSlug, day)
}

// runOne runs the first queued job.
func (h *harness) runOne() {
	h.t.Helper()
	if len(h.q.jobs) == 0 {
		h.t.Fatal("no job queued")
	}
	j := h.q.jobs[0]
	h.q.jobs = h.q.jobs[1:]
	j.fn(context.Background(), h.sched)
}

// drain runs queued jobs in order until none is left.
func (h *harness) drain() {
	h.t.Helper()
	for range 1000 {
		if len(h.q.jobs) == 0 {
			return
		}
		j := h.q.jobs[0]
		h.q.jobs = h.q.jobs[1:]
		j.fn(context.Background(), h.sched)
	}
	h.t.Fatal("queue never drained")
}

func (h *harness) day(d time.Time) store.ScanDay {
	h.t.Helper()
	sd, ok, _ := h.st.GetScanDay(context.Background(), testTeamSlug, d)
	if !ok {
		h.t.Fatalf("no day row for %s", d.Format("2006-01-02"))
	}
	return sd
}

func (h *harness) outcome(d time.Time) string {
	sd := h.day(d)
	if sd.FinishedAt == nil {
		return ""
	}
	return *sd.Outcome
}

func (h *harness) callKinds() []string {
	var out []string
	for _, c := range h.st.calls {
		out = append(out, c.Kind+":"+c.Outcome)
	}
	return out
}

func (h *harness) statuses() []string {
	var out []string
	for _, f := range h.st.findings {
		out = append(out, f.File+":"+f.Status)
	}
	return out
}

// lines is a file of n lines "<tag>-001\n".. (tag+5 bytes each).
func lines(tag string, n int) string {
	var b strings.Builder
	for i := 1; i <= n; i++ {
		fmt.Fprintf(&b, "%s-%03d\n", tag, i)
	}
	return b.String()
}

// oneRepo is repo "app" whose files are one per chunk at the default
// budget of 200 (10 lines, 60 bytes each for a one-letter name, 145 as
// rendered: heading and gutter).
func oneRepo(files ...string) map[string]*fakeRepo {
	fs := map[string]string{}
	for _, f := range files {
		fs[f] = lines(strings.TrimSuffix(f, ".go"), 10)
	}
	return map[string]*fakeRepo{"app": {branch: "main", commit: "c1", files: fs}}
}

func finding(file string, line int, evidence string) inference.ScanFinding {
	return inference.ScanFinding{
		File: file, Line: line, EndLine: line, Category: "injection",
		Headline: "h", Explanation: "e", Attack: "a", Evidence: []string{evidence},
	}
}

func scanOK(fs ...inference.ScanFinding) inference.SecurityScanResult {
	return inference.SecurityScanResult{Findings: fs}
}

func verdict(id int, v, reason string, proof ...string) inference.JudgeVerdict {
	return inference.JudgeVerdict{ID: id, Verdict: v, Reason: reason, Proof: proof}
}

func (h *harness) scan(i int) *store.Scan {
	h.t.Helper()
	if i >= len(h.st.scans) {
		h.t.Fatalf("no scan %d, have %d", i, len(h.st.scans))
	}
	return h.st.scans[i]
}

// ---- tests ----

func TestRunner_happyPath(t *testing.T) {
	h := newHarness(t, oneRepo("a.go", "b.go"))
	h.llm.scan = []inference.SecurityScanResult{
		scanOK(finding("a.go", 2, "a-002"), finding("a.go", 3, "not in the file")),
		scanOK(),
	}
	h.llm.judge = []inference.SecurityJudgeResult{
		{Verdicts: []inference.JudgeVerdict{verdict(1, inference.VerdictCritical, "critical", "a-002")}},
	}
	h.pick(day1)
	h.drain()

	if got := len(h.llm.scanned); got != 2 {
		t.Fatalf("scan calls = %d, want 2", got)
	}
	if !strings.Contains(h.llm.scanned[0], "## File: a.go") || !strings.Contains(h.llm.scanned[1], "## File: b.go") {
		t.Errorf("chunks = %q", h.llm.scanned)
	}
	if want := []string{"scan:ok", "judge:ok", "scan:ok"}; !slices.Equal(h.callKinds(), want) {
		t.Errorf("calls = %v, want %v", h.callKinds(), want)
	}
	if c := h.st.calls[0]; c.Call != nil || c.ScanID != 1 || c.Project != "P" || c.Repo != "app" {
		t.Errorf("scan call row = %+v", c)
	}
	if want := []string{"a.go:dropped_validation", "a.go:critical"}; !slices.Equal(h.statuses(), want) {
		t.Errorf("findings = %v, want %v", h.statuses(), want)
	}
	if r := h.st.findings[0].DropReason; r == nil || *r != inference.ScanDropEvidenceNotFound {
		t.Errorf("drop reason = %v", r)
	}
	if h.st.findings[0].Fingerprint != "" || h.st.findings[1].Fingerprint == "" {
		t.Error("fingerprint only on the kept finding")
	}
	if r := h.st.findings[1].JudgeReason; r == nil || *r != "critical" {
		t.Errorf("judge reason = %v", r)
	}
	sc := h.scan(0)
	if sc.Status != store.ScanCompleted || sc.FilesScanned != 2 || sc.FilesTotal != 2 || sc.Branch != "main" || sc.CommitID != "c1" {
		t.Errorf("scan = %+v", sc)
	}
	if sc.NextPath != "b.go" {
		t.Errorf("completed scan cursor = %q, want the last chunk's start", sc.NextPath)
	}
	d := h.day(day1)
	if d.CallsUsed != 2 || h.outcome(day1) != DayCompleted || d.ScanID == nil || *d.ScanID != 1 {
		t.Errorf("day = %+v outcome %q", d, h.outcome(day1))
	}
	if len(h.sched.stages) != 3 || h.sched.stages[0] != store.RepoKey("P", "app") {
		t.Errorf("stages = %v", h.sched.stages)
	}
	if h.bbCalls == 0 {
		t.Error("no Bitbucket call seen")
	}
}

// chunkHeads is each scan prompt's file headings: what the chunk was.
func chunkHeads(prompts []string) []string {
	var out []string
	for _, p := range prompts {
		var heads []string
		for _, l := range strings.Split(p, "\n") {
			if strings.HasPrefix(l, "## File: ") {
				heads = append(heads, strings.TrimPrefix(l, "## File: "))
			}
		}
		out = append(out, strings.Join(heads, ","))
	}
	return out
}

func TestRunner_budget(t *testing.T) {
	repos := func() map[string]*fakeRepo { return oneRepo("a.go", "b.go", "c.go") }

	straight := newHarness(t, repos())
	straight.pick(day1)
	straight.drain()
	want := chunkHeads(straight.llm.scanned)
	if len(want) != 3 {
		t.Fatalf("uninterrupted run cut %v", want)
	}

	h := newHarness(t, repos())
	h.max = 1
	h.newRunner()
	h.pick(day1)
	h.drain()
	if len(h.llm.scanned) != 1 || h.day(day1).CallsUsed != 1 || h.outcome(day1) != DayBudgetSpent {
		t.Fatalf("calls = %d, day %+v outcome %q", len(h.llm.scanned), h.day(day1), h.outcome(day1))
	}
	if sc := h.scan(0); sc.Status != store.ScanRunning || sc.NextPath != "b.go" || sc.FilesScanned != 1 {
		t.Errorf("scan = %+v, want running at b.go", sc)
	}

	h.pick(day1)
	h.drain()
	if len(h.llm.scanned) != 1 {
		t.Errorf("second Pick the same day called %d times", len(h.llm.scanned)-1)
	}

	h.pick(day2)
	h.drain()
	h.pick(time.Date(2026, 12, 3, 0, 0, 0, 0, time.UTC))
	h.drain()
	if got := chunkHeads(h.llm.scanned); !slices.Equal(got, want) {
		t.Errorf("chunks across days = %v, want %v", got, want)
	}
	if len(h.st.scans) != 1 || h.scan(0).Status != store.ScanCompleted {
		t.Errorf("scans = %d, first %+v", len(h.st.scans), h.scan(0))
	}
}

func TestRunner_restartMidDay(t *testing.T) {
	h := newHarness(t, oneRepo("a.go", "b.go", "c.go", "d.go"))
	h.max = 3
	h.newRunner()
	h.pick(day1)
	// Run one chunk, then "crash": the rest of the queue is lost.
	h.runOne()
	h.q.jobs = nil
	if len(h.llm.scanned) != 1 {
		t.Fatalf("calls before restart = %d", len(h.llm.scanned))
	}

	h.newRunner()
	h.pick(day1)
	h.drain()
	if got := len(h.llm.scanned); got != 3 {
		t.Errorf("calls = %d, want 3 (N)", got)
	}
	if d := h.day(day1); d.CallsUsed != 3 || h.outcome(day1) != DayBudgetSpent {
		t.Errorf("day = %+v outcome %q", d, h.outcome(day1))
	}
	if got, want := chunkHeads(h.llm.scanned), []string{"a.go", "b.go", "c.go"}; !slices.Equal(got, want) {
		t.Errorf("chunks = %v, want %v", got, want)
	}
}

func TestRunner_pickWhileChainRuns(t *testing.T) {
	h := newHarness(t, oneRepo("a.go", "b.go"))
	h.pick(day1)
	h.pick(day1) // the chain's chunk is queued: refused
	if len(h.q.jobs) != 1 {
		t.Fatalf("jobs = %d, want 1", len(h.q.jobs))
	}
	h.drain()
	if len(h.llm.scanned) != 2 {
		t.Errorf("calls = %d, want 2", len(h.llm.scanned))
	}
}

func TestRunner_repeat(t *testing.T) {
	h := newHarness(t, oneRepo("a.go"))
	h.llm.scan = []inference.SecurityScanResult{scanOK(finding("a.go", 2, "a-002"))}
	h.llm.judge = []inference.SecurityJudgeResult{
		{Verdicts: []inference.JudgeVerdict{verdict(1, inference.VerdictNotCritical, "limited_impact")}},
	}
	h.pick(day1)
	h.drain()
	if want := []string{"a.go:not_critical"}; !slices.Equal(h.statuses(), want) {
		t.Fatalf("day 1 findings = %v", h.statuses())
	}

	// Day 2: the repo is scanned again (it is the only one) and the same
	// finding comes back, twice in one answer.
	h.llm.scanFunc = func(string) inference.SecurityScanResult {
		return scanOK(finding("a.go", 2, "a-002"), finding("a.go", 2, "a-002"))
	}
	h.pick(day2)
	h.drain()
	if len(h.llm.judged) != 1 {
		t.Errorf("judge calls = %d, want 1 (none on day 2)", len(h.llm.judged))
	}
	if want := []string{"a.go:not_critical", "a.go:repeat"}; !slices.Equal(h.statuses(), want) {
		t.Fatalf("findings = %v, want %v", h.statuses(), want)
	}
	if r := h.st.findings[1].RepeatOf; r == nil || *r != 1 {
		t.Errorf("RepeatOf = %v, want 1", r)
	}
	if h.st.findings[1].Fingerprint != h.st.findings[0].Fingerprint {
		t.Error("repeat fingerprint differs")
	}
}

func TestRunner_judgeVerdicts(t *testing.T) {
	h := newHarness(t, oneRepo("a.go"))
	h.llm.scan = []inference.SecurityScanResult{scanOK(
		finding("a.go", 1, "a-001"), finding("a.go", 2, "a-002"), finding("a.go", 3, "a-003"), finding("a.go", 4, "a-004"),
	)}
	h.llm.judge = []inference.SecurityJudgeResult{{Verdicts: []inference.JudgeVerdict{
		verdict(1, inference.VerdictCritical, "critical", "a-001"),
		verdict(2, inference.VerdictCritical, "critical", "nowhere to be found"),
		verdict(3, inference.VerdictDropped, "test_or_example"),
		verdict(99, inference.VerdictCritical, "critical", "a-001"),
	}}}
	h.pick(day1)
	h.drain()
	want := []string{"a.go:critical", "a.go:not_critical", "a.go:judged_dropped", "a.go:unjudged"}
	if !slices.Equal(h.statuses(), want) {
		t.Fatalf("findings = %v, want %v", h.statuses(), want)
	}
	if r := h.st.findings[1].JudgeReason; r == nil || *r != inference.ReasonProofNotFound {
		t.Errorf("lowered reason = %v", r)
	}
}

func TestRunner_judgeFailed(t *testing.T) {
	h := newHarness(t, oneRepo("a.go"))
	h.llm.scan = []inference.SecurityScanResult{scanOK(finding("a.go", 1, "a-001"), finding("a.go", 2, "a-002"))}
	h.llm.judge = []inference.SecurityJudgeResult{{Outcome: inference.OutcomeError, Err: fmt.Errorf("502")}}
	h.pick(day1)
	h.drain()
	if want := []string{"a.go:unjudged", "a.go:unjudged"}; !slices.Equal(h.statuses(), want) {
		t.Errorf("findings = %v", h.statuses())
	}
	if want := []string{"scan:ok", "judge:error"}; !slices.Equal(h.callKinds(), want) {
		t.Errorf("calls = %v", h.callKinds())
	}
	if h.outcome(day1) != DayCompleted {
		t.Errorf("outcome = %q", h.outcome(day1))
	}
}

func TestRunner_scanFailed(t *testing.T) {
	h := newHarness(t, oneRepo("a.go", "b.go"))
	h.llm.scan = []inference.SecurityScanResult{{Outcome: inference.OutcomeTimedOut, Err: context.DeadlineExceeded}}
	h.pick(day1)
	h.drain()
	if h.outcome(day1) != DayScanFailed {
		t.Errorf("outcome = %q", h.outcome(day1))
	}
	if sc := h.scan(0); sc.Status != store.ScanRunning || sc.NextPath != "" || sc.FilesScanned != 0 {
		t.Errorf("scan = %+v, want the cursor unchanged", sc)
	}
	if want := []string{"scan:timed_out"}; !slices.Equal(h.callKinds(), want) {
		t.Errorf("calls = %v", h.callKinds())
	}

	// Next day the same chunk is cut again.
	h.pick(day2)
	h.drain()
	if got, want := chunkHeads(h.llm.scanned), []string{"a.go", "a.go", "b.go"}; !slices.Equal(got, want) {
		t.Errorf("chunks = %v, want %v", got, want)
	}
}

func TestRunner_unparseableAdvances(t *testing.T) {
	h := newHarness(t, oneRepo("a.go", "b.go"))
	h.llm.scan = []inference.SecurityScanResult{{Outcome: inference.OutcomeUnparseable}}
	h.pick(day1)
	h.drain()
	if got, want := chunkHeads(h.llm.scanned), []string{"a.go", "b.go"}; !slices.Equal(got, want) {
		t.Errorf("chunks = %v, want %v", got, want)
	}
	if h.outcome(day1) != DayCompleted || len(h.st.findings) != 0 {
		t.Errorf("outcome = %q findings %d", h.outcome(day1), len(h.st.findings))
	}
}

func TestRunner_abandoned(t *testing.T) {
	tests := []struct {
		name    string
		breakIt func(r *fakeRepo, h *harness)
		reason  string
	}{
		{"archived", func(r *fakeRepo, _ *harness) { r.archived = true }, EndArchived},
		{"repo gone", func(r *fakeRepo, _ *harness) { r.gone = true }, EndRepoGone},
		{"not claimed", func(_ *fakeRepo, h *harness) { h.team.cfg.Review.ExcludeRepos = []string{"aaa"} }, EndNotClaimed},
		{"commit gone", func(r *fakeRepo, _ *harness) { r.commit, r.commits = "c2", map[string]bool{"c2": true} }, EndCommitGone},
		{"repo unreadable", func(_ *fakeRepo, h *harness) { h.bb.errs = map[string][]error{"RepoInfo": {status(403)}} }, EndNoAccess},
		{"file list unreadable", func(r *fakeRepo, _ *harness) { r.listErr = status(401) }, EndNoAccess},
		{"file unreadable", func(_ *fakeRepo, h *harness) {
			h.bb.errs = map[string][]error{"FetchFileContent": {status(403)}}
		}, EndNoAccess},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			repos := oneRepo("a.go", "b.go")
			repos["aaa"] = repos["app"]
			repos["zzz"] = &fakeRepo{branch: "main", commit: "z1", files: map[string]string{"z.go": lines("z", 3)}}
			delete(repos, "app")
			h := newHarness(t, repos)
			h.pick(day1)
			h.runOne() // the first chunk of aaa
			tt.breakIt(repos["aaa"], h)
			h.drain()

			first := h.scan(0)
			if first.Repo != "aaa" || first.Status != store.ScanAbandoned || first.EndReason == nil || *first.EndReason != tt.reason {
				t.Fatalf("first scan = %+v", first)
			}
			var next *store.Scan
			for _, sc := range h.st.scans[1:] {
				if sc.Repo == "zzz" {
					next = sc
				}
			}
			if next == nil || next.Status != store.ScanCompleted {
				t.Fatalf("zzz not scanned the same day: %d scans", len(h.st.scans))
			}
			if h.outcome(day1) != DayCompleted {
				t.Errorf("outcome = %q", h.outcome(day1))
			}
		})
	}
}

func TestRunner_pickSkipsUnusableRepo(t *testing.T) {
	repos := oneRepo("a.go")
	repos["aaa"] = &fakeRepo{branch: "main", files: map[string]string{"x.go": "x\n"}} // no head commit
	h := newHarness(t, repos)
	h.pick(day1)
	h.drain()
	if len(h.st.scans) != 1 || h.scan(0).Repo != "app" {
		t.Errorf("scans = %d, first %+v", len(h.st.scans), h.scan(0))
	}
}

func TestRunner_noRepo(t *testing.T) {
	h := newHarness(t, map[string]*fakeRepo{"old": {archived: true, branch: "main", commit: "c"}})
	h.pick(day1)
	h.drain()
	if h.outcome(day1) != DayNoRepo || len(h.st.scans) != 0 {
		t.Errorf("outcome = %q scans %d", h.outcome(day1), len(h.st.scans))
	}
}

func TestRunner_switchOffBetweenChunks(t *testing.T) {
	h := newHarness(t, oneRepo("a.go", "b.go", "c.go"))
	// Switched off while the first chunk's call runs: nothing queued after it.
	h.llm.scanFunc = func(string) inference.SecurityScanResult {
		h.team.cfg.Review.SecurityScan = false
		return scanOK()
	}
	h.pick(day1)
	h.drain()
	if want := []string{"scan-chunk P/app#scan"}; !slices.Equal(h.q.submitted, want) {
		t.Errorf("submitted = %v, want %v", h.q.submitted, want)
	}
	if len(h.llm.scanned) != 1 {
		t.Errorf("calls = %d", len(h.llm.scanned))
	}
	if sc := h.scan(0); sc.Status != store.ScanRunning || sc.NextPath != "b.go" {
		t.Errorf("scan = %+v, want the cursor kept at b.go", sc)
	}
	if h.outcome(day1) != "" {
		t.Errorf("day finished: %q", h.outcome(day1))
	}

	// Switched off between the pick and the queued chunk: the chunk ends.
	h.llm.scanFunc = nil
	h.team.cfg.Review.SecurityScan = true
	h.pick(day1)
	h.team.cfg.Review.SecurityScan = false
	h.drain()
	if len(h.llm.scanned) != 1 || len(h.q.submitted) != 2 {
		t.Errorf("calls = %d submitted %v", len(h.llm.scanned), h.q.submitted)
	}

	// Disabled team: nothing.
	h.team.cfg.Review.SecurityScan = true
	h.known = false
	h.pick(day1)
	if len(h.q.submitted) != 2 {
		t.Errorf("disabled team submitted %v", h.q.submitted)
	}

	// Back on: resumes at b.go.
	h.known = true
	h.pick(day1)
	h.drain()
	if got, want := chunkHeads(h.llm.scanned), []string{"a.go", "b.go", "c.go"}; !slices.Equal(got, want) {
		t.Errorf("chunks = %v, want %v", got, want)
	}
}

func TestRunner_stopping(t *testing.T) {
	h := newHarness(t, oneRepo("a.go", "b.go"))
	// Shutdown begins while the first chunk's call runs: nothing queued
	// after it.
	h.llm.scanFunc = func(string) inference.SecurityScanResult {
		h.stopping = true
		return scanOK()
	}
	h.pick(day1)
	h.drain()
	h.llm.scanFunc = nil
	if len(h.llm.scanned) != 1 || len(h.q.jobs) != 0 {
		t.Errorf("calls = %d jobs %d", len(h.llm.scanned), len(h.q.jobs))
	}
	if sc := h.scan(0); sc.NextPath != "b.go" || h.outcome(day1) != "" {
		t.Errorf("scan = %+v outcome %q", sc, h.outcome(day1))
	}

	// After the stop a fresh process resumes.
	h.stopping = false
	h.newRunner()
	h.pick(day1)
	h.drain()
	if len(h.llm.scanned) != 2 || h.outcome(day1) != DayCompleted {
		t.Errorf("calls = %d outcome %q", len(h.llm.scanned), h.outcome(day1))
	}
}

// A chunk already queued when shutdown begins makes no call while the
// queue drains.
func TestRunner_stoppingQueuedChunk(t *testing.T) {
	h := newHarness(t, oneRepo("a.go", "b.go"))
	h.pick(day1)
	if len(h.q.jobs) != 1 {
		t.Fatalf("jobs = %d, want the first chunk queued", len(h.q.jobs))
	}
	h.stopping = true
	bb := h.bbCalls
	h.drain()
	if h.bbCalls != bb {
		t.Errorf("Bitbucket calls during the drain = %d", h.bbCalls-bb)
	}
	if len(h.llm.scanned) != 0 || len(h.llm.judged) != 0 || h.day(day1).CallsUsed != 0 {
		t.Errorf("scan calls %d, judge calls %d, taken %d", len(h.llm.scanned), len(h.llm.judged), h.day(day1).CallsUsed)
	}
	if sc := h.scan(0); sc.Status != store.ScanRunning || sc.NextPath != "" || h.outcome(day1) != "" {
		t.Errorf("scan = %+v outcome %q, want both untouched", sc, h.outcome(day1))
	}

	// The chain is released: a fresh process resumes.
	h.stopping = false
	h.newRunner()
	h.pick(day1)
	h.drain()
	if got, want := chunkHeads(h.llm.scanned), []string{"a.go", "b.go"}; !slices.Equal(got, want) {
		t.Errorf("chunks = %v, want %v", got, want)
	}
}

// The ceiling check before the call stays the last guard: a prompt the
// pieces' count misjudges is skipped, no call.
func TestRunner_promptOverCeiling(t *testing.T) {
	h := newHarness(t, oneRepo("a.go", "b.go"))
	h.llm.ceiling = 500 // budget 500-24-256 = 220: each file fits, alone
	// The whole prompt counts ten times its pieces.
	h.count = func(s string) int {
		if strings.HasPrefix(s, "P/app @") {
			return 10 * len(s)
		}
		return len(s)
	}
	h.newRunner()
	h.pick(day1)
	h.drain()
	if len(h.llm.scanned) != 0 || h.day(day1).CallsUsed != 0 {
		t.Errorf("calls = %d, taken %d", len(h.llm.scanned), h.day(day1).CallsUsed)
	}
	sc := h.scan(0)
	if sc.Status != store.ScanCompleted || sc.FilesSkipped != 2 || sc.FilesScanned != 0 {
		t.Errorf("scan = %+v", sc)
	}
}

func TestRunner_noFilesNoCall(t *testing.T) {
	repos := map[string]*fakeRepo{"app": {branch: "main", commit: "c1", files: map[string]string{
		"bin.go": "a\x00b\n", "empty.go": "",
	}}}
	h := newHarness(t, repos)
	h.pick(day1)
	h.drain()
	if len(h.llm.scanned) != 0 || h.day(day1).CallsUsed != 0 || h.outcome(day1) != DayCompleted {
		t.Errorf("calls = %d outcome %q", len(h.llm.scanned), h.outcome(day1))
	}
	if sc := h.scan(0); sc.FilesScanned != 1 || sc.FilesSkipped != 1 {
		t.Errorf("scan = %+v", sc)
	}
}

func TestRunner_judgeFileCap(t *testing.T) {
	var names []string
	for i := range 12 {
		names = append(names, fmt.Sprintf("f%02d.go", i))
	}
	h := newHarness(t, oneRepo(names...))
	h.chunk = 10_000
	h.newRunner()
	var fs []inference.ScanFinding
	for _, n := range names {
		fs = append(fs, finding(n, 1, strings.TrimSuffix(n, ".go")+"-001"))
	}
	h.llm.scan = []inference.SecurityScanResult{scanOK(fs...)}
	var vs []inference.JudgeVerdict
	for id := 1; id <= 12; id++ { // 11 and 12 were not asked: ignored
		vs = append(vs, verdict(id, inference.VerdictNotCritical, "limited_impact"))
	}
	h.llm.judge = []inference.SecurityJudgeResult{{Verdicts: vs}}
	h.pick(day1)
	h.drain()
	if len(h.llm.judged) != 1 {
		t.Fatalf("judge calls = %d", len(h.llm.judged))
	}
	p := h.llm.judged[0]
	if strings.Contains(p, "f10.go") || strings.Contains(p, "f11.go") || !strings.Contains(p, "## File: f09.go") {
		t.Errorf("judge prompt shows the wrong files")
	}
	unjudged := 0
	for _, f := range h.st.findings {
		if f.Status == store.ScanFindingUnjudged {
			unjudged++
			if f.File != "f10.go" && f.File != "f11.go" {
				t.Errorf("%s left unjudged", f.File)
			}
		}
	}
	if unjudged != 2 {
		t.Errorf("unjudged = %d, want 2", unjudged)
	}
}

func TestRunner_judgeWindowsMode(t *testing.T) {
	// 8 KB, 15 KB as rendered: one chunk, but over half the budget for the
	// judge.
	big := lines("big", 1000)
	repos := map[string]*fakeRepo{"app": {branch: "main", commit: "c1", files: map[string]string{"big.go": big}}}
	h := newHarness(t, repos)
	h.chunk = 15_500
	h.llm.ceiling = 100_000
	h.newRunner()
	h.llm.scan = []inference.SecurityScanResult{scanOK(finding("big.go", 500, "big-500"))}
	h.pick(day1)
	h.drain()
	if len(h.llm.judged) != 1 {
		t.Fatalf("judge calls = %d", len(h.llm.judged))
	}
	p := h.llm.judged[0]
	if !strings.Contains(p, "  350  big-350") || !strings.Contains(p, "  650  big-650") ||
		strings.Contains(p, "big-349") || strings.Contains(p, "big-651") {
		t.Error("judge prompt is not the ±150 window around line 500")
	}
	// Bitbucket fetched big.go twice: chunk and judge.
	if n := countOf(h.bb.fetches, "big.go"); n != 2 {
		t.Errorf("big.go fetched %d times", n)
	}
}

func TestRunner_judgeFetchFails(t *testing.T) {
	h := newHarness(t, oneRepo("a.go", "b.go"))
	h.chunk = 1000
	h.newRunner()
	h.llm.scan = []inference.SecurityScanResult{scanOK(finding("a.go", 1, "a-001"), finding("b.go", 1, "b-001"))}
	h.llm.judge = []inference.SecurityJudgeResult{{Verdicts: []inference.JudgeVerdict{
		verdict(1, inference.VerdictNotCritical, "limited_impact"), verdict(2, inference.VerdictNotCritical, "limited_impact"),
	}}}
	h.bb.failFrom = map[string]int{"b.go": 2} // the chunk's read works, the judge's fails
	h.pick(day1)
	h.drain()
	if want := []string{"a.go:not_critical", "b.go:unjudged"}; !slices.Equal(h.statuses(), want) {
		t.Errorf("findings = %v, want %v", h.statuses(), want)
	}
	if len(h.llm.judged) != 1 || strings.Contains(h.llm.judged[0], "b.go") {
		t.Error("judge saw b.go")
	}
}

func TestRunner_ledgerUnpriced(t *testing.T) {
	h := newHarness(t, oneRepo("a.go"))
	h.llm.scan = []inference.SecurityScanResult{{Findings: []inference.ScanFinding{},
		Cost: inference.CallCost{Answered: true, Model: "m"}}}
	h.pick(day1)
	h.drain()
	c := h.st.calls[0]
	if c.Call == nil || c.Call.CostNanoUSD != nil || c.Call.Profile != "scan-model-medium" || c.Call.Model != "m" {
		t.Errorf("call = %+v", c.Call)
	}
	if h.outcome(day1) != DayCompleted {
		t.Errorf("outcome = %q", h.outcome(day1))
	}
}

func TestRunner_storeErrorEndsCleanly(t *testing.T) {
	h := newHarness(t, oneRepo("a.go", "b.go"))
	h.st.failCall = true
	h.pick(day1)
	h.drain()
	if sc := h.scan(0); sc.NextPath != "" || sc.Status != store.ScanRunning {
		t.Errorf("scan = %+v, want the cursor untouched", sc)
	}
	if h.outcome(day1) != "" || len(h.q.jobs) != 0 {
		t.Errorf("outcome %q jobs %d", h.outcome(day1), len(h.q.jobs))
	}
	// The chain is released: a later Pick resumes.
	h.st.failCall = false
	h.pick(day1)
	h.drain()
	if h.outcome(day1) != DayCompleted {
		t.Errorf("outcome after resume = %q", h.outcome(day1))
	}
}

// A report outcome is the day's; what it left goes out on the next day's
// pick, before any model call.
func TestRunner_reportOutcome(t *testing.T) {
	h := newHarness(t, oneRepo("a.go"))
	h.llm.scan = []inference.SecurityScanResult{scanOK(finding("a.go", 2, "a-002"))}
	h.llm.judge = []inference.SecurityJudgeResult{
		{Verdicts: []inference.JudgeVerdict{verdict(1, inference.VerdictCritical, "critical", "a-002")}},
	}
	h.bb.errs = map[string][]error{"CreateBranch": {status(403)}}
	h.pick(day1)
	h.drain()
	if h.outcome(day1) != store.ScanDayReportNoPermission {
		t.Fatalf("outcome = %q", h.outcome(day1))
	}
	if f := h.st.findings[0]; f.Status != store.ScanFindingCritical || f.ReportedAt != nil {
		t.Fatalf("finding = %+v", f)
	}

	scans := len(h.llm.scanned)
	h.pick(day2) // runs the report, then queues the chunk
	if f := h.st.findings[0]; f.ReportedAt == nil {
		t.Error("finding not reported by the next pick")
	}
	if len(h.llm.scanned) != scans {
		t.Error("model called before the report")
	}
	h.drain()
	if h.outcome(day2) != DayCompleted {
		t.Errorf("day 2 outcome = %q", h.outcome(day2))
	}
}
