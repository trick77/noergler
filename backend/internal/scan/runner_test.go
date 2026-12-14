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
	clock    time.Time
	failCall bool // InsertScanCall fails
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
	}
	return nil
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
}

type fakeBB struct {
	teams.ScanBitbucket
	h        *harness
	project  string
	repos    map[string]*fakeRepo
	fetches  []string
	failFrom map[string]int // path -> the first fetch (1-based) that fails with a 500
}

func (b *fakeBB) onWorker(what string) {
	if b.h.inInfer {
		b.h.t.Errorf("Bitbucket %s called while an infer runs", what)
	}
	b.h.bbCalls++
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
	b.onWorker("RepoInfo")
	r, err := b.repo(project, slug)
	if err != nil {
		return bitbucket.Repo{}, err
	}
	return bitbucket.Repo{Project: project, Slug: slug, Archived: r.archived}, nil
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
	b.onWorker("BranchHead")
	r, err := b.repo(project, slug)
	if err != nil {
		return "", false, err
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

func (b *fakeBB) ListFiles(_ context.Context, project, slug, at string) ([]string, error) {
	b.onWorker("ListFiles")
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

func (b *fakeBB) FetchFileContent(_ context.Context, project, slug, commit, path string) (string, error) {
	b.onWorker("FetchFileContent")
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
	if !l.h.inInfer {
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
	if !l.h.inInfer {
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
	cfg *config.Team
	bb  *fakeBB
	llm *fakeLLM
}

func (t *fakeTeam) Config() *config.Team           { return t.cfg }
func (t *fakeTeam) Bitbucket() teams.ScanBitbucket { return t.bb }
func (t *fakeTeam) LLM() LLM                       { return t.llm }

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
	t        *testing.T
	st       *fakeStore
	bb       *fakeBB
	llm      *fakeLLM
	team     *fakeTeam
	known    bool
	q        *fakeQueue
	sched    *fakeSched
	stopping bool
	max      int
	chunk    int
	r        *Runner
	inInfer  bool
	bbCalls  int
}

func newHarness(t *testing.T, repos map[string]*fakeRepo) *harness {
	h := &harness{t: t, st: newFakeStore(), q: &fakeQueue{}, known: true, max: 100, chunk: 100}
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
	h.r = New(Options{
		Store: h.st, Queue: h.q,
		Teams: func(slug string) (Team, bool) {
			if slug != testTeamSlug || !h.known {
				return nil, false
			}
			return h.team, true
		},
		Count:         func(s string) int { return len(s) },
		Config:        config.SecurityScan{MaxCallsPerDay: h.max, ChunkTokens: h.chunk},
		Log:           slog.New(slog.NewTextHandler(io.Discard, nil)),
		ScanTemplate:  "{scan_repo}\n{scan_files}",
		JudgeTemplate: "{judge_candidates}\n{judge_files}",
		Stopping:      func() bool { return h.stopping },
	})
}

func (h *harness) pick(day time.Time) {
	h.t.Helper()
	if h.r.Pick(context.Background(), testTeamSlug, day) {
		h.t.Error("Pick reported a handoff")
	}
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
// budget of 100 (10 lines, 60 bytes each for a one-letter name).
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
		name   string
		break_ func(r *fakeRepo, h *harness)
		reason string
	}{
		{"archived", func(r *fakeRepo, _ *harness) { r.archived = true }, EndArchived},
		{"repo gone", func(r *fakeRepo, _ *harness) { r.gone = true }, EndRepoGone},
		{"not claimed", func(_ *fakeRepo, h *harness) { h.team.cfg.Review.ExcludeRepos = []string{"aaa"} }, EndNotClaimed},
		{"commit gone", func(r *fakeRepo, _ *harness) { r.commit, r.commits = "c2", map[string]bool{"c2": true} }, EndCommitGone},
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
			tt.break_(repos["aaa"], h)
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
	h.pick(day1)
	h.stopping = true
	h.drain()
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

func TestRunner_promptOverCeiling(t *testing.T) {
	h := newHarness(t, oneRepo("a.go", "b.go"))
	h.llm.ceiling = 150 // budget (150-24)*8/10 = 100: a.go fits, its rendered prompt does not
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
	big := lines("big", 1000) // 8 KB, over half of a 10 KB budget once the small file is added
	repos := map[string]*fakeRepo{"app": {branch: "main", commit: "c1", files: map[string]string{"big.go": big}}}
	h := newHarness(t, repos)
	h.chunk = 9000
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
