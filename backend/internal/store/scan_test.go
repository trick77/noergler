package store

import (
	"context"
	"errors"
	"sync"
	"testing"
	"time"
)

var scanDay = time.Date(2026, 12, 14, 0, 0, 0, 0, time.UTC)

func TestScanKeyTag(t *testing.T) {
	t.Parallel()
	for _, c := range []struct {
		k    PRKey
		want string
		scan bool
	}{
		{RepoKey("PROJ", "repo"), "PROJ/repo#scan", true},
		{ScanKey("platform"), "platform#scan", true},
		{PRKey{Project: "PROJ", Repo: "repo", PRID: 7}, "PROJ/repo#7", false},
	} {
		if got := c.k.Tag(); got != c.want {
			t.Errorf("%+v.Tag() = %q, want %q", c.k, got, c.want)
		}
		if got := c.k.IsScan(); got != c.scan {
			t.Errorf("%+v.IsScan() = %t, want %t", c.k, got, c.scan)
		}
	}
}

func TestSettings_SecurityScanRoundTrip(t *testing.T) {
	t.Parallel()
	s := testStore(t)
	ctx := context.Background()
	if err := s.PutSettings(ctx, "platform", TeamSettings{}, "jan"); err != nil {
		t.Fatal(err)
	}
	all, err := s.GetAllSettings(ctx)
	if err != nil {
		t.Fatal(err)
	}
	if all["platform"].SecurityScan {
		t.Fatal("security_scan on by default")
	}
	if err := s.PutSettings(ctx, "platform", TeamSettings{SecurityScan: true}, "jan"); err != nil {
		t.Fatal(err)
	}
	if all, _ = s.GetAllSettings(ctx); !all["platform"].SecurityScan {
		t.Error("security_scan not stored")
	}
	_ = s.PutSettings(ctx, "platform", TeamSettings{}, "jan")
	if all, _ = s.GetAllSettings(ctx); all["platform"].SecurityScan {
		t.Error("security_scan not cleared by the upsert")
	}
}

// Concurrent schedulers claim a day once.
func TestClaimScanDay_Concurrent(t *testing.T) {
	t.Parallel()
	s := testStore(t)
	ctx := context.Background()
	const n = 8
	results := make(chan bool, n)
	var wg sync.WaitGroup
	for range n {
		wg.Go(func() {
			ok, err := s.ClaimScanDay(ctx, "platform", scanDay)
			if err != nil {
				t.Error(err)
			}
			results <- ok
		})
	}
	wg.Wait()
	close(results)
	won := 0
	for ok := range results {
		if ok {
			won++
		}
	}
	if won != 1 {
		t.Fatalf("%d claims won, want 1", won)
	}
	d, ok, err := s.GetScanDay(ctx, "platform", scanDay)
	if err != nil || !ok {
		t.Fatalf("GetScanDay = %v, %v", ok, err)
	}
	if !d.Day.Equal(scanDay) || d.CallsUsed != 0 || d.FinishedAt != nil || d.ScanID != nil {
		t.Errorf("day row = %+v", d)
	}
	// Another team's day is its own.
	if ok, err := s.ClaimScanDay(ctx, "mobile", scanDay); err != nil || !ok {
		t.Errorf("mobile claim = %v, %v", ok, err)
	}
	if _, ok, _ := s.GetScanDay(ctx, "platform", scanDay.AddDate(0, 0, 1)); ok {
		t.Error("next day exists unclaimed")
	}
}

func TestTakeScanCall_NeverAboveMax(t *testing.T) {
	t.Parallel()
	s := testStore(t)
	ctx := context.Background()
	if _, err := s.ClaimScanDay(ctx, "platform", scanDay); err != nil {
		t.Fatal(err)
	}
	const max, tries = 5, 12
	results := make(chan bool, tries)
	var wg sync.WaitGroup
	for range tries {
		wg.Go(func() {
			ok, err := s.TakeScanCall(ctx, "platform", scanDay, max)
			if err != nil {
				t.Error(err)
			}
			results <- ok
		})
	}
	wg.Wait()
	close(results)
	taken := 0
	for ok := range results {
		if ok {
			taken++
		}
	}
	if taken != max {
		t.Errorf("%d calls taken, want %d", taken, max)
	}
	d, _, _ := s.GetScanDay(ctx, "platform", scanDay)
	if d.CallsUsed != max {
		t.Errorf("calls_used = %d, want %d", d.CallsUsed, max)
	}

	// A finished day gives nothing more, whatever the max; finish is once.
	if err := s.FinishScanDay(ctx, "platform", scanDay, ScanDayReportNoPermission); err != nil {
		t.Fatal(err)
	}
	if err := s.FinishScanDay(ctx, "platform", scanDay, "other"); err != nil {
		t.Fatal(err)
	}
	if ok, _ := s.TakeScanCall(ctx, "platform", scanDay, 100); ok {
		t.Error("call taken on a finished day")
	}
	d, _, _ = s.GetScanDay(ctx, "platform", scanDay)
	if d.FinishedAt == nil || d.Outcome == nil || *d.Outcome != ScanDayReportNoPermission {
		t.Errorf("finished day = %+v, want the first outcome", d)
	}
	// An unclaimed day gives nothing.
	if ok, _ := s.TakeScanCall(ctx, "mobile", scanDay, 100); ok {
		t.Error("call taken on an unclaimed day")
	}
}

func TestScan_OneRunningPerTeam(t *testing.T) {
	t.Parallel()
	s := testStore(t)
	ctx := context.Background()
	sc := Scan{TeamSlug: "platform", Project: "PROJ", Repo: "a", Branch: "master", CommitID: "c1", FilesTotal: 10}
	id, err := s.StartScan(ctx, sc)
	if err != nil {
		t.Fatal(err)
	}
	other := sc
	other.Repo = "b"
	if _, err := s.StartScan(ctx, other); !errors.Is(err, ErrScanRunning) {
		t.Fatalf("second running scan: err = %v, want ErrScanRunning", err)
	}
	mobile := sc
	mobile.TeamSlug = "mobile"
	if _, err := s.StartScan(ctx, mobile); err != nil {
		t.Fatalf("another team's scan: %v", err)
	}

	if err := s.AdvanceScan(ctx, id, "src/x.go", 120, 3, 1); err != nil {
		t.Fatal(err)
	}
	if err := s.AdvanceScan(ctx, id, "src/y.go", 0, 2, 0); err != nil {
		t.Fatal(err)
	}
	run, ok, err := s.RunningScan(ctx, "platform")
	if err != nil || !ok {
		t.Fatalf("RunningScan = %v, %v", ok, err)
	}
	if run.ID != id || run.NextPath != "src/y.go" || run.NextLine != 0 || run.FilesScanned != 5 ||
		run.FilesSkipped != 1 || run.FilesTotal != 10 || run.Status != ScanRunning {
		t.Errorf("running scan = %+v", run)
	}

	if err := s.EndScan(ctx, id, ScanCompleted, "done"); err != nil {
		t.Fatal(err)
	}
	if _, ok, _ := s.RunningScan(ctx, "platform"); ok {
		t.Error("ended scan still running")
	}
	byID, ok, err := s.ScanByID(ctx, id)
	if err != nil || !ok {
		t.Fatalf("ScanByID = %v, %v", ok, err)
	}
	if byID.ID != id || byID.Branch != "master" || byID.CommitID != "c1" || byID.Status != ScanCompleted ||
		byID.Repo != "a" || byID.FinishedAt == nil {
		t.Errorf("ScanByID = %+v", byID)
	}
	if _, ok, err := s.ScanByID(ctx, -1); err != nil || ok {
		t.Errorf("ScanByID of no scan = %v, %v", ok, err)
	}
	id2, err := s.StartScan(ctx, other)
	if err != nil {
		t.Fatalf("scan after the end: %v", err)
	}
	last, err := s.LastScanByRepo(ctx, "platform")
	if err != nil {
		t.Fatal(err)
	}
	if len(last) != 2 {
		t.Fatalf("LastScanByRepo = %v, want a and b", last)
	}
	var startA, startB time.Time
	_ = s.pool.QueryRow(ctx, `SELECT started_at FROM security_scans WHERE id = $1`, id).Scan(&startA)
	_ = s.pool.QueryRow(ctx, `SELECT started_at FROM security_scans WHERE id = $1`, id2).Scan(&startB)
	if !last[RepoKey("PROJ", "a")].Equal(startA) || !last[RepoKey("PROJ", "b")].Equal(startB) {
		t.Errorf("LastScanByRepo = %v", last)
	}
}

func TestScanPR_OneLivePerRepo(t *testing.T) {
	t.Parallel()
	s := testStore(t)
	ctx := context.Background()
	p := ScanPR{TeamSlug: "platform", Project: "PROJ", Repo: "a", Branch: "noergler/security-scan", CommitID: "c1"}
	id, err := s.InsertScanPR(ctx, p)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := s.InsertScanPR(ctx, p); err == nil {
		t.Fatal("second live scan PR for the repo accepted")
	}
	got, ok, err := s.OpenScanPR(ctx, "PROJ", "a")
	if err != nil || !ok || got.ID != id || got.State != ScanPROpening || got.PRID != nil {
		t.Fatalf("OpenScanPR = %+v, %v, %v", got, ok, err)
	}
	if err := s.SetScanPROpen(ctx, id, 42); err != nil {
		t.Fatal(err)
	}
	if is, _ := s.IsScanPR(ctx, "PROJ", "a", 42); !is {
		t.Error("IsScanPR false for the scan PR")
	}
	if is, _ := s.IsScanPR(ctx, "PROJ", "a", 43); is {
		t.Error("IsScanPR true for another PR")
	}
	if _, ok, _ := s.CloseScanPR(ctx, "PROJ", "a", 43, ScanPRDeclined); ok {
		t.Error("closed a PR that is no scan PR")
	}
	closed, ok, err := s.CloseScanPR(ctx, "PROJ", "a", 42, ScanPRDeclined)
	if err != nil || !ok || closed.ID != id || closed.State != ScanPRDeclined || closed.ClosedAt == nil ||
		closed.Branch != p.Branch {
		t.Fatalf("CloseScanPR = %+v, %v, %v", closed, ok, err)
	}
	if _, ok, _ := s.CloseScanPR(ctx, "PROJ", "a", 42, ScanPRMerged); ok {
		t.Error("closed twice")
	}
	if _, ok, _ := s.OpenScanPR(ctx, "PROJ", "a"); ok {
		t.Error("closed scan PR still live")
	}
	if _, err := s.InsertScanPR(ctx, p); err != nil {
		t.Errorf("new scan PR after close: %v", err)
	}
	if is, _ := s.IsScanPR(ctx, "PROJ", "a", 42); !is {
		t.Error("a closed scan PR is still a scan PR")
	}
}

func TestClaimScanNotice_Once(t *testing.T) {
	t.Parallel()
	s := testStore(t)
	ctx := context.Background()
	if ok, err := s.ClaimScanNotice(ctx, "PROJ", "a", 42, 7); err != nil || !ok {
		t.Fatalf("first claim = %v, %v", ok, err)
	}
	if ok, _ := s.ClaimScanNotice(ctx, "PROJ", "a", 42, 7); ok {
		t.Error("second claim won")
	}
	if ok, _ := s.ClaimScanNotice(ctx, "PROJ", "a", 42, 8); !ok {
		t.Error("another thread refused")
	}
}

func scanFindingFor(scanID int64, repo, fp, status string) ScanFinding {
	return ScanFinding{ScanID: scanID, TeamSlug: "platform", Project: "PROJ", Repo: repo, Day: scanDay,
		File: "a.go", Line: 1, EndLine: 2, Category: "injection", Headline: "h", Explanation: "e", Attack: "a",
		Evidence: []string{"x"}, Fingerprint: fp, Status: status}
}

func insertFindings(t *testing.T, s *Store, fs ...ScanFinding) []int64 {
	t.Helper()
	ids, err := s.InsertScanFindings(context.Background(), fs)
	if err != nil {
		t.Fatal(err)
	}
	if len(ids) != len(fs) {
		t.Fatalf("%d ids for %d findings", len(ids), len(fs))
	}
	return ids
}

func TestScanVerdicts_LatestJudged(t *testing.T) {
	t.Parallel()
	s := testStore(t)
	ctx := context.Background()
	ids := insertFindings(t, s,
		scanFindingFor(1, "a", "fp1", ScanFindingUnjudged),
		scanFindingFor(1, "a", "fp1", ScanFindingUnjudged),
		scanFindingFor(1, "a", "fp1", ScanFindingUnjudged),
		scanFindingFor(1, "a", "fp2", ScanFindingDroppedValidation),
		scanFindingFor(1, "b", "fp1", ScanFindingUnjudged),
	)
	if ids[0] >= ids[1] || ids[1] >= ids[2] {
		t.Fatalf("ids not in input order: %v", ids)
	}
	unjudged, err := s.UnjudgedScanFindings(ctx, 1)
	if err != nil || len(unjudged) != 4 || unjudged[0].ID != ids[0] {
		t.Fatalf("UnjudgedScanFindings = %d rows, %v", len(unjudged), err)
	}
	_ = s.SetScanVerdict(ctx, ids[0], ScanFindingCritical, "first", []string{"p1"})
	_ = s.SetScanVerdict(ctx, ids[1], ScanFindingNotCritical, "second", nil)
	// ids[2] stays unjudged: never a verdict.
	_ = s.SetScanVerdict(ctx, ids[4], ScanFindingCritical, "other repo", nil)

	v, err := s.ScanVerdicts(ctx, "PROJ", "a", []string{"fp1", "fp2", "fp3"})
	if err != nil {
		t.Fatal(err)
	}
	if len(v) != 1 {
		t.Fatalf("verdicts = %v, want fp1 only", v)
	}
	got := v["fp1"]
	if got.ID != ids[1] || got.Status != ScanFindingNotCritical || got.JudgeReason == nil || *got.JudgeReason != "second" ||
		len(got.Proof) != 0 {
		t.Errorf("fp1 verdict = %+v, want the second row", got)
	}
	if !got.Day.Equal(scanDay) || len(got.Evidence) != 1 {
		t.Errorf("row read back = %+v", got)
	}
}

func TestReportableScanFindings(t *testing.T) {
	t.Parallel()
	s := testStore(t)
	ctx := context.Background()
	ids := insertFindings(t, s,
		scanFindingFor(1, "b", "crit", ScanFindingCritical),
		scanFindingFor(1, "a", "crit", ScanFindingCritical),
		scanFindingFor(1, "a", "minor", ScanFindingNotCritical),
	)
	critB, critA, minorA := ids[0], ids[1], ids[2]
	repeatCrit := scanFindingFor(2, "a", "crit2", ScanFindingRepeat)
	repeatCrit.RepeatOf = &critA
	repeatMinor := scanFindingFor(2, "a", "minor", ScanFindingRepeat)
	repeatMinor.RepeatOf = &minorA
	other := scanFindingFor(3, "a", "crit", ScanFindingCritical)
	other.TeamSlug = "mobile"
	ids = insertFindings(t, s, repeatCrit, repeatMinor, other)
	repeatCritID := ids[0]

	report := func() []int64 {
		t.Helper()
		fs, err := s.ReportableScanFindings(ctx, "platform")
		if err != nil {
			t.Fatal(err)
		}
		var out []int64
		for _, f := range fs {
			out = append(out, f.ID)
		}
		return out
	}
	if got, want := report(), []int64{critA, repeatCritID, critB}; !equalIDs(got, want) {
		t.Fatalf("reportable = %v, want %v (repo a first, then b)", got, want)
	}

	// critA goes into a live scan PR: reported, and a fresh row with its
	// fingerprint waits while that PR is live.
	prID, err := s.InsertScanPR(ctx, ScanPR{TeamSlug: "platform", Project: "PROJ", Repo: "a", Branch: "x", CommitID: "c"})
	if err != nil {
		t.Fatal(err)
	}
	if err := s.MarkScanFindingReported(ctx, critA, prID, 99); err != nil {
		t.Fatal(err)
	}
	again := insertFindings(t, s, scanFindingFor(4, "a", "crit", ScanFindingCritical))[0]
	if got, want := report(), []int64{repeatCritID, critB}; !equalIDs(got, want) {
		t.Fatalf("reportable with a live scan PR = %v, want %v", got, want)
	}

	// Closed: the row found while the PR was live is stamped in it with no
	// comment, never reported; another fingerprint stays reportable.
	if err := s.SetScanPROpen(ctx, prID, 5); err != nil {
		t.Fatal(err)
	}
	if _, ok, _ := s.CloseScanPR(ctx, "PROJ", "a", 5, ScanPRMerged); !ok {
		t.Fatal("close failed")
	}
	if got, want := report(), []int64{repeatCritID, critB}; !equalIDs(got, want) {
		t.Fatalf("reportable after close = %v, want %v", got, want)
	}
	var stampedPR *int64
	var comment *int64
	var reported bool
	if err := s.pool.QueryRow(ctx, `SELECT reported_at IS NOT NULL, scan_pr_id, comment_id
		FROM security_scan_findings WHERE id = $1`, again).Scan(&reported, &stampedPR, &comment); err != nil {
		t.Fatal(err)
	}
	if !reported || stampedPR == nil || *stampedPR != prID || comment != nil {
		t.Errorf("row found while live = reported %v, PR %v, comment %v; want stamped in the closed PR", reported, stampedPR, comment)
	}

	// Found again by a scan after the close: reported.
	after := insertFindings(t, s, scanFindingFor(5, "a", "crit", ScanFindingCritical))[0]
	if got, want := report(), []int64{repeatCritID, after, critB}; !equalIDs(got, want) {
		t.Fatalf("reportable after a later scan = %v, want %v", got, want)
	}
}

// Day-2 and day-3 repeats found while the scan PR is open stay unreported;
// the decline stamps them, and the next report has nothing of them.
func TestCloseScanPR_StampsRepeatsFoundWhileLive(t *testing.T) {
	t.Parallel()
	s := testStore(t)
	ctx := context.Background()
	crit := insertFindings(t, s, scanFindingFor(1, "a", "fp", ScanFindingCritical))[0]
	row, err := s.InsertScanPR(ctx, ScanPR{TeamSlug: "platform", Project: "PROJ", Repo: "a", Branch: "x", CommitID: "c"})
	if err != nil {
		t.Fatal(err)
	}
	if err := s.SetScanPROpen(ctx, row, 1); err != nil {
		t.Fatal(err)
	}
	if err := s.MarkScanFindingReported(ctx, crit, row, 77); err != nil {
		t.Fatal(err)
	}
	rep := scanFindingFor(2, "a", "fp", ScanFindingRepeat)
	rep.RepeatOf = &crit
	other := scanFindingFor(2, "b", "fp", ScanFindingCritical) // another repo, same fingerprint
	ids := insertFindings(t, s, rep, rep, other)
	if _, ok, err := s.CloseScanPR(ctx, "PROJ", "a", 1, ScanPRDeclined); err != nil || !ok {
		t.Fatalf("close = %v, %v", ok, err)
	}
	fs, err := s.ReportableScanFindings(ctx, "platform")
	if err != nil || len(fs) != 1 || fs[0].ID != ids[2] {
		t.Fatalf("reportable = %+v, %v; want repo b's row only", fs, err)
	}
	var c *int64
	if err := s.pool.QueryRow(ctx, `SELECT comment_id FROM security_scan_findings WHERE id = $1`, crit).Scan(&c); err != nil ||
		c == nil || *c != 77 {
		t.Errorf("reported row rewritten: comment %v, %v", c, err)
	}
	// A close of no live PR stamps nothing.
	later := insertFindings(t, s, rep)[0]
	if _, ok, _ := s.CloseScanPR(ctx, "PROJ", "a", 1, ScanPRMerged); ok {
		t.Error("closed twice")
	}
	fs, _ = s.ReportableScanFindings(ctx, "platform")
	if len(fs) != 2 || fs[0].ID != later {
		t.Errorf("reportable = %+v, want the later repeat and repo b's", fs)
	}
}

func TestScan_FailedAttempts(t *testing.T) {
	t.Parallel()
	s := testStore(t)
	ctx := context.Background()
	id, err := s.StartScan(ctx, Scan{TeamSlug: "platform", Project: "PROJ", Repo: "a", Branch: "m", CommitID: "c"})
	if err != nil {
		t.Fatal(err)
	}
	for want := 1; want <= 2; want++ {
		if n, err := s.FailScan(ctx, id); err != nil || n != want {
			t.Fatalf("FailScan = %d, %v, want %d", n, err, want)
		}
	}
	if sc, _, _ := s.RunningScan(ctx, "platform"); sc.FailedAttempts != 2 {
		t.Errorf("FailedAttempts = %d, want 2", sc.FailedAttempts)
	}
	if err := s.AdvanceScan(ctx, id, "b.go", 1, 1, 0); err != nil {
		t.Fatal(err)
	}
	if sc, _, _ := s.RunningScan(ctx, "platform"); sc.FailedAttempts != 0 {
		t.Errorf("FailedAttempts after advance = %d, want 0", sc.FailedAttempts)
	}
	if n, _ := s.FailScan(ctx, id); n != 1 {
		t.Errorf("FailScan after advance = %d, want 1", n)
	}
	if err := s.EndScan(ctx, id, ScanAbandoned, "read_failed"); err != nil {
		t.Fatal(err)
	}
	if n, err := s.FailScan(ctx, id); err != nil || n != 0 {
		t.Errorf("FailScan of an ended scan = %d, %v", n, err)
	}
	if sc, ok, _ := s.ScanByID(ctx, id); !ok || sc.Status != ScanAbandoned || sc.FailedAttempts != 1 {
		t.Errorf("ended scan = %+v, %v", sc, ok)
	}
}

// CompleteScan adds the last chunk's counts and completes in one write;
// an ended scan is left alone, so a replay never counts twice.
func TestCompleteScan(t *testing.T) {
	t.Parallel()
	s := testStore(t)
	ctx := context.Background()
	id, err := s.StartScan(ctx, Scan{TeamSlug: "platform", Project: "PROJ", Repo: "a", Branch: "m", CommitID: "c",
		NextLine: 1, FilesTotal: 5})
	if err != nil {
		t.Fatal(err)
	}
	if err := s.AdvanceScan(ctx, id, "c.go", 1, 2, 1); err != nil {
		t.Fatal(err)
	}
	_, _ = s.FailScan(ctx, id)
	for range 2 {
		if err := s.CompleteScan(ctx, id, 2, 0); err != nil {
			t.Fatal(err)
		}
	}
	sc, ok, err := s.ScanByID(ctx, id)
	if err != nil || !ok {
		t.Fatal(ok, err)
	}
	if sc.Status != ScanCompleted || sc.FinishedAt == nil || sc.EndReason != nil || sc.FilesScanned != 4 ||
		sc.FilesSkipped != 1 || sc.FailedAttempts != 0 || sc.NextPath != "c.go" {
		t.Errorf("completed scan = %+v", sc)
	}
	if _, ok, _ := s.RunningScan(ctx, "platform"); ok {
		t.Error("scan still running")
	}
}

// UnjudgedScansOf: the team's scans with unjudged rows on since's date or
// later, oldest scan first.
func TestUnjudgedScansOf(t *testing.T) {
	t.Parallel()
	s := testStore(t)
	ctx := context.Background()
	old := scanFindingFor(3, "a", "f-old", ScanFindingUnjudged)
	old.Day = scanDay.AddDate(0, 0, -8)
	other := scanFindingFor(4, "a", "f-other", ScanFindingUnjudged)
	other.TeamSlug = "mobile"
	insertFindings(t, s,
		scanFindingFor(7, "a", "f1", ScanFindingUnjudged),
		scanFindingFor(5, "a", "f2", ScanFindingUnjudged),
		scanFindingFor(5, "a", "f3", ScanFindingUnjudged),
		scanFindingFor(6, "a", "f4", ScanFindingCritical),
		old, other,
	)
	got, err := s.UnjudgedScansOf(ctx, "platform", scanDay.AddDate(0, 0, -7))
	if err != nil {
		t.Fatal(err)
	}
	if !equalIDs(got, []int64{5, 7}) {
		t.Errorf("scans = %v, want [5 7]", got)
	}
	if got, err := s.UnjudgedScansOf(ctx, "nobody", scanDay); err != nil || len(got) != 0 {
		t.Errorf("team with none = %v, %v", got, err)
	}
}

func TestRefreshScanPR_OpeningOnly(t *testing.T) {
	t.Parallel()
	s := testStore(t)
	ctx := context.Background()
	id, err := s.InsertScanPR(ctx, ScanPR{TeamSlug: "platform", Project: "PROJ", Repo: "a", Branch: "b1", CommitID: "c1"})
	if err != nil {
		t.Fatal(err)
	}
	if err := s.RefreshScanPR(ctx, id, "b2", "c2"); err != nil {
		t.Fatal(err)
	}
	p, _, _ := s.OpenScanPR(ctx, "PROJ", "a")
	if p.Branch != "b2" || p.CommitID != "c2" {
		t.Errorf("refreshed row = %+v", p)
	}
	if err := s.SetScanPROpen(ctx, id, 9); err != nil {
		t.Fatal(err)
	}
	if err := s.RefreshScanPR(ctx, id, "b3", "c3"); err != nil {
		t.Fatal(err)
	}
	if p, _, _ := s.OpenScanPR(ctx, "PROJ", "a"); p.Branch != "b2" || p.CommitID != "c2" {
		t.Errorf("open row refreshed: %+v", p)
	}
}

func TestDropScanReport(t *testing.T) {
	t.Parallel()
	s := testStore(t)
	ctx := context.Background()
	ids := insertFindings(t, s,
		scanFindingFor(1, "a", "crit", ScanFindingCritical),
		scanFindingFor(1, "a", "minor", ScanFindingNotCritical),
		scanFindingFor(1, "a", "done", ScanFindingCritical),
		scanFindingFor(1, "b", "crit", ScanFindingCritical),
	)
	critA, minorA, doneA, critB := ids[0], ids[1], ids[2], ids[3]
	repeat := scanFindingFor(2, "a", "crit2", ScanFindingRepeat)
	repeat.RepeatOf = &critA
	repeatID := insertFindings(t, s, repeat)[0]

	prID, err := s.InsertScanPR(ctx, ScanPR{TeamSlug: "platform", Project: "PROJ", Repo: "a", Branch: "x", CommitID: "c"})
	if err != nil {
		t.Fatal(err)
	}
	if err := s.SetScanPROpen(ctx, prID, 5); err != nil {
		t.Fatal(err)
	}
	if err := s.MarkScanFindingReported(ctx, doneA, prID, 99); err != nil {
		t.Fatal(err)
	}
	bRow, err := s.InsertScanPR(ctx, ScanPR{TeamSlug: "platform", Project: "PROJ", Repo: "b", Branch: "x", CommitID: "c"})
	if err != nil {
		t.Fatal(err)
	}

	n, err := s.DropScanReport(ctx, "PROJ", "a")
	if err != nil || n != 2 {
		t.Fatalf("DropScanReport = %d, %v, want 2 (critA, its repeat)", n, err)
	}
	type stamp struct {
		reported        bool
		scanPR, comment *int64
	}
	read := func(id int64) stamp {
		t.Helper()
		var st stamp
		if err := s.pool.QueryRow(ctx, `SELECT reported_at IS NOT NULL, scan_pr_id, comment_id
			FROM security_scan_findings WHERE id = $1`, id).Scan(&st.reported, &st.scanPR, &st.comment); err != nil {
			t.Fatal(err)
		}
		return st
	}
	for _, id := range []int64{critA, repeatID} {
		if st := read(id); !st.reported || st.scanPR != nil || st.comment != nil {
			t.Errorf("finding %d = %+v, want stamped with no PR", id, st)
		}
	}
	if st := read(minorA); st.reported {
		t.Error("a not critical finding stamped")
	}
	if st := read(doneA); st.scanPR == nil || *st.scanPR != prID || st.comment == nil || *st.comment != 99 {
		t.Errorf("reported finding rewritten: %+v", st)
	}
	if _, ok, _ := s.OpenScanPR(ctx, "PROJ", "a"); ok {
		t.Error("repo a's scan PR still live")
	}
	var state string
	if err := s.pool.QueryRow(ctx, `SELECT state FROM security_scan_prs WHERE id = $1`, prID).Scan(&state); err != nil || state != ScanPRDeleted {
		t.Errorf("repo a's row state = %q, %v", state, err)
	}
	if p, ok, _ := s.OpenScanPR(ctx, "PROJ", "b"); !ok || p.ID != bRow {
		t.Error("repo b's scan PR closed")
	}
	fs, err := s.ReportableScanFindings(ctx, "platform")
	if err != nil || len(fs) != 1 || fs[0].ID != critB {
		t.Fatalf("reportable = %+v, %v, want repo b's only", fs, err)
	}

	// Nothing left: a second drop stamps nothing.
	if n, err := s.DropScanReport(ctx, "PROJ", "a"); err != nil || n != 0 {
		t.Errorf("second DropScanReport = %d, %v", n, err)
	}
}

func equalIDs(a, b []int64) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i] != b[i] {
			return false
		}
	}
	return true
}

func TestScanCalls_DailyCostAndSummary(t *testing.T) {
	t.Parallel()
	s := testStore(t)
	ctx := context.Background()
	cost := func(n int64) *int64 { return &n }
	next := scanDay.AddDate(0, 0, 1)
	third := scanDay.AddDate(0, 0, 2)
	for _, c := range []ScanCall{
		{TeamSlug: "platform", Project: "PROJ", Repo: "a", ScanID: 1, Day: scanDay, Kind: ScanCallScan, Outcome: "ok",
			Call: &LLMCall{Profile: "p", CostNanoUSD: cost(100)}},
		{TeamSlug: "platform", Project: "PROJ", Repo: "a", ScanID: 1, Day: scanDay, Kind: ScanCallJudge, Outcome: "ok",
			Call: &LLMCall{Profile: "p", CostNanoUSD: cost(50)}},
		// A call that never answered (timed out) billed nothing: the day
		// keeps its sum.
		{TeamSlug: "platform", Project: "PROJ", Repo: "a", ScanID: 1, Day: next, Kind: ScanCallScan, Outcome: "ok",
			Call: &LLMCall{Profile: "p", CostNanoUSD: cost(70)}},
		{TeamSlug: "platform", Project: "PROJ", Repo: "a", ScanID: 1, Day: next, Kind: ScanCallScan, Outcome: "timed_out"},
		// Answered, not priced: the day has no cost.
		{TeamSlug: "platform", Project: "PROJ", Repo: "a", ScanID: 1, Day: third, Kind: ScanCallScan, Outcome: "ok",
			Call: &LLMCall{Profile: "p", CostNanoUSD: cost(30)}},
		{TeamSlug: "platform", Project: "PROJ", Repo: "a", ScanID: 1, Day: third, Kind: ScanCallScan, Outcome: "ok",
			Call: &LLMCall{Profile: "p"}},
		{TeamSlug: "mobile", Project: "MOB", Repo: "m", ScanID: 2, Day: scanDay, Kind: ScanCallScan, Outcome: "error"},
	} {
		if err := s.InsertScanCall(ctx, c); err != nil {
			t.Fatal(err)
		}
	}
	buckets, err := s.DailyScanCost(ctx, scanDay)
	if err != nil {
		t.Fatal(err)
	}
	if len(buckets) != 4 {
		t.Fatalf("buckets = %+v", buckets)
	}
	mob, plat, platNext, platThird := buckets[0], buckets[1], buckets[2], buckets[3]
	if mob.TeamSlug != "mobile" || mob.CostNanoUSD == nil || *mob.CostNanoUSD != 0 || mob.Unpriced != 0 {
		t.Errorf("mobile = %+v, want 0: its one call never answered", mob)
	}
	if plat.TeamSlug != "platform" || !plat.Day.Equal(scanDay) || plat.CostNanoUSD == nil || *plat.CostNanoUSD != 150 || plat.Unpriced != 0 {
		t.Errorf("platform day 1 = %+v, want 150", plat)
	}
	if !platNext.Day.Equal(next) || platNext.CostNanoUSD == nil || *platNext.CostNanoUSD != 70 || platNext.Unpriced != 0 {
		t.Errorf("platform day 2 = %+v, want 70: the timed-out call is not unpriced", platNext)
	}
	if !platThird.Day.Equal(third) || platThird.CostNanoUSD != nil || platThird.Unpriced != 1 {
		t.Errorf("platform day 3 = %+v, want nil with one unpriced", platThird)
	}

	scanID, err := s.StartScan(ctx, Scan{TeamSlug: "platform", Project: "PROJ", Repo: "a", Branch: "master", CommitID: "c", FilesTotal: 4})
	if err != nil {
		t.Fatal(err)
	}
	_ = s.AdvanceScan(ctx, scanID, "z", 0, 3, 0)
	_, _ = s.ClaimScanDay(ctx, "platform", scanDay)
	_ = s.SetScanDayScan(ctx, "platform", scanDay, scanID)
	_ = s.FinishScanDay(ctx, "platform", scanDay, "done")
	_, _ = s.ClaimScanDay(ctx, "platform", next)
	_ = s.SetScanDayScan(ctx, "platform", next, scanID)
	_ = s.FinishScanDay(ctx, "platform", next, ScanDayReportNoPermission)
	ids := insertFindings(t, s,
		scanFindingFor(scanID, "a", "f1", ScanFindingCritical),
		scanFindingFor(scanID, "a", "f2", ScanFindingNotCritical),
		scanFindingFor(scanID, "a", "f3", ScanFindingDroppedValidation),
		scanFindingFor(scanID, "a", "f4", ScanFindingJudgedDropped),
	)
	prRow, _ := s.InsertScanPR(ctx, ScanPR{TeamSlug: "platform", Project: "PROJ", Repo: "a", Branch: "x", CommitID: "c"})
	_ = s.SetScanPROpen(ctx, prRow, 12)
	_ = s.MarkScanFindingReported(ctx, ids[0], prRow, 1)

	sum, err := s.ScanSummaryByTeam(ctx, time.Now().Add(-time.Hour))
	if err != nil {
		t.Fatal(err)
	}
	p := sum["platform"]
	if p.LastDay == nil || !p.LastDay.Equal(next) || !p.NoPermission || p.Critical != 1 || p.NotCritical != 1 ||
		p.Dropped != 2 || p.CostNanoUSD == nil || *p.CostNanoUSD != 250 || p.Unpriced != 1 {
		t.Errorf("platform summary = %+v", p)
	}
	if m := sum["mobile"]; m.CostNanoUSD != nil || m.Unpriced != 0 || m.LastDay != nil {
		t.Errorf("mobile summary = %+v", m)
	}

	days, err := s.RecentScanDays(ctx, "platform", 10)
	if err != nil {
		t.Fatal(err)
	}
	if len(days) != 2 || !days[0].Day.Equal(next) || !days[1].Day.Equal(scanDay) {
		t.Fatalf("days = %+v, want newest first", days)
	}
	d := days[1]
	if d.Project != "PROJ" || d.Repo != "a" || d.FilesScanned != 3 || d.FilesTotal != 4 || d.Critical != 1 ||
		d.PRID == nil || *d.PRID != 12 {
		t.Errorf("day 1 = %+v", d)
	}
	if days[0].Critical != 0 || days[0].PRID != nil {
		t.Errorf("day 2 = %+v, no findings that day", days[0])
	}

	// Today's fresh claim has no outcome yet: the last finished day's
	// no_permission still shows. Once today finishes, its outcome does.
	noPerm := func() (bool, *time.Time) {
		t.Helper()
		sum, err := s.ScanSummaryByTeam(ctx, time.Now().Add(-time.Hour))
		if err != nil {
			t.Fatal(err)
		}
		return sum["platform"].NoPermission, sum["platform"].LastDay
	}
	_, _ = s.ClaimScanDay(ctx, "platform", third)
	if np, last := noPerm(); !np || last == nil || !last.Equal(third) {
		t.Errorf("claimed today: no permission %v, last day %v", np, last)
	}
	_ = s.FinishScanDay(ctx, "platform", third, "completed")
	if np, _ := noPerm(); np {
		t.Error("no permission after a later day finished completed")
	}
}
