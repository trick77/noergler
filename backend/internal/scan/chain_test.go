package scan

import (
	"context"
	"fmt"
	"io"
	"log/slog"
	"slices"
	"strings"
	"sync"
	"testing"
	"testing/synctest"
	"time"

	"github.com/trick77/noergler/internal/inference"
	"github.com/trick77/noergler/internal/queue"
	"github.com/trick77/noergler/internal/store"
)

// notCritical is a judge answer rating candidates 1..n not critical.
func notCritical(n int) inference.SecurityJudgeResult {
	var vs []inference.JudgeVerdict
	for id := 1; id <= n; id++ {
		vs = append(vs, verdict(id, inference.VerdictNotCritical, "limited_impact"))
	}
	return inference.SecurityJudgeResult{Verdicts: vs}
}

// within waits for ch, the hang guard 30 s.
func within(t *testing.T, ch <-chan struct{}, what string) {
	t.Helper()
	select {
	case <-ch:
	case <-time.After(30 * time.Second):
		t.Fatal(what)
	}
}

// The leftover judge is staged under the pick's own key (ScanKey) on the
// real queue: its post releases that hold, the pick queued after it runs,
// and the chain goes on to the day's end. Staged under the repo's key, the
// pick's ScanKey hold was never released and the chain stalled for good.
func TestRunner_leftoverJudgeOnRealQueue(t *testing.T) {
	h := newHarness(t, oneRepo("a.go", "b.go"))
	h.max = 1
	h.newRunner()
	h.llm.scan = []inference.SecurityScanResult{scanOK(finding("a.go", 1, "a-001"))}
	h.llm.judge = []inference.SecurityJudgeResult{
		{Outcome: inference.OutcomeRateLimited, Err: fmt.Errorf("429")},
		notCritical(1),
	}
	h.pick(day1)
	h.drain()
	if want := []string{"a.go:unjudged"}; !slices.Equal(h.statuses(), want) || h.scan(0).NextPath != "b.go" {
		t.Fatalf("day 1: findings %v, scan %+v", h.statuses(), h.scan(0))
	}

	q := queue.New(nil, 2, 2, slog.New(slog.NewTextHandler(io.Discard, nil)))
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	q.Start(ctx)
	h.async, h.sub = true, q
	h.newRunner()
	finished := make(chan struct{})
	var once sync.Once
	h.st.onFinish = func() { once.Do(func() { close(finished) }) }
	job, ok := h.r.PickJob(testTeamSlug, day2)
	if !ok {
		t.Fatal("runner busy")
	}
	q.SubmitJob(store.ScanKey(testTeamSlug), testTeamSlug, "scan-pick", job)
	within(t, finished, "day 2 never finished: the chain stalled")
	stopped := make(chan struct{})
	go func() { q.Stop(); close(stopped) }()
	within(t, stopped, "queue never drained")

	if len(h.llm.judged) != 2 {
		t.Errorf("judge calls = %d, want the leftover call on day 2", len(h.llm.judged))
	}
	if want := []string{"a.go:not_critical"}; !slices.Equal(h.statuses(), want) {
		t.Errorf("findings = %v", h.statuses())
	}
	if got, want := chunkHeads(h.llm.scanned), []string{"a.go", "b.go"}; !slices.Equal(got, want) {
		t.Errorf("chunks = %v, want %v", got, want)
	}
	if h.outcome(day2) != DayCompleted || h.scan(0).Status != store.ScanCompleted {
		t.Errorf("day 2 = %q, scan %+v", h.outcome(day2), h.scan(0))
	}
	if h.r.Busy(day2) || h.r.Busy(day3) {
		t.Error("runner still busy after the chain ended")
	}
}

// A repo whose reads fail transiently (5xx, timeout) is passed over for
// this pick and the next one scanned; with only such repos left, the day
// ends scan_failed, so the tick does not retry them all day.
func TestRunner_pickPassesOverTransientFailure(t *testing.T) {
	for _, tc := range []struct {
		name    string
		breakIt func(h *harness)
	}{
		{"branch head", func(h *harness) { h.bb.errs = map[string][]error{"BranchHead": {status(502)}} }},
		{"file list", func(h *harness) { h.bb.repos["aaa"].listErr = status(503) }},
	} {
		t.Run(tc.name, func(t *testing.T) {
			h := newHarness(t, twoRepos())
			tc.breakIt(h)
			h.pick(day1)
			h.drain()
			if len(h.st.scans) != 1 || h.scan(0).Repo != "zzz" || h.scan(0).Status != store.ScanCompleted {
				t.Fatalf("scans = %d, first %+v", len(h.st.scans), h.scan(0))
			}
			if h.outcome(day1) != DayCompleted {
				t.Errorf("outcome = %q", h.outcome(day1))
			}
		})
	}

	t.Run("nothing else left", func(t *testing.T) {
		h := newHarness(t, oneRepo("a.go"))
		h.bb.repos["app"].listErr = status(500)
		h.pick(day1)
		h.drain()
		if len(h.st.scans) != 0 || h.outcome(day1) != DayScanFailed {
			t.Fatalf("scans %d, outcome %q", len(h.st.scans), h.outcome(day1))
		}
		calls := h.bbCalls
		h.pick(day1) // a later tick the same day
		h.drain()
		if h.bbCalls != calls {
			t.Errorf("the finished day read Bitbucket again: %d calls", h.bbCalls-calls)
		}
		h.bb.repos["app"].listErr = nil
		h.pick(day2)
		h.drain()
		if len(h.st.scans) != 1 || h.outcome(day2) != DayCompleted {
			t.Errorf("day 2: scans %d, outcome %q", len(h.st.scans), h.outcome(day2))
		}
	})
}

// A slow repo: the listing and the reads have a deadline each, and a read
// deadline reached after a file was read cuts the chunk short there, no
// failure counted. With one deadline for both, the listing ate the reads'
// time and the repo could never be scanned.
func TestRunner_slowReadsCutTheChunk(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		h := newHarness(t, oneRepo("a.go", "b.go", "c.go", "d.go"))
		h.chunk = 10_000 // all four files fit one chunk
		h.newRunner()
		h.bb.listDelay = 50 * time.Second
		h.bb.readDelay = 25 * time.Second
		h.pick(day1)
		h.drain()
		if got, want := chunkHeads(h.llm.scanned), []string{"a.go,b.go", "c.go,d.go"}; !slices.Equal(got, want) {
			t.Errorf("chunks = %v, want %v", got, want)
		}
		sc := h.scan(0)
		if sc.Status != store.ScanCompleted || sc.FilesScanned != 4 || sc.FailedAttempts != 0 || h.outcome(day1) != DayCompleted {
			t.Errorf("scan = %+v, day %q", sc, h.outcome(day1))
		}
	})
}

// A read deadline reached before any file was read counts as a failed
// attempt: a hopeless repo is still given up after three.
func TestRunner_readDeadlineWithNothingReadCounts(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		h := newHarness(t, oneRepo("a.go"))
		h.bb.readDelay = 2 * stageTimeout
		h.pick(day1)
		h.drain()
		if sc := h.scan(0); sc.Status != store.ScanRunning || sc.FailedAttempts != 1 || h.outcome(day1) != DayScanFailed {
			t.Fatalf("scan = %+v, day %q", sc, h.outcome(day1))
		}
		h.pick(day2)
		h.drain()
		h.pick(day3)
		h.drain()
		if sc := h.scan(0); sc.Status != store.ScanAbandoned || sc.EndReason == nil || *sc.EndReason != EndReadFailed {
			t.Errorf("scan after three = %+v", sc)
		}
		if len(h.llm.scanned) != 0 {
			t.Errorf("scan calls = %d", len(h.llm.scanned))
		}
	})
}

// The day ends with its completed scan: shutdown after the last chunk's
// scan call left its candidates for the pick; after the restart the pick
// judges them and finishes the day, no second repo starts.
func TestRunner_completedScanEndsTheDay(t *testing.T) {
	repos := oneRepo("a.go")
	repos["zzz"] = &fakeRepo{branch: "main", commit: "z1", files: map[string]string{"z.go": lines("z", 3)}}
	h := newHarness(t, repos)
	h.llm.scanFunc = func(string) inference.SecurityScanResult {
		h.stopping = true
		return scanOK(finding("a.go", 1, "a-001"))
	}
	h.llm.judge = []inference.SecurityJudgeResult{notCritical(1)}
	h.pick(day1)
	h.drain()
	if h.scan(0).Status != store.ScanCompleted || h.outcome(day1) != "" || len(h.llm.judged) != 0 {
		t.Fatalf("before restart: scan %+v, day %q, judged %d", h.scan(0), h.outcome(day1), len(h.llm.judged))
	}

	h.stopping = false
	h.llm.scanFunc = nil
	h.newRunner()
	h.pick(day1)
	h.drain()
	if len(h.llm.judged) != 1 || !slices.Equal(h.statuses(), []string{"a.go:not_critical"}) {
		t.Errorf("judged %d, findings %v", len(h.llm.judged), h.statuses())
	}
	if len(h.st.scans) != 1 || len(h.llm.scanned) != 1 {
		t.Errorf("a second repo started the same day: %d scans, %d scan calls", len(h.st.scans), len(h.llm.scanned))
	}
	if h.outcome(day1) != DayCompleted {
		t.Errorf("day = %q", h.outcome(day1))
	}
}

// Unjudged rows of every scan of the last week are judged, the oldest scan
// first, one scan and one call per day: 25 candidate files over two scans
// drain over three days. A store error at the day's first pick burns no
// attempt: the pick after it (here: after the running scan of a gone repo
// was abandoned) judges.
func TestRunner_leftoversAcrossScans(t *testing.T) {
	files := map[string]string{}
	for i := 1; i <= 25; i++ {
		files[fmt.Sprintf("f%02d.go", i)] = lines(fmt.Sprintf("f%02d", i), 10)
	}
	h := newHarness(t, map[string]*fakeRepo{"app": {branch: "main", commit: "c1", files: files}})
	h.max = 0 // no scan call: only the leftover judge calls run
	h.newRunner()
	first, second := h.addScan("app", "c1"), h.addScan("app", "c1")
	for i := 1; i <= 25; i++ {
		id := first
		if i > 15 {
			id = second
		}
		h.st.findings = append(h.st.findings, &store.ScanFinding{
			ID: int64(len(h.st.findings) + 1), ScanID: id, TeamSlug: testTeamSlug, Project: "P", Repo: "app",
			Day: day1, File: fmt.Sprintf("f%02d.go", i), Line: 2, EndLine: 2, Category: "injection",
			Headline: "h", Explanation: "e", Attack: "a", Evidence: []string{fmt.Sprintf("f%02d-002", i)},
			Fingerprint: fmt.Sprintf("fp%02d", i), Status: store.ScanFindingUnjudged,
		})
	}
	gone := h.addScan("gone", "g1")
	h.st.scans[gone-1].Status = store.ScanRunning
	h.llm.judge = []inference.SecurityJudgeResult{notCritical(10), notCritical(5), notCritical(10)}

	unjudged := func(scanID int64) int {
		n := 0
		for _, f := range h.st.findings {
			if f.ScanID == scanID && f.Status == store.ScanFindingUnjudged {
				n++
			}
		}
		return n
	}
	h.st.failUnjudged = true
	for i, d := range []struct {
		day           time.Time
		first, second int
	}{{day2, 5, 10}, {day3, 0, 10}, {day4, 0, 0}} {
		h.pick(d.day)
		h.drain()
		if len(h.llm.judged) != i+1 {
			t.Fatalf("%s: judge calls = %d, want %d", d.day.Format(time.DateOnly), len(h.llm.judged), i+1)
		}
		if got := [2]int{unjudged(first), unjudged(second)}; got != [2]int{d.first, d.second} {
			t.Fatalf("%s: unjudged per scan = %v, want [%d %d]", d.day.Format(time.DateOnly), got, d.first, d.second)
		}
		if h.outcome(d.day) == "" {
			t.Errorf("%s: day not finished", d.day.Format(time.DateOnly))
		}
	}
	if p := h.llm.judged[1]; !strings.Contains(p, "f11-002") || strings.Contains(p, "f16-002") {
		t.Error("day 3's call is not the first scan's rest")
	}
}

// No permission at the day's pick: the day ends report_no_permission even
// when its closing report fails for another reason.
func TestRunner_noPermissionAtPickStays(t *testing.T) {
	h := newHarness(t, reportRepos())
	h.addCritical(h.addScan("app", "c1"), "a.go", 2, 2, "fp1")
	h.bb.errs = map[string][]error{"CreateBranch": {status(403), status(500)}}
	h.pick(day1)
	h.drain()
	if len(h.llm.scanned) == 0 {
		t.Fatal("no scan after the report's no permission")
	}
	if h.outcome(day1) != store.ScanDayReportNoPermission {
		t.Errorf("day = %q, want %q", h.outcome(day1), store.ScanDayReportNoPermission)
	}
}
