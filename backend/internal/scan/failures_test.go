package scan

import (
	"context"
	"fmt"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/trick77/noergler/internal/inference"
	"github.com/trick77/noergler/internal/store"
)

var (
	day3 = date(2026, 12, 3)
	day4 = date(2026, 12, 4)
)

func scanTimedOut() inference.SecurityScanResult {
	return inference.SecurityScanResult{Outcome: inference.OutcomeTimedOut, Err: context.DeadlineExceeded}
}

// twoRepos is aaa (a.go, b.go, c.go: picked first) and zzz (z.go).
func twoRepos() map[string]*fakeRepo {
	repos := oneRepo("a.go", "b.go", "c.go")
	repos["aaa"] = repos["app"]
	delete(repos, "app")
	repos["zzz"] = &fakeRepo{branch: "main", commit: "z1", files: map[string]string{"z.go": lines("z", 3)}}
	return repos
}

// A 401/403 on a repo read in the pick passes the repo over for the day;
// the next one is scanned.
func TestRunner_pickSkipsUnreadableRepo(t *testing.T) {
	for _, tc := range []struct {
		name    string
		breakIt func(h *harness)
	}{
		{"branch head", func(h *harness) { h.bb.errs = map[string][]error{"BranchHead": {status(403)}} }},
		{"file list", func(h *harness) { h.bb.repos["aaa"].listErr = status(401) }},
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
}

// A transient repo read failure in prepare ends the day scan_failed (the
// tick does not retry it all day) and counts; the third in a row gives the
// repo up and the next repo is scanned the same day.
func TestRunner_readFailsThreeTimes(t *testing.T) {
	h := newHarness(t, twoRepos())
	h.pick(day1)
	h.runOne() // aaa's first chunk
	h.bb.repos["aaa"].listErr = status(500)
	h.drain()
	if h.outcome(day1) != DayScanFailed {
		t.Fatalf("day 1 = %q", h.outcome(day1))
	}
	if sc := h.scan(0); sc.Status != store.ScanRunning || sc.FailedAttempts != 1 || sc.NextPath != "b.go" {
		t.Fatalf("scan = %+v", sc)
	}
	calls := len(h.llm.scanned)
	h.pick(day1) // a later tick the same day
	h.drain()
	if len(h.llm.scanned) != calls || h.scan(0).FailedAttempts != 1 {
		t.Fatalf("retried the same day: calls %d, attempts %d", len(h.llm.scanned)-calls, h.scan(0).FailedAttempts)
	}

	h.pick(day2)
	h.drain()
	if h.outcome(day2) != DayScanFailed || h.scan(0).FailedAttempts != 2 || h.scan(0).Status != store.ScanRunning {
		t.Fatalf("day 2 = %q, scan %+v", h.outcome(day2), h.scan(0))
	}

	h.pick(day3)
	h.drain()
	first := h.scan(0)
	if first.Status != store.ScanAbandoned || first.EndReason == nil || *first.EndReason != EndReadFailed {
		t.Fatalf("aaa = %+v", first)
	}
	if len(h.st.scans) != 2 || h.scan(1).Repo != "zzz" || h.scan(1).Status != store.ScanCompleted {
		t.Fatalf("zzz not scanned on day 3: %d scans", len(h.st.scans))
	}
	if h.outcome(day3) != DayCompleted {
		t.Errorf("day 3 = %q", h.outcome(day3))
	}
}

// A good read between failures resets the count.
func TestRunner_readFailureCountResets(t *testing.T) {
	h := newHarness(t, twoRepos())
	h.pick(day1)
	h.runOne()
	h.bb.repos["aaa"].listErr = status(502)
	h.drain() // 1
	h.pick(day2)
	h.drain() // 2
	h.bb.repos["aaa"].listErr = nil
	h.pick(day3) // queues b.go's chunk
	h.runOne()   // b.go: read and scanned, the count reset
	if sc := h.scan(0); sc.FailedAttempts != 0 || sc.NextPath != "c.go" {
		t.Fatalf("scan after a good chunk = %+v", sc)
	}
	h.bb.repos["aaa"].listErr = status(502)
	h.drain()
	if sc := h.scan(0); sc.Status != store.ScanRunning || sc.FailedAttempts != 1 {
		t.Errorf("scan = %+v, want running with 1 failure", sc)
	}
}

// A chunk whose scan call fails three times in a row is passed: its files
// are counted skipped, the cursor moves on, the day still ends
// scan_failed. The next day goes on behind it.
func TestRunner_scanFailsThreeTimesPassesChunk(t *testing.T) {
	h := newHarness(t, oneRepo("a.go", "b.go"))
	h.llm.scan = []inference.SecurityScanResult{scanTimedOut(), scanTimedOut(), scanTimedOut()}
	for i, d := range []struct {
		day      time.Time
		attempts int
	}{{day1, 1}, {day2, 2}} {
		h.pick(d.day)
		h.drain()
		if sc := h.scan(0); h.outcome(d.day) != DayScanFailed || sc.FailedAttempts != d.attempts || sc.NextPath != "" {
			t.Fatalf("day %d: outcome %q, scan %+v", i+1, h.outcome(d.day), sc)
		}
	}
	h.pick(day3)
	h.drain()
	sc := h.scan(0)
	if h.outcome(day3) != DayScanFailed || sc.NextPath != "b.go" || sc.FilesSkipped != 1 || sc.FilesScanned != 0 ||
		sc.FailedAttempts != 0 || sc.Status != store.ScanRunning {
		t.Fatalf("day 3: outcome %q, scan %+v", h.outcome(day3), sc)
	}
	h.pick(day4)
	h.drain()
	if got, want := chunkHeads(h.llm.scanned), []string{"a.go", "a.go", "a.go", "b.go"}; !slices.Equal(got, want) {
		t.Errorf("chunks = %v, want %v", got, want)
	}
	if sc := h.scan(0); sc.Status != store.ScanCompleted || sc.FilesScanned != 1 || sc.FilesSkipped != 1 {
		t.Errorf("scan = %+v", sc)
	}
}

// A good chunk resets the scan call's failure count.
func TestRunner_scanFailureCountResets(t *testing.T) {
	h := newHarness(t, oneRepo("a.go", "b.go", "c.go"))
	h.llm.scan = []inference.SecurityScanResult{scanTimedOut(), scanTimedOut(), scanOK(), scanTimedOut()}
	for _, d := range []time.Time{day1, day2, day3} {
		h.pick(d)
		h.drain()
	}
	sc := h.scan(0)
	if sc.FailedAttempts != 1 || sc.NextPath != "b.go" || sc.FilesSkipped != 0 || sc.FilesScanned != 1 {
		t.Errorf("scan = %+v, want b.go with 1 failure", sc)
	}
}

// A gutter worth more than the code (one-character lines) does not push a
// chunk filled to the budget over the ceiling: the call is made.
func TestRunner_gutterFitsCeiling(t *testing.T) {
	repos := map[string]*fakeRepo{"app": {branch: "main", commit: "c1", files: map[string]string{
		"x.go": strings.Repeat("x\n", 2000),
	}}}
	h := newHarness(t, repos)
	h.chunk = 0 // the ceiling alone bounds the chunk
	h.llm.ceiling = 3000
	h.newRunner()
	h.pick(day1)
	h.drain()
	if len(h.llm.scanned) < 2 {
		t.Fatalf("scan calls = %d, want the file in several windows", len(h.llm.scanned))
	}
	for i, p := range h.llm.scanned {
		if len(p) > h.llm.ceiling {
			t.Errorf("prompt %d: %d tokens over the ceiling %d", i, len(p), h.llm.ceiling)
		}
		if i == 0 && len(p) < h.llm.ceiling-scanSlack-100 {
			t.Errorf("first chunk %d tokens: not filled to the budget", len(p))
		}
	}
	if sc := h.scan(0); sc.Status != store.ScanCompleted || sc.FilesSkipped != 0 || sc.FilesScanned != 1 {
		t.Errorf("scan = %+v", sc)
	}
}

// A judge call that failed leaves its rows unjudged; the next day's pick
// judges them in one call before the next chunk, and a critical verdict is
// reported that day. A second failure does not loop.
func TestRunner_leftoverJudge(t *testing.T) {
	setup := func(t *testing.T) *harness {
		h := newHarness(t, oneRepo("a.go", "b.go"))
		h.max = 1
		h.newRunner()
		h.llm.scan = []inference.SecurityScanResult{scanOK(
			finding("a.go", 1, "a-001"), finding("a.go", 2, "a-002"), finding("a.go", 3, "a-003"))}
		h.llm.judge = []inference.SecurityJudgeResult{{Outcome: inference.OutcomeRateLimited, Err: fmt.Errorf("429")}}
		h.pick(day1)
		h.drain()
		if want := []string{"a.go:unjudged", "a.go:unjudged", "a.go:unjudged"}; !slices.Equal(h.statuses(), want) {
			t.Fatalf("day 1 findings = %v", h.statuses())
		}
		return h
	}

	t.Run("judged next day", func(t *testing.T) {
		h := setup(t)
		h.llm.judge = append(h.llm.judge, inference.SecurityJudgeResult{Verdicts: []inference.JudgeVerdict{
			verdict(1, inference.VerdictCritical, "critical", "a-001"),
			verdict(2, inference.VerdictNotCritical, "limited_impact"),
			verdict(3, inference.VerdictDropped, "test_or_example"),
		}})
		judgedBefore := -1
		h.llm.scanFunc = func(string) inference.SecurityScanResult {
			judgedBefore = len(h.llm.judged)
			return scanOK()
		}
		h.pick(day2)
		h.drain()
		if len(h.llm.judged) != 2 || judgedBefore != 2 {
			t.Fatalf("judge calls = %d (%d before day 2's chunk), want the leftover call before it", len(h.llm.judged), judgedBefore)
		}
		if p := h.llm.judged[1]; !strings.Contains(p, "a-001") || !strings.Contains(p, "## File: a.go") {
			t.Error("leftover judge prompt lacks the file")
		}
		if want := []string{"a.go:critical", "a.go:not_critical", "a.go:judged_dropped"}; !slices.Equal(h.statuses(), want) {
			t.Fatalf("findings = %v, want %v", h.statuses(), want)
		}
		if h.st.findings[0].ReportedAt == nil {
			t.Error("critical finding not reported on day 2")
		}
		if c := h.st.calls[2]; c.Kind != store.ScanCallJudge || !c.Day.Equal(day2) || c.ScanID != 1 {
			t.Errorf("leftover call row = %+v", c)
		}
		if h.outcome(day2) != DayCompleted {
			t.Errorf("day 2 = %q", h.outcome(day2))
		}
	})

	t.Run("fails again, no loop", func(t *testing.T) {
		h := setup(t)
		h.llm.judge = append(h.llm.judge, inference.SecurityJudgeResult{Outcome: inference.OutcomeRateLimited, Err: fmt.Errorf("429")})
		h.pick(day2)
		h.drain()
		if len(h.llm.judged) != 2 {
			t.Fatalf("judge calls = %d, want one leftover call on day 2", len(h.llm.judged))
		}
		if len(h.llm.scanned) != 2 || h.outcome(day2) != DayCompleted {
			t.Errorf("day 2: scans %d, outcome %q", len(h.llm.scanned), h.outcome(day2))
		}
		if want := []string{"a.go:unjudged", "a.go:unjudged", "a.go:unjudged"}; !slices.Equal(h.statuses(), want) {
			t.Errorf("findings = %v", h.statuses())
		}
		// A later pick the same day does not try again.
		h.pick(day2)
		h.drain()
		if len(h.llm.judged) != 2 {
			t.Errorf("judge calls = %d after another pick the same day", len(h.llm.judged))
		}
	})

	t.Run("older than a week", func(t *testing.T) {
		h := setup(t)
		h.pick(date(2026, 12, 9))
		h.drain()
		if len(h.llm.judged) != 1 {
			t.Errorf("judge calls = %d, want none for rows 8 days old", len(h.llm.judged)-1)
		}
	})

	t.Run("commit gone", func(t *testing.T) {
		h := setup(t)
		h.bb.repos["app"].commit, h.bb.repos["app"].commits = "c2", map[string]bool{"c2": true}
		h.pick(day2)
		h.drain()
		if len(h.llm.judged) != 1 {
			t.Errorf("judge calls = %d, want none", len(h.llm.judged)-1)
		}
		if want := []string{"a.go:unjudged", "a.go:unjudged", "a.go:unjudged"}; !slices.Equal(h.statuses(), want) {
			t.Errorf("findings = %v", h.statuses())
		}
	})
}

// Shutdown between the scan call and the judge stages no judge call; the
// rows stay unjudged and the pick after the restart judges them.
func TestRunner_stoppingLeavesCandidatesForThePick(t *testing.T) {
	h := newHarness(t, oneRepo("a.go", "b.go"))
	h.llm.scanFunc = func(string) inference.SecurityScanResult {
		h.stopping = true
		return scanOK(finding("a.go", 1, "a-001"))
	}
	h.llm.judge = []inference.SecurityJudgeResult{{Verdicts: []inference.JudgeVerdict{
		verdict(1, inference.VerdictNotCritical, "limited_impact")}}}
	h.pick(day1)
	h.drain()
	if len(h.llm.judged) != 0 || len(h.sched.stages) != 1 {
		t.Fatalf("judge calls %d, stages %d: staged during shutdown", len(h.llm.judged), len(h.sched.stages))
	}
	if want := []string{"a.go:unjudged"}; !slices.Equal(h.statuses(), want) {
		t.Fatalf("findings = %v", h.statuses())
	}

	h.stopping = false
	h.llm.scanFunc = nil
	h.newRunner()
	h.pick(day1)
	h.drain()
	if len(h.llm.judged) != 1 {
		t.Fatalf("judge calls after restart = %d", len(h.llm.judged))
	}
	if want := []string{"a.go:not_critical"}; !slices.Equal(h.statuses(), want) {
		t.Errorf("findings = %v", h.statuses())
	}
	if got, want := chunkHeads(h.llm.scanned), []string{"a.go", "b.go"}; !slices.Equal(got, want) || h.outcome(day1) != DayCompleted {
		t.Errorf("chunks = %v, outcome %q", got, h.outcome(day1))
	}
}

// A blocked own account: the pick claims nothing and calls Bitbucket for
// nothing; unblocked the same day, the next pick runs.
func TestRunner_blockedNoClaim(t *testing.T) {
	h := newHarness(t, oneRepo("a.go"))
	h.team.blocked = true
	h.pick(day1)
	if h.team.blockedAsked != 1 {
		t.Errorf("blocked asked %d times", h.team.blockedAsked)
	}
	if _, ok, _ := h.st.GetScanDay(context.Background(), testTeamSlug, day1); ok || h.bbCalls != 0 || len(h.q.jobs) != 0 {
		t.Fatalf("blocked pick: day claimed %v, Bitbucket calls %d, jobs %d", ok, h.bbCalls, len(h.q.jobs))
	}
	h.team.blocked = false
	h.pick(day1)
	h.drain()
	if h.outcome(day1) != DayCompleted || len(h.llm.scanned) != 1 {
		t.Errorf("outcome %q, calls %d", h.outcome(day1), len(h.llm.scanned))
	}
}
