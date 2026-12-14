package scan

import (
	"context"
	"fmt"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/trick77/noergler/internal/store"
)

var (
	branch1 = BranchPrefix + "2026-12-01"
	branch2 = BranchPrefix + "2026-12-02"
)

const markerNew = `EditFile noergler/security-scan-2026-12-01 .noergler/security-scan.md source=""`

// reportRepos is repo "app" (id 7, a.go of 30 lines) whose default
// reviewers include the bot under another case.
func reportRepos() map[string]*fakeRepo {
	return map[string]*fakeRepo{"app": {
		id: 7, branch: "main", commit: "c1",
		files:     map[string]string{"a.go": lines("a", 30)},
		reviewers: []string{"alice", "Noergler-Bot", "bob"},
	}}
}

func (h *harness) addScan(repo, commit string) int64 {
	id := int64(len(h.st.scans) + 1)
	h.st.scans = append(h.st.scans, &store.Scan{ID: id, TeamSlug: testTeamSlug, Project: "P", Repo: repo,
		Branch: "main", CommitID: commit, Status: store.ScanCompleted})
	return id
}

func (h *harness) addCritical(scanID int64, file string, line, end int, fp string) *store.ScanFinding {
	sc := h.st.scans[scanID-1]
	f := &store.ScanFinding{
		ID: int64(len(h.st.findings) + 1), ScanID: scanID, TeamSlug: testTeamSlug, Project: sc.Project, Repo: sc.Repo,
		Day: day1, File: file, Line: line, EndLine: end, Category: "injection",
		Headline: "Headline " + fp, Explanation: "Explanation " + fp, Attack: "Attack " + fp,
		Fingerprint: fp, Status: store.ScanFindingCritical,
	}
	h.st.findings = append(h.st.findings, f)
	return f
}

// report runs the report with a fresh event log.
func (h *harness) report(day time.Time) string {
	h.events = nil
	return h.r.reportPending(context.Background(), testTeamSlug, day)
}

// until is the events before the first one equal to stop (all of them
// when none is).
func until(events []string, stop string) []string {
	if i := slices.Index(events, stop); i >= 0 {
		return events[:i]
	}
	return events
}

func (h *harness) stamped() []int64 {
	var out []int64
	for _, f := range h.st.findings {
		if f.ReportedAt != nil {
			out = append(out, f.ID)
		}
	}
	return out
}

func (h *harness) comments() []string {
	var out []string
	for _, r := range h.bb.repos {
		for _, p := range r.prs {
			out = append(out, p.comments...)
		}
	}
	return out
}

func eq(t *testing.T, what string, got, want []string) {
	t.Helper()
	if !slices.Equal(got, want) {
		t.Errorf("%s:\n got %q\nwant %q", what, got, want)
	}
}

func TestReport_nothingReportable(t *testing.T) {
	h := newHarness(t, reportRepos())
	f := h.addCritical(h.addScan("app", "c1"), "a.go", 2, 2, "fp1")
	f.Status = store.ScanFindingNotCritical
	if o := h.report(day1); o != "" {
		t.Errorf("outcome = %q", o)
	}
	if h.bbCalls != 0 || len(h.events) != 0 {
		t.Errorf("Bitbucket calls = %d, events %q", h.bbCalls, h.events)
	}
}

func TestReport_freshRepo(t *testing.T) {
	h := newHarness(t, reportRepos())
	sc := h.addScan("app", "c1")
	h.addCritical(sc, "a.go", 2, 2, "fp1")
	h.addCritical(sc, "a.go", 5, 7, "fp2")
	if o := h.report(day1); o != "" {
		t.Fatalf("outcome = %q", o)
	}
	eq(t, "calls", h.events, []string{
		"InsertScanPR " + branch1 + "@c1",
		"BranchHead " + branch1,
		"CreateBranch " + branch1 + "@c1",
		"FetchFileContent .noergler/security-scan.md@c1",
		markerNew,
		"PRByBranch " + branch1,
		"RepoInfo app",
		"DefaultReviewers 7 " + branch1 + "->main",
		"CreatePR " + branch1 + "->main reviewers=alice,bob",
		"SetScanPROpen 1 #1",
		"FetchFileContent a.go@c1",
		"PostPRComment #1",
		"Mark 1",
		"PostPRComment #1",
		"Mark 2",
	})
	if p := h.st.prs[0]; p.State != store.ScanPROpen || p.PRID == nil || *p.PRID != 1 {
		t.Errorf("scan PR row = %+v", p)
	}
	for i, f := range h.st.findings {
		if f.ReportedAt == nil || *f.ScanPRID != 1 || *f.CommentID != int64(i+1) {
			t.Errorf("finding %d stamp = %v %v %v", f.ID, f.ReportedAt, f.ScanPRID, f.CommentID)
		}
	}
	pr := h.bb.repos["app"].prs[0]
	if pr.title != "Security scan findings 2026-12-01" || !strings.Contains(pr.desc, "do not merge") {
		t.Errorf("PR = %+v", pr)
	}
	c := pr.comments[1]
	if !strings.Contains(c, "**Headline fp2**") || !strings.Contains(c, "lines 5-7") ||
		!strings.Contains(c, "browse/a.go?at=c1#5") || !strings.Contains(c, "a-005\na-006\na-007\n```") {
		t.Errorf("comment = %s", c)
	}

	// Reported: nothing left, no call.
	if o := h.report(day1); o != "" || len(h.events) != 0 {
		t.Errorf("second report: %q, calls %q", o, h.events)
	}
}

func TestReport_markerExists(t *testing.T) {
	repos := reportRepos()
	repos["app"].files[markerPath] = "# old\n"
	h := newHarness(t, repos)
	h.addCritical(h.addScan("app", "c1"), "a.go", 2, 2, "fp1")
	h.report(day1)
	want := "EditFile " + branch1 + " .noergler/security-scan.md source=\"c1\""
	if !slices.Contains(h.events, want) {
		t.Errorf("calls %q, want %q", h.events, want)
	}
}

func TestReport_openPR(t *testing.T) {
	setup := func(t *testing.T) *harness {
		h := newHarness(t, reportRepos())
		sc := h.addScan("app", "c1")
		h.addCritical(sc, "a.go", 2, 2, "fp1")
		if o := h.report(day1); o != "" {
			t.Fatalf("first report: %q", o)
		}
		h.addCritical(sc, "a.go", 9, 9, "fp3")
		return h
	}

	t.Run("reused", func(t *testing.T) {
		h := setup(t)
		if o := h.report(day2); o != "" {
			t.Fatalf("outcome = %q", o)
		}
		eq(t, "calls", h.events, []string{"PRState #1", "FetchFileContent a.go@c1", "PostPRComment #1", "Mark 2"})
	})

	t.Run("declined", func(t *testing.T) {
		h := setup(t)
		h.bb.repos["app"].prs[0].state = "DECLINED"
		if o := h.report(day2); o != "" {
			t.Fatalf("outcome = %q", o)
		}
		eq(t, "calls", until(h.events, "FetchFileContent a.go@c1"), []string{
			"PRState #1",
			"CloseScanPR #1 declined",
			"DeleteBranch " + branch1,
			"InsertScanPR " + branch2 + "@c1",
			"BranchHead " + branch2,
			"CreateBranch " + branch2 + "@c1",
			"FetchFileContent .noergler/security-scan.md@c1",
			`EditFile ` + branch2 + ` .noergler/security-scan.md source=""`,
			"PRByBranch " + branch2,
			"RepoInfo app",
			"DefaultReviewers 7 " + branch2 + "->main",
			"CreatePR " + branch2 + "->main reviewers=alice,bob",
			"SetScanPROpen 2 #2",
		})
		if h.st.prs[0].State != store.ScanPRDeclined || h.st.prs[1].State != store.ScanPROpen {
			t.Errorf("rows = %+v, %+v", h.st.prs[0], h.st.prs[1])
		}
		if f := h.st.findings[1]; f.ScanPRID == nil || *f.ScanPRID != 2 {
			t.Errorf("new finding in row %v, want 2", f.ScanPRID)
		}
	})

	t.Run("deleted", func(t *testing.T) {
		h := setup(t)
		h.bb.errs = map[string][]error{"PRState": {status(404)}}
		if o := h.report(day2); o != "" {
			t.Fatalf("outcome = %q", o)
		}
		if h.st.prs[0].State != store.ScanPRDeleted || h.st.prs[1].State != store.ScanPROpen {
			t.Errorf("rows = %+v, %+v", h.st.prs[0], h.st.prs[1])
		}
		if slices.ContainsFunc(h.events, func(e string) bool { return strings.HasPrefix(e, "DeleteBranch") }) {
			t.Errorf("branch of a deleted PR deleted: %q", h.events)
		}
		if !slices.Contains(h.events, "CreatePR "+branch2+"->main reviewers=alice,bob") {
			t.Errorf("no new PR: %q", h.events)
		}
	})
}

func TestReport_resume(t *testing.T) {
	tests := []struct {
		name  string
		head  string // the branch's head; "" = no branch
		pr    bool   // an open PR from the branch exists
		calls []string
	}{
		{"row only", "", false, []string{
			"BranchHead " + branch1, "CreateBranch " + branch1 + "@c1",
			"FetchFileContent .noergler/security-scan.md@c1", markerNew,
			"PRByBranch " + branch1, "RepoInfo app", "DefaultReviewers 7 " + branch1 + "->main",
			"CreatePR " + branch1 + "->main reviewers=alice,bob", "SetScanPROpen 1 #1",
		}},
		{"branch only", "c1", false, []string{
			"BranchHead " + branch1,
			"FetchFileContent .noergler/security-scan.md@c1", markerNew,
			"PRByBranch " + branch1, "RepoInfo app", "DefaultReviewers 7 " + branch1 + "->main",
			"CreatePR " + branch1 + "->main reviewers=alice,bob", "SetScanPROpen 1 #1",
		}},
		{"branch and marker", "m9", false, []string{
			"BranchHead " + branch1,
			"PRByBranch " + branch1, "RepoInfo app", "DefaultReviewers 7 " + branch1 + "->main",
			"CreatePR " + branch1 + "->main reviewers=alice,bob", "SetScanPROpen 1 #1",
		}},
		{"branch, marker and PR", "m9", true, []string{
			"BranchHead " + branch1, "PRByBranch " + branch1, "SetScanPROpen 1 #1",
		}},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			h := newHarness(t, reportRepos())
			sc := h.addScan("app", "c1")
			done := h.addCritical(sc, "a.go", 2, 2, "fp1")
			h.addCritical(sc, "a.go", 4, 4, "fp2")
			h.st.prs = []*store.ScanPR{{ID: 1, TeamSlug: testTeamSlug, Project: "P", Repo: "app",
				Branch: branch1, CommitID: "c1", State: store.ScanPROpening}}
			repo := h.bb.repos["app"]
			if tc.head != "" {
				repo.refs = map[string]string{branch1: tc.head}
			}
			if tc.pr {
				repo.prs = []*fakePR{{from: branch1, to: "main", state: "OPEN", comments: []string{"fp1's"}}}
				// fp1 was posted and stamped before the crash.
				rowID, cid, at := int64(1), int64(1), h.st.tick()
				done.ScanPRID, done.CommentID, done.ReportedAt = &rowID, &cid, &at
			}
			// The same day: a row from an earlier day whose branch was
			// never made moves to that day's (TestReport_openingRowRefreshed).
			if o := h.report(day1); o != "" {
				t.Fatalf("outcome = %q", o)
			}
			eq(t, "calls", until(h.events, "FetchFileContent a.go@c1"), tc.calls)
			if len(h.st.prs) != 1 || h.st.prs[0].State != store.ScanPROpen {
				t.Errorf("rows = %d, first %+v", len(h.st.prs), h.st.prs[0])
			}
			// With the PR: fp1's comment from before the crash and fp2's.
			if got := len(h.comments()); got != 2 {
				t.Errorf("comments = %d, want 2", got)
			}
			if got := h.stamped(); !slices.Equal(got, []int64{1, 2}) {
				t.Errorf("stamped = %v", got)
			}
		})
	}
}

func TestReport_reviewerRefused(t *testing.T) {
	h := newHarness(t, reportRepos())
	h.addCritical(h.addScan("app", "c1"), "a.go", 2, 2, "fp1")
	h.bb.errs = map[string][]error{"CreatePR": {status(400)}}
	if o := h.report(day1); o != "" {
		t.Fatalf("outcome = %q", o)
	}
	var creates []string
	for _, e := range h.events {
		if strings.HasPrefix(e, "CreatePR") {
			creates = append(creates, e)
		}
	}
	eq(t, "creates", creates, []string{
		"CreatePR " + branch1 + "->main reviewers=alice,bob",
		"CreatePR " + branch1 + "->main reviewers=",
	})
	if got := h.stamped(); !slices.Equal(got, []int64{1}) {
		t.Errorf("stamped = %v", got)
	}
}

func TestReport_reviewersUnreadable(t *testing.T) {
	h := newHarness(t, reportRepos())
	h.addCritical(h.addScan("app", "c1"), "a.go", 2, 2, "fp1")
	h.bb.errs = map[string][]error{"DefaultReviewers": {status(500)}}
	if o := h.report(day1); o != "" {
		t.Fatalf("outcome = %q", o)
	}
	if !slices.Contains(h.events, "CreatePR "+branch1+"->main reviewers=") {
		t.Errorf("calls %q", h.events)
	}
}

func TestReport_noPermission(t *testing.T) {
	tests := []struct {
		method  string
		errs    []error
		stamped []int64 // after the refused call
	}{
		{"CreateBranch", []error{status(403)}, nil},
		{"EditFile", []error{status(403)}, nil},
		{"CreatePR", []error{status(403)}, nil},
		{"PostPRComment", []error{nil, status(401)}, []int64{1}},
	}
	for _, tc := range tests {
		t.Run(tc.method, func(t *testing.T) {
			h := newHarness(t, reportRepos())
			sc := h.addScan("app", "c1")
			h.addCritical(sc, "a.go", 2, 2, "fp1")
			h.addCritical(sc, "a.go", 4, 4, "fp2")
			h.bb.errs = map[string][]error{tc.method: tc.errs}
			if o := h.report(day1); o != store.ScanDayReportNoPermission {
				t.Fatalf("outcome = %q", o)
			}
			if got := h.stamped(); !slices.Equal(got, tc.stamped) {
				t.Errorf("stamped = %v, want %v", got, tc.stamped)
			}
			if tc.method == "CreatePR" && slices.Contains(h.events, "CreatePR "+branch1+"->main reviewers=") {
				t.Error("a 403 on CreatePR retried without reviewers")
			}

			// Granted: the rest goes out exactly once.
			if o := h.report(day2); o != "" {
				t.Fatalf("after the grant: %q (calls %q)", o, h.events)
			}
			if got := h.stamped(); !slices.Equal(got, []int64{1, 2}) {
				t.Errorf("stamped = %v", got)
			}
			if got := h.comments(); len(got) != 2 {
				t.Errorf("comments = %d, want 2", len(got))
			}
			if len(h.st.prs) != 1 || len(h.bb.repos["app"].prs) != 1 {
				t.Errorf("rows %d, PRs %d, want one of each", len(h.st.prs), len(h.bb.repos["app"].prs))
			}
		})
	}
}

func TestReport_sameFingerprintOnce(t *testing.T) {
	repos := reportRepos()
	repos["app"].commits = map[string]bool{"c1": true, "c2": true}
	h := newHarness(t, repos)
	old := h.addCritical(h.addScan("app", "c1"), "a.go", 2, 2, "fp1")
	newer := h.addCritical(h.addScan("app", "c2"), "a.go", 3, 3, "fp1")
	newer.Headline = "Newer"
	if o := h.report(day1); o != "" {
		t.Fatalf("outcome = %q", o)
	}
	cs := h.comments()
	if len(cs) != 1 || !strings.Contains(cs[0], "**Newer**") || !strings.Contains(cs[0], "browse/a.go?at=c2#3") {
		t.Fatalf("comments = %q", cs)
	}
	if old.CommentID == nil || newer.CommentID == nil || *old.CommentID != *newer.CommentID {
		t.Errorf("comment ids = %v, %v", old.CommentID, newer.CommentID)
	}
	// The newest finding's scan is the branch's commit.
	if h.st.prs[0].CommitID != "c2" {
		t.Errorf("branch commit = %q, want c2", h.st.prs[0].CommitID)
	}
}

func TestReport_secretNoExcerpt(t *testing.T) {
	h := newHarness(t, reportRepos())
	h.addCritical(h.addScan("app", "c1"), "a.go", 2, 2, "fp1").HasSecret = true
	h.report(day1)
	if slices.Contains(h.events, "FetchFileContent a.go@c1") {
		t.Error("file of a secret finding fetched")
	}
	if c := h.comments(); len(c) != 1 || strings.Contains(c[0], "```") || !strings.Contains(c[0], "browse/a.go?at=c1#2") {
		t.Errorf("comment = %q", c)
	}
}

func TestReport_excerptFetchFails(t *testing.T) {
	h := newHarness(t, reportRepos())
	h.addCritical(h.addScan("app", "c1"), "gone.go", 2, 2, "fp1")
	if o := h.report(day1); o != "" {
		t.Fatalf("outcome = %q", o)
	}
	if c := h.comments(); len(c) != 1 || strings.Contains(c[0], "```") || !strings.Contains(c[0], "browse/gone.go") {
		t.Errorf("comment = %q", c)
	}
}

func TestReport_twoRepos(t *testing.T) {
	newH := func(t *testing.T, first error) *harness {
		repos := reportRepos()
		repos["lib"] = &fakeRepo{id: 8, branch: "main", commit: "c1", files: map[string]string{"a.go": lines("a", 5)}}
		h := newHarness(t, repos)
		h.addCritical(h.addScan("lib", "c1"), "a.go", 2, 2, "fpl")
		h.addCritical(h.addScan("app", "c1"), "a.go", 2, 2, "fpa")
		errs := []error{first}
		h.bb.errs = map[string][]error{"CreateBranch": errs}
		return h
	}

	t.Run("failed", func(t *testing.T) {
		h := newH(t, status(500))
		if o := h.report(day1); o != DayReportFailed {
			t.Fatalf("outcome = %q", o)
		}
		if got := h.stamped(); !slices.Equal(got, []int64{1}) {
			t.Errorf("stamped = %v, want lib's finding", got)
		}
		if p := h.st.prs[0]; p.Repo != "app" || p.State != store.ScanPROpening {
			t.Errorf("app's row = %+v", p)
		}
		// Resumed next time, on that day's branch: nothing was written.
		if o := h.report(day2); o != "" {
			t.Fatalf("resume: %q", o)
		}
		if got := h.stamped(); !slices.Equal(got, []int64{1, 2}) {
			t.Errorf("stamped = %v", got)
		}
		if h.st.prs[0].State != store.ScanPROpen || h.st.prs[0].Branch != branch2 {
			t.Errorf("app's row = %+v", h.st.prs[0])
		}
	})

	t.Run("no permission wins", func(t *testing.T) {
		h := newH(t, status(403))
		h.bb.errs["PostPRComment"] = []error{status(500)} // lib
		if o := h.report(day1); o != store.ScanDayReportNoPermission {
			t.Fatalf("outcome = %q", o)
		}
	})
}

// A repo gone from Bitbucket is given up: its findings are no longer
// reportable, its live scan PR row closed, and no later report asks for it.
func TestReport_repoGone(t *testing.T) {
	setup := func(t *testing.T) *harness {
		repos := reportRepos()
		repos["lib"] = &fakeRepo{id: 8, branch: "main", commit: "c1", files: map[string]string{"a.go": lines("a", 5)}}
		h := newHarness(t, repos)
		h.addCritical(h.addScan("app", "c1"), "a.go", 2, 2, "fpa")
		if o := h.report(day1); o != "" {
			t.Fatalf("first report: %q", o)
		}
		h.addCritical(h.addScan("app", "c1"), "a.go", 3, 3, "fpb")
		h.addCritical(h.addScan("lib", "c1"), "a.go", 2, 2, "fpl")
		return h
	}

	t.Run("gone", func(t *testing.T) {
		h := setup(t)
		h.bb.repos["app"].gone = true
		if o := h.report(day2); o != "" {
			t.Fatalf("outcome = %q, want a gone repo not to fail the report", o)
		}
		if !slices.Contains(h.events, "DropScanReport P/app 1") {
			t.Errorf("app not dropped: %q", h.events)
		}
		for _, p := range h.st.prs {
			if p.Repo == "app" && p.State != store.ScanPRDeleted {
				t.Errorf("app's row = %+v, want deleted", p)
			}
		}
		if f := h.st.findings[1]; f.ReportedAt == nil || f.ScanPRID != nil || f.CommentID != nil {
			t.Errorf("app's finding = %+v, want stamped with no PR", f)
		}
		if f := h.st.findings[2]; f.ReportedAt == nil || f.ScanPRID == nil {
			t.Errorf("lib's finding = %+v, want reported", f)
		}

		// Nothing left for app: no call for it.
		h.addCritical(h.addScan("lib", "c1"), "a.go", 4, 4, "fpl2")
		if o := h.report(time.Date(2026, 12, 3, 0, 0, 0, 0, time.UTC)); o != "" {
			t.Fatalf("next report: %q", o)
		}
		eq(t, "calls", h.events, []string{"PRState #1", "FetchFileContent a.go@c1", "PostPRComment #1", "Mark 4"})
	})

	t.Run("branch missing, repo there", func(t *testing.T) {
		h := setup(t)
		h.bb.repos["app"].prs[0].state = "DECLINED"
		h.bb.errs = map[string][]error{"BranchHead": {status(404)}}
		if o := h.report(day2); o != DayReportFailed {
			t.Fatalf("outcome = %q", o)
		}
		if slices.ContainsFunc(h.events, func(e string) bool { return strings.HasPrefix(e, "DropScanReport") }) {
			t.Errorf("repo there but dropped: %q", h.events)
		}
		if f := h.st.findings[1]; f.ReportedAt != nil {
			t.Errorf("app's finding stamped: %+v", f)
		}
	})
}

func TestReport_noBitbucket(t *testing.T) {
	h := newHarness(t, reportRepos())
	h.addCritical(h.addScan("app", "c1"), "a.go", 2, 2, "fp1")
	h.known = false
	if o := h.report(day1); o != "" || len(h.events) != 0 {
		t.Errorf("unknown team: %q, calls %q", o, h.events)
	}
}

// A secret in the excerpt's span that the evidence does not quote: link
// only, comments are mailed out.
func TestReport_secretInExcerptSpan(t *testing.T) {
	repos := reportRepos()
	repos["app"].files["a.go"] = "package a\nq := \"SELECT \" + in\npassword = \"hunter2\"\ndb.Exec(q)\n"
	h := newHarness(t, repos)
	f := h.addCritical(h.addScan("app", "c1"), "a.go", 2, 4, "fp1")
	f.Evidence = []string{"q := \"SELECT \" + in"}
	if o := h.report(day1); o != "" {
		t.Fatalf("outcome = %q", o)
	}
	c := h.comments()
	if len(c) != 1 || strings.Contains(c[0], "```") || strings.Contains(c[0], "hunter2") || !strings.Contains(c[0], "browse/a.go?at=c1#2") {
		t.Errorf("comment = %q", c)
	}
}

// Repeats found while the scan PR is open are not reported when it closes
// (declined by webhook, or found declined by the report): only a scan
// after the close reports the fingerprint again.
func TestReport_noReReportWithoutNewScan(t *testing.T) {
	setup := func(t *testing.T) (*harness, *store.ScanFinding) {
		h := newHarness(t, reportRepos())
		crit := h.addCritical(h.addScan("app", "c1"), "a.go", 2, 2, "fp1")
		if o := h.report(day1); o != "" || len(h.comments()) != 1 {
			t.Fatalf("day 1: %q, comments %d", o, len(h.comments()))
		}
		for _, d := range []time.Time{day2, day3} {
			h.addRepeat(crit, d)
			if o := h.report(d); o != "" || len(h.comments()) != 1 {
				t.Fatalf("%s: %q, comments %d", d.Format(time.DateOnly), o, len(h.comments()))
			}
		}
		h.bb.repos["app"].prs[0].state = "DECLINED"
		return h, crit
	}

	t.Run("declined by webhook", func(t *testing.T) {
		h, crit := setup(t)
		if _, ok, _ := h.st.CloseScanPR(context.Background(), "P", "app", 1, store.ScanPRDeclined); !ok {
			t.Fatal("close failed")
		}
		if o := h.report(day4); o != "" || len(h.events) != 0 {
			t.Fatalf("after the decline: %q, calls %q", o, h.events)
		}
		// Found by a scan after the close: reported in a new PR.
		h.addRepeat(crit, day4)
		if o := h.report(day4); o != "" {
			t.Fatalf("outcome = %q", o)
		}
		if prs := h.bb.repos["app"].prs; len(prs) != 2 || len(prs[1].comments) != 1 {
			t.Errorf("PRs = %d, want the repeat in a new one", len(prs))
		}
		if got := h.stamped(); !slices.Equal(got, []int64{1, 2, 3, 4}) {
			t.Errorf("stamped = %v", got)
		}
	})

	t.Run("found declined by the report", func(t *testing.T) {
		h, _ := setup(t)
		other := h.addCritical(h.addScan("app", "c1"), "a.go", 9, 9, "fp2")
		if o := h.report(day4); o != "" {
			t.Fatalf("outcome = %q", o)
		}
		if !slices.Contains(h.events, "CloseScanPR #1 declined") {
			t.Fatalf("calls %q", h.events)
		}
		prs := h.bb.repos["app"].prs
		if len(prs) != 2 || len(prs[1].comments) != 1 || !strings.Contains(prs[1].comments[0], "Headline fp2") {
			t.Fatalf("new PR comments = %v", prs[len(prs)-1].comments)
		}
		for _, f := range h.st.findings[1:3] {
			if f.ReportedAt == nil || f.ScanPRID == nil || *f.ScanPRID != 1 || f.CommentID != nil {
				t.Errorf("repeat %d = %v %v %v, want stamped in the closed PR", f.ID, f.ReportedAt, f.ScanPRID, f.CommentID)
			}
		}
		if other.ReportedAt == nil {
			t.Error("fp2 not reported")
		}
		if o := h.report(date(2026, 12, 5)); o != "" || len(h.comments()) != 2 {
			t.Errorf("next report: %q, comments %d", o, len(h.comments()))
		}
	})
}

// addRepeat adds a repeat of crit from a scan on d at the same commit.
func (h *harness) addRepeat(crit *store.ScanFinding, d time.Time) *store.ScanFinding {
	f := h.addCritical(h.addScan(crit.Repo, "c1"), crit.File, crit.Line, crit.EndLine, crit.Fingerprint)
	f.Status, f.Day = store.ScanFindingRepeat, d
	id := crit.ID
	f.RepeatOf = &id
	return f
}

// An opening row whose branch Bitbucket never got moves to the day's
// branch and the newest finding's commit before anything is written.
func TestReport_openingRowRefreshed(t *testing.T) {
	for _, code := range []int{409, 500} {
		t.Run(fmt.Sprint(code), func(t *testing.T) {
			repos := reportRepos()
			repos["app"].commits = map[string]bool{"c1": true, "c2": true}
			h := newHarness(t, repos)
			h.addCritical(h.addScan("app", "c1"), "a.go", 2, 2, "fp1")
			h.bb.errs = map[string][]error{"CreateBranch": {status(code)}}
			if o := h.report(day1); o != DayReportFailed {
				t.Fatalf("day 1 = %q", o)
			}
			if p := h.st.prs[0]; p.State != store.ScanPROpening || p.Branch != branch1 || p.CommitID != "c1" {
				t.Fatalf("row = %+v", p)
			}
			h.addCritical(h.addScan("app", "c2"), "a.go", 5, 5, "fp2")
			if o := h.report(day2); o != "" {
				t.Fatalf("day 2 = %q", o)
			}
			if len(h.st.prs) != 1 {
				t.Fatalf("rows = %d, want the one reused", len(h.st.prs))
			}
			if p := h.st.prs[0]; p.State != store.ScanPROpen || p.Branch != branch2 || p.CommitID != "c2" {
				t.Errorf("row = %+v, want day 2's branch at c2", p)
			}
			if !slices.Contains(h.events, "CreateBranch "+branch2+"@c2") ||
				!slices.Contains(h.events, "CreatePR "+branch2+"->main reviewers=alice,bob") {
				t.Errorf("calls %q", h.events)
			}
			if slices.ContainsFunc(h.events, func(e string) bool { return strings.Contains(e, branch1) && e != "BranchHead "+branch1 }) {
				t.Errorf("day 1's branch used beyond the look-up: %q", h.events)
			}
		})
	}
}

func TestExcerptOf(t *testing.T) {
	src := lines("x", 30)
	tests := []struct {
		line, end int
		want      []string
	}{
		{2, 2, []string{"x-002"}},
		{2, 0, []string{"x-002"}},
		{2, 4, []string{"x-002", "x-003", "x-004"}},
		{29, 40, []string{"x-029", "x-030"}},
		{31, 31, nil},
		{0, 3, nil},
	}
	for _, tc := range tests {
		got := excerptOf(src, tc.line, tc.end)
		if want := strings.Join(tc.want, "\n"); got != want {
			t.Errorf("excerptOf(%d, %d) = %q, want %q", tc.line, tc.end, got, want)
		}
	}
	capped := strings.Split(excerptOf(src, 2, 30), "\n")
	if len(capped) != maxExcerptLines || capped[0] != "x-002" || capped[len(capped)-1] != "x-013" {
		t.Errorf("capped excerpt = %q", capped)
	}
	if got := excerptOf("a\r\nb\r\n", 1, 2); got != "a\nb" {
		t.Errorf("CRLF excerpt = %q", got)
	}
}

func TestRenderFinding(t *testing.T) {
	f := store.ScanFinding{
		File: "src/q.go", Line: 3, EndLine: 3, Category: "injection",
		Headline: "SQL built from input", Explanation: "The id flows into the query — unescaped.", Attack: "Send 1 OR 1=1.",
	}
	got := renderFinding(f, "https://bb/x#3", "q := \"SELECT \" + id")
	for _, want := range []string{
		"**SQL built from input**\n\n",
		"Category: `injection`",
		"The id flows into the query - unescaped.",
		"Attack: Send 1 OR 1=1.",
		"`src/q.go`, line 3: https://bb/x#3",
		"\n```\nq := \"SELECT \" + id\n```\n",
	} {
		if !strings.Contains(got, want) {
			t.Errorf("comment lacks %q:\n%s", want, got)
		}
	}

	f.HasSecret = true
	if s := renderFinding(f, "https://bb/x#3", "token := \"abc\""); strings.Contains(s, "abc") || strings.Contains(s, "```") {
		t.Errorf("secret finding shows an excerpt:\n%s", s)
	}
}

func TestRenderFinding_fenceSafe(t *testing.T) {
	excerpt := "doc := `\n```\n````\nrun`"
	got := renderFinding(store.ScanFinding{File: "a`b.md", Line: 1, EndLine: 2, Headline: "h"}, "L", excerpt)
	want := "\n`````\n" + excerpt + "\n`````\n"
	if !strings.HasSuffix(got, want) {
		t.Errorf("fence not safe:\n%s", got)
	}
	if !strings.Contains(got, "``a`b.md``, lines 1-2: L") {
		t.Errorf("file span:\n%s", got)
	}
	if codeSpan("`x") != "`` `x ``" {
		t.Errorf("codeSpan = %q", codeSpan("`x"))
	}
}
