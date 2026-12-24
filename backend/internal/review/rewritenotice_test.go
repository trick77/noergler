package review

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"log/slog"
	"strings"
	"testing"

	"github.com/trick77/noergler/internal/bitbucket"
	"github.com/trick77/noergler/internal/diff"
	"github.com/trick77/noergler/internal/inference"
	"github.com/trick77/noergler/internal/lang"
	"github.com/trick77/noergler/internal/webhook"
)

var errRewritten = fmt.Errorf("old1 is no longer a commit of the PR: %w", bitbucket.ErrHistoryRewritten)

// rewriteHarness is a PR last reviewed at old1 whose push to src1 rewrote
// the history, its log captured.
func rewriteHarness(t *testing.T, tweak func(*harness)) (*harness, *bytes.Buffer) {
	t.Helper()
	h := newHarness(t, func(h *harness) {
		h.st.lastCommit, h.st.hasLast = "old1", true
		h.bb.commitErr = errRewritten
		if tweak != nil {
			tweak(h)
		}
	})
	var buf bytes.Buffer
	h.r.log = slog.New(slog.NewTextHandler(&buf, nil))
	return h, &buf
}

// pushBy is a push to src1 by the given actor.
func pushBy(id int, name string) *webhook.Payload {
	p := prPayload(webhook.EventFromRefUpdated)
	p.Actor = &webhook.User{ID: id, Name: name}
	return p
}

// notices are the rewrite notices posted, either language.
func (h *harness) notices() []postedComment {
	var out []postedComment
	for _, c := range h.bb.Posted {
		if strings.Contains(c.Text, "commit history") || strings.Contains(c.Text, "Commit-Historie") {
			out = append(out, c)
		}
	}
	return out
}

func (h *harness) lastUpsertSHA(t *testing.T) *string {
	t.Helper()
	if len(h.st.Upserts) == 0 {
		t.Fatal("no upsert")
	}
	return h.st.Upserts[len(h.st.Upserts)-1].ReviewedDiffSHA256
}

func wantSHA(t *testing.T, got *string, want string) {
	t.Helper()
	switch {
	case want == "" && got != nil:
		t.Errorf("fingerprint = %q, want nil", *got)
	case want != "" && (got == nil || *got != want):
		t.Errorf("fingerprint = %v, want %q", got, want)
	}
}

// AC-1: a push that lost its incremental diff but left the whole PR's diff
// as last reviewed is not reviewed; the pointer moves on with the
// fingerprint, and the next push goes incremental from there.
func TestPRDiffUnchangedIsNotReviewed(t *testing.T) {
	fp := diff.Fingerprint(sampleDiff)
	causes := map[string]func(*harness){
		"history rewritten": func(h *harness) { h.bb.commitErr = errRewritten },
		"merge commit":      func(h *harness) { h.bb.commitErr = bitbucket.ErrIncrementalDiffUnavailable },
		"empty range":       func(h *harness) { h.bb.commitErr, h.bb.commitDiff = nil, "  \n" },
	}
	for name, cause := range causes {
		t.Run(name, func(t *testing.T) {
			h, logs := rewriteHarness(t, func(h *harness) {
				cause(h)
				h.st.diffSHA = fp
			})

			h.r.reviewInline(context.Background(), pushBy(11, "bob"), false)

			if len(h.llm.Reviews) != 0 {
				t.Errorf("model called %d time(s), want none", len(h.llm.Reviews))
			}
			if len(h.bb.Posted)+len(h.bb.Inline)+len(h.bb.Updates) != 0 {
				t.Errorf("posted %+v %+v %+v, want nothing", h.bb.Posted, h.bb.Inline, h.bb.Updates)
			}
			if len(h.st.Attempts) != 1 || h.st.Attempts[0].Reason != string(SkipPRDiffUnchanged) {
				t.Errorf("attempts = %+v, want one %s", h.st.Attempts, SkipPRDiffUnchanged)
			}
			last := h.st.Upserts[len(h.st.Upserts)-1]
			if last.LastReviewedCommit == nil || *last.LastReviewedCommit != "src1" || last.KeepPointer || last.KeepFingerprint {
				t.Errorf("upsert = %+v, want pointer src1", last)
			}
			wantSHA(t, last.ReviewedDiffSHA256, fp)
			wantLogged(t, logs.String(), "pr_diff_unchanged")
			if h.st.Increments != 0 {
				t.Errorf("counted %d rewrite review(s), want none for a skip", h.st.Increments)
			}

			// The next push, on top of src1, is incremental.
			h.st.lastCommit = "src1"
			h.bb.commitErr, h.bb.commitDiff = nil, sampleDiff
			h.bb.changeSet.ToHash = "src2"
			h.bb.files["src2:AGENTS.md"] = h.bb.files["src1:AGENTS.md"]
			h.bb.files["src2:a.go"] = h.bb.files["src1:a.go"]
			next := pushBy(11, "bob")
			next.PullRequest.FromRef.LatestCommit = "src2"
			h.r.reviewInline(context.Background(), next, false)
			if len(h.llm.Reviews) != 1 {
				t.Fatalf("model called %d time(s) on the next push, want 1", len(h.llm.Reviews))
			}
			wantLogged(t, logs.String(), `msg="incremental review" last_commit=src1 commit=src2`)
			wantSHA(t, h.lastUpsertSHA(t), fp)
		})
	}
}

// An unchanged-diff skip whose webhook is handled after a further push sees
// the newer head's diff: no review, but pointer and fingerprint stay, so the
// newer push's own webhook still compares against them.
func TestPRDiffUnchangedHeadMovedKeepsPointer(t *testing.T) {
	fp := diff.Fingerprint(sampleDiff)
	for name, head := range map[string]func(*harness){
		"head moved":  func(h *harness) { h.bb.changeSet.ToHash = "src2" },
		"head unread": func(h *harness) { h.bb.changeSetErr = errors.New("502") },
	} {
		t.Run(name, func(t *testing.T) {
			h, logs := rewriteHarness(t, func(h *harness) {
				h.st.diffSHA = fp
				head(h)
			})
			before := len(h.st.Upserts)

			h.r.reviewInline(context.Background(), pushBy(11, "bob"), false)

			if len(h.llm.Reviews) != 0 {
				t.Errorf("model called %d time(s), want none", len(h.llm.Reviews))
			}
			if len(h.st.Attempts) != 1 || h.st.Attempts[0].Reason != string(SkipPRDiffUnchanged) {
				t.Errorf("attempts = %+v, want one %s", h.st.Attempts, SkipPRDiffUnchanged)
			}
			if got := h.st.Upserts[before:]; len(got) != 0 {
				t.Errorf("upserts = %+v, want none", got)
			}
			if h.st.diffSHA != fp {
				t.Errorf("stored fingerprint = %q, want %q", h.st.diffSHA, fp)
			}
			wantLogged(t, logs.String(), `msg="pointer stays: the PR's head is not confirmed, the newer push decides" last_commit=old1`)

			// The newer push's webhook: rewritten again, same diff, head
			// matches. It skips too and moves pointer and fingerprint.
			h.bb.changeSet.ToHash, h.bb.changeSetErr = "src2", nil
			h.bb.files["src2:AGENTS.md"] = h.bb.files["src1:AGENTS.md"]
			h.bb.files["src2:a.go"] = h.bb.files["src1:a.go"]
			before = len(h.st.Upserts)
			next := pushBy(11, "bob")
			next.PullRequest.FromRef.LatestCommit = "src2"
			h.r.reviewInline(context.Background(), next, false)

			if len(h.llm.Reviews) != 0 {
				t.Errorf("model called %d time(s) on the newer push, want none", len(h.llm.Reviews))
			}
			if len(h.st.Attempts) != 2 || h.st.Attempts[1].Reason != string(SkipPRDiffUnchanged) {
				t.Errorf("attempts = %+v, want a second %s", h.st.Attempts, SkipPRDiffUnchanged)
			}
			got := h.st.Upserts[before:]
			if len(got) != 1 || got[0].LastReviewedCommit == nil || *got[0].LastReviewedCommit != "src2" ||
				got[0].KeepPointer || got[0].KeepFingerprint {
				t.Fatalf("upserts = %+v, want one with pointer src2", got)
			}
			wantSHA(t, got[0].ReviewedDiffSHA256, fp)
		})
	}
}

// AC-2: a stored fingerprint that differs reviews in full, the new one stored.
func TestPRDiffChangedIsReviewed(t *testing.T) {
	h, _ := rewriteHarness(t, func(h *harness) { h.st.diffSHA = "stale" })

	h.r.reviewInline(context.Background(), pushBy(11, "bob"), false)

	if len(h.llm.Reviews) != 1 {
		t.Fatalf("model called %d time(s), want 1", len(h.llm.Reviews))
	}
	wantSHA(t, h.lastUpsertSHA(t), diff.Fingerprint(sampleDiff))
}

// An unreadable fingerprint reviews.
func TestPRDiffFingerprintUnreadableReviews(t *testing.T) {
	h, _ := rewriteHarness(t, func(h *harness) { h.st.diffSHAErr = errors.New("db blip") })

	h.r.reviewInline(context.Background(), pushBy(11, "bob"), false)

	if len(h.llm.Reviews) != 1 {
		t.Errorf("model called %d time(s), want 1", len(h.llm.Reviews))
	}
}

// The fingerprint stored is the full PR diff's, and only for the commit
// reviewed: a head that moved on, or one that did not read, stores none.
func TestReviewedFingerprintRules(t *testing.T) {
	fp := diff.Fingerprint(sampleDiff)
	incremental := func(h *harness) {
		h.st.lastCommit, h.st.hasLast = "old1", true
		h.bb.commitDiff = sampleDiff
	}
	cases := []struct {
		name  string
		event string
		tweak func(*harness)
		want  string
		reads int
		log   string
	}{
		{name: "full review", event: webhook.EventOpened, want: fp, reads: 1},
		{name: "incremental review", event: webhook.EventFromRefUpdated, tweak: incremental, want: fp, reads: 1},
		{name: "head moved", event: webhook.EventOpened,
			tweak: func(h *harness) { h.bb.changeSet.ToHash = "src9" }, reads: 1, log: "PR diff fingerprint not kept"},
		{name: "head unread", event: webhook.EventOpened,
			tweak: func(h *harness) { h.bb.changeSetErr = errors.New("502") }, reads: 1, log: "PR diff fingerprint not kept"},
		// The one read is the screenshot check's (an unread history may
		// hold one); the fingerprint has none to check.
		{name: "cumulative diff unread", event: webhook.EventFromRefUpdated,
			tweak: func(h *harness) {
				incremental(h)
				h.bb.prDiffErr = errors.New("502")
			}, reads: 1},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			h := newHarness(t, c.tweak)
			var logs bytes.Buffer
			h.r.log = slog.New(slog.NewTextHandler(&logs, nil))

			h.r.reviewInline(context.Background(), prPayload(c.event), false)

			if len(h.llm.Reviews) != 1 {
				t.Fatalf("model called %d time(s), want 1", len(h.llm.Reviews))
			}
			wantSHA(t, h.lastUpsertSHA(t), c.want)
			if h.bb.ChangeSetReads != c.reads {
				t.Errorf("head read %d time(s), want %d", h.bb.ChangeSetReads, c.reads)
			}
			if c.log != "" {
				wantLogged(t, logs.String(), c.log)
			}
		})
	}
}

// A skip that writes the prior pointer back keeps the fingerprint with it.
func TestSkipKeepingPriorKeepsFingerprint(t *testing.T) {
	h := newHarness(t, func(h *harness) {
		h.st.lastCommit, h.st.hasLast = "old1", true
		h.st.diffSHA = "kept"
		delete(h.bb.files, "src1:AGENTS.md")
	})

	h.r.reviewInline(context.Background(), prPayload(webhook.EventFromRefUpdated), false)

	if len(h.st.Attempts) != 1 || h.st.Attempts[0].Reason != string(SkipNoAgentsMD) {
		t.Fatalf("attempts = %+v, want %s", h.st.Attempts, SkipNoAgentsMD)
	}
	if last := h.st.Upserts[len(h.st.Upserts)-1]; !last.KeepFingerprint {
		t.Errorf("upsert = %+v, want KeepFingerprint", last)
	}
	if h.st.diffSHA != "kept" {
		t.Errorf("stored fingerprint = %q, want kept", h.st.diffSHA)
	}
}

// AC-3: the third full review rewritten history forces posts one notice to
// the pusher, with the count and no amount; the fourth posts none.
func TestRewriteNoticeOnTheThirdRewriteReview(t *testing.T) {
	h, logs := rewriteHarness(t, nil)
	for run := 1; run <= 4; run++ {
		h.st.diffSHA = "" // a changed PR diff each time
		h.r.reviewInline(context.Background(), pushBy(11, "bob"), false)
		want := 0
		if run >= 3 {
			want = 1
		}
		if got := len(h.notices()); got != want {
			t.Fatalf("after run %d: %d notice(s), want %d", run, got, want)
		}
	}
	if h.st.Increments != 4 || len(h.st.Reserves) != 1 {
		t.Errorf("increments = %d, reserves = %+v; want 4 and one", h.st.Increments, h.st.Reserves)
	}
	r := h.st.Reserves[0]
	if r.PRID != h.st.prID || r.UserID != 11 || r.Now.IsZero() {
		t.Errorf("reserve = %+v, want PR row %d, user 11, a time", r, h.st.prID)
	}
	text := h.notices()[0].Text
	if !strings.HasPrefix(text, "@bob ") || !strings.Contains(text, "3 times") || strings.Contains(text, "$") {
		t.Errorf("notice = %q, want the pusher's mention, the count, no amount", text)
	}
	for _, br := range h.st.BotReplies {
		if c := h.bb.comments[br.CommentID]; c != nil && c.Text == text {
			t.Errorf("notice recorded as a bot reply: %+v", br)
		}
	}
	wantLogged(t, logs.String(), `msg="rewrite notice posted" user=bob`)
}

// The notice is in the pusher's language: their own, else the team's.
func TestRewriteNoticeLanguage(t *testing.T) {
	for _, c := range []struct {
		name  string
		langs map[string]lang.Lang
		want  string
	}{
		{"own choice", map[string]lang.Lang{"bob": lang.DE}, "Kurzer Hinweis"},
		{"team default", nil, "A quick note"},
	} {
		t.Run(c.name, func(t *testing.T) {
			h, _ := rewriteHarness(t, func(h *harness) {
				h.st.languages = c.langs
				h.st.rewriteCount = 2
			})
			h.r.reviewInline(context.Background(), pushBy(11, "bob"), false)
			n := h.notices()
			if len(n) != 1 || !strings.Contains(n[0].Text, c.want) {
				t.Errorf("notices = %+v, want one with %q", n, c.want)
			}
		})
	}
}

// AC-5: only a completed full review rewritten history forced counts.
func TestRewriteCounterNotIncremented(t *testing.T) {
	cases := []struct {
		name    string
		tweak   func(*harness)
		mention bool
	}{
		{name: "merge commit in range", tweak: func(h *harness) { h.bb.commitErr = bitbucket.ErrIncrementalDiffUnavailable }},
		{name: "empty range", tweak: func(h *harness) { h.bb.commitErr = nil }},
		{name: "first review", tweak: func(h *harness) { h.st.lastCommit, h.st.hasLast = "", false }},
		{name: "mention review", mention: true},
		{name: "PR diff unchanged", tweak: func(h *harness) { h.st.diffSHA = diff.Fingerprint(sampleDiff) }},
		{name: "not ok", tweak: func(h *harness) {
			h.llm.review = inference.ReviewResult{Outcome: inference.OutcomeTimedOut, Err: errors.New("timeout")}
		}},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			h, _ := rewriteHarness(t, func(h *harness) {
				h.st.rewriteCount = 2
				if c.tweak != nil {
					c.tweak(h)
				}
			})
			h.r.reviewInline(context.Background(), pushBy(11, "bob"), c.mention)
			if h.st.Increments != 0 || len(h.notices()) != 0 {
				t.Errorf("increments = %d, notices = %d; want none", h.st.Increments, len(h.notices()))
			}
		})
	}
}

// AC-7: a failed post gives the reservation back, and the next rewrite
// full review tries again.
func TestRewriteNoticePostFailureReleases(t *testing.T) {
	h, logs := rewriteHarness(t, func(h *harness) {
		h.st.rewriteCount = 2
		h.bb.postErr = func(text string) error {
			if strings.HasPrefix(text, "@bob ") {
				return errors.New("bitbucket 500")
			}
			return nil
		}
	})

	h.r.reviewInline(context.Background(), pushBy(11, "bob"), false)

	if len(h.notices()) != 0 {
		t.Fatalf("notices = %+v, want none", h.notices())
	}
	if len(h.st.Reserves) != 1 || len(h.st.Releases) != 1 {
		t.Fatalf("reserves = %+v, releases = %+v; want one each", h.st.Reserves, h.st.Releases)
	}
	if rel, res := h.st.Releases[0], h.st.Reserves[0]; rel.PRID != res.PRID || rel.UserID != 11 || rel.Res != res.Res {
		t.Errorf("release = %+v, want the reservation %+v", rel, res)
	}
	if _, held := h.st.userNoticeAt[11]; h.st.rewriteNoticed || held {
		t.Error("slots still taken after the release")
	}
	wantLogged(t, logs.String(), `msg="rewrite notice failed to post, reservation given back" user=bob`)

	h.bb.postErr = nil
	h.st.diffSHA = ""
	h.r.reviewInline(context.Background(), pushBy(11, "bob"), false)
	if n := h.notices(); len(n) != 1 || !strings.Contains(n[0].Text, "4 times") {
		t.Errorf("notices = %+v, want one with the count 4", n)
	}
}

// AC-7: no notice without a pusher id, on a store fault, or within the
// pusher's week.
func TestRewriteNoticeNotPosted(t *testing.T) {
	cases := []struct {
		name     string
		payload  func() *webhook.Payload
		tweak    func(*harness)
		reserves int
		log      string
	}{
		{name: "no actor", payload: func() *webhook.Payload { return prPayload(webhook.EventFromRefUpdated) },
			log: "names no pusher id"},
		{name: "actor without id", payload: func() *webhook.Payload { return pushBy(0, "bob") }, log: "names no pusher id"},
		{name: "reserve fails", tweak: func(h *harness) { h.st.reserveErr = errors.New("db") }, reserves: 0,
			log: "reserving it failed"},
		{name: "increment fails", tweak: func(h *harness) { h.st.incErr = errors.New("db") }, log: "not counted"},
		{name: "pusher's week taken", tweak: func(h *harness) { h.st.rewriteWeekTaken = true }, reserves: 1,
			log: "within 7 days"},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			h, logs := rewriteHarness(t, func(h *harness) {
				h.st.rewriteCount = 2
				if c.tweak != nil {
					c.tweak(h)
				}
			})
			p := pushBy(11, "bob")
			if c.payload != nil {
				p = c.payload()
			}
			h.r.reviewInline(context.Background(), p, false)
			if len(h.llm.Reviews) != 1 {
				t.Fatalf("model called %d time(s), want the review all the same", len(h.llm.Reviews))
			}
			if len(h.notices()) != 0 || len(h.st.Reserves) != c.reserves || len(h.st.Releases) != 0 {
				t.Errorf("notices = %d, reserves = %d, releases = %d; want 0, %d, 0",
					len(h.notices()), len(h.st.Reserves), len(h.st.Releases), c.reserves)
			}
			if h.st.rewriteNoticed {
				t.Error("the PR's notice slot is taken")
			}
			wantLogged(t, logs.String(), c.log)
		})
	}
}
