package api

import (
	"context"
	"fmt"
	"net/http"
	"slices"
	"strings"
	"sync"
	"testing"

	"github.com/trick77/noergler/internal/bitbucket"
	"github.com/trick77/noergler/internal/config"
	"github.com/trick77/noergler/internal/lang"
	"github.com/trick77/noergler/internal/store"
	"github.com/trick77/noergler/internal/teams"
	"github.com/trick77/noergler/internal/webhook"
)

// fakeScanPRs is the scan-PR store in memory: live scan PRs by id, the
// closes it stamped, and the claimed notice threads.
type fakeScanPRs struct {
	mu      sync.Mutex
	live    map[int]store.ScanPR
	closed  []string // "<prID>:<state>"
	claimed map[string]bool
	// lookups counts IsScanPR calls; lookupErr fails them.
	lookups   int
	lookupErr error
}

func newFakeScanPRs() *fakeScanPRs {
	return &fakeScanPRs{live: map[int]store.ScanPR{}, claimed: map[string]bool{}}
}

// IsScanPR: a live row is a scan PR (closed ones are not kept here).
func (f *fakeScanPRs) IsScanPR(_ context.Context, project, repo string, prID int) (bool, error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.lookups++
	if f.lookupErr != nil {
		return false, f.lookupErr
	}
	row, ok := f.live[prID]
	return ok && row.Project == project && row.Repo == repo, nil
}

func (f *fakeScanPRs) lookupCount() int {
	f.mu.Lock()
	defer f.mu.Unlock()
	return f.lookups
}

func (f *fakeScanPRs) CloseScanPR(_ context.Context, project, repo string, prID int, state string) (store.ScanPR, bool, error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	row, ok := f.live[prID]
	if !ok || row.Project != project || row.Repo != repo {
		return store.ScanPR{}, false, nil
	}
	delete(f.live, prID)
	row.State = state
	f.closed = append(f.closed, fmt.Sprintf("%d:%s", prID, state))
	return row, true, nil
}

func (f *fakeScanPRs) ClaimScanNotice(_ context.Context, project, repo string, prID, root int) (bool, error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	k := fmt.Sprintf("%s/%s#%d:%d", project, repo, prID, root)
	if f.claimed[k] {
		return false, nil
	}
	f.claimed[k] = true
	return true, nil
}

// fakeScanBB is the team's scan client: the calls the scan-PR jobs make.
// Anything else panics on the nil embedded interface.
type fakeScanBB struct {
	teams.ScanBitbucket
	comments  map[int]*bitbucket.Comment
	deleted   []string
	deleteErr error
	replies   []int // parent ids replied to
	nextID    int
	fetches   []int
}

func newFakeScanBB() *fakeScanBB {
	return &fakeScanBB{comments: map[int]*bitbucket.Comment{}, nextID: 900}
}

func (b *fakeScanBB) BotUsername() string { return testBot }

func (b *fakeScanBB) DeleteBranch(_ context.Context, _, _, name string) error {
	b.deleted = append(b.deleted, name)
	return b.deleteErr
}

func (b *fakeScanBB) FetchPRComment(_ context.Context, _, _ string, _, id int) (*bitbucket.Comment, error) {
	b.fetches = append(b.fetches, id)
	c, ok := b.comments[id]
	if !ok {
		return nil, &bitbucket.StatusError{Status: http.StatusNotFound}
	}
	return c, nil
}

func (b *fakeScanBB) ReplyToComment(_ context.Context, _, _ string, _, parent int, text string) (int, error) {
	b.replies = append(b.replies, parent)
	b.nextID++
	b.add(b.nextID, testBot, text)
	return b.nextID, nil
}

func (b *fakeScanBB) add(id int, author, text string) {
	c := &bitbucket.Comment{ID: id, Text: text}
	c.Author.Name = author
	b.comments[id] = c
}

const scanBranch = webhook.ScanBranchPrefix + "2026-12-14"

// scanPayload is a delivery on the bot's scan PR PLAT/svc#42.
func scanPayload(event, extra string) []byte {
	return scanPayloadBy(event, testBot, scanBranch, "svc", extra)
}

func scanPayloadBy(event, author, branch, repo, extra string) []byte {
	return []byte(fmt.Sprintf(`{"eventKey":%q,
		"pullRequest":{"id":42,"title":"Security scan","state":"OPEN",
		"fromRef":{"id":"refs/heads/%s","displayId":%q,"latestCommit":"src1",
			"repository":{"slug":%q,"project":{"key":"PLAT"}}},
		"toRef":{"id":"refs/heads/main","displayId":"main","latestCommit":"dst1",
			"repository":{"slug":%q,"project":{"key":"PLAT"}}},
		"author":{"user":{"name":%q}}}%s}`, event, branch, branch, repo, repo, author, extra))
}

func comment(id, parent int, author, text string) string {
	return fmt.Sprintf(`,"commentParentId":%d,"comment":{"id":%d,"text":%q,"author":{"name":%q}}`, parent, id, text, author)
}

// Every event on a scan PR is answered at step 12b: never Submit, never a
// reviewer handler, and only the two scan-PR jobs.
func TestWebhook_ScanPRRoutes(t *testing.T) {
	ignoredBody := map[string]any{"status": "ignored", "reason": "security scan pull request"}
	cases := []struct {
		name, event, extra string
		body               map[string]any
		job                string
	}{
		{"opened", webhook.EventOpened, "", ignoredBody, ""},
		{"push", webhook.EventFromRefUpdated, "", ignoredBody, ""},
		{"modified, draft -> ready", webhook.EventModified, `,"previousDraft":true`, ignoredBody, ""},
		{"merged", webhook.EventMerged, "", map[string]any{"status": "accepted", "reason": "scan-pr-closed", "queue": "queued"}, "scan-pr-closed"},
		{"declined", webhook.EventDeclined, "", map[string]any{"status": "accepted", "reason": "scan-pr-closed", "queue": "queued"}, "scan-pr-closed"},
		{"deleted", webhook.EventDeleted, "", map[string]any{"status": "accepted", "reason": "scan-pr-closed", "queue": "queued"}, "scan-pr-closed"},
		{"comment deleted", webhook.EventCommentDeleted, comment(7, 0, "bob", "x"), ignoredBody, ""},
		{"unknown event", "pr:reviewer:approved", "", ignoredBody, ""},
		{"mention at top level", webhook.EventCommentAdded, comment(7, 0, "bob", "@noergler why?"),
			map[string]any{"status": "accepted", "reason": "scan-pr-notice", "queue": "queued"}, "scan-pr-notice"},
		{"reply without mention", webhook.EventCommentAdded, comment(7, 501, "bob", "not relevant"),
			map[string]any{"status": "accepted", "reason": "scan-pr-notice", "queue": "queued"}, "scan-pr-notice"},
		{"reply tagging the bot and someone else", webhook.EventCommentAdded, comment(7, 501, "bob", "@sjh @noergler stimmt das?"),
			map[string]any{"status": "accepted", "reason": "scan-pr-notice", "queue": "queued"}, "scan-pr-notice"},
		{"top-level without mention", webhook.EventCommentAdded, comment(7, 0, "bob", "looks bad"), ignoredBody, ""},
		{"reply tagging someone else", webhook.EventCommentAdded, comment(7, 501, "bob", "@sjh schau mal"), ignoredBody, ""},
		{"top-level tagging someone else", webhook.EventCommentAdded, comment(7, 0, "bob", "@sjh schau mal"), ignoredBody, ""},
		{"the bot's own comment", webhook.EventCommentAdded, comment(7, 501, "noergler", "@noergler x"), ignoredBody, ""},
		{"blank reply", webhook.EventCommentAdded, comment(7, 501, "bob", "  "), ignoredBody, ""},
		{"no comment object", webhook.EventCommentAdded, "", ignoredBody, ""},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			h := newHarness(t, nil)
			wantBody(t, h.signedPost(t, scanPayload(c.event, c.extra)), http.StatusOK, c.body)
			if len(h.q.keys) != 0 {
				t.Errorf("Submit keys = %v, want none", h.q.keys)
			}
			var want []string
			if c.job != "" {
				want = []string{c.job}
			}
			if !slices.Equal(h.q.names, want) {
				t.Errorf("jobs = %v, want %v", h.q.names, want)
			}
			h.q.runAll() // no Bitbucket client in the harness: the jobs stop there
			if got := h.rv.String(); got != "" {
				t.Errorf("reviewer calls = %q, want none", got)
			}
		})
	}
}

// Steps 10 to 12 answer before 12b: a scan PR in an excluded repo, on an
// excluded branch or on a blocked team gets the refusal it always got.
func TestWebhook_ScanPRStepComesAfterTheRefusals(t *testing.T) {
	t.Run("excluded repo", func(t *testing.T) {
		h := newHarness(t, func(team *config.Team) { team.Review.ExcludeRepos = []string{"svc"} })
		wantBody(t, h.signedPost(t, scanPayload(webhook.EventCommentAdded, comment(7, 0, "bob", "@noergler hi"))),
			http.StatusOK, map[string]any{"status": "ignored", "reason": "repo excluded by the team's exclude_repos"})
	})
	t.Run("excluded branch", func(t *testing.T) {
		h := newHarness(t, func(team *config.Team) { team.Review.ExcludeSourceBranches = []string{"noergler/*"} })
		wantBody(t, h.signedPost(t, scanPayload(webhook.EventOpened, "")),
			http.StatusOK, map[string]any{"status": "ignored", "reason": "branch excluded by the team's exclude_source_branches"})
	})
	t.Run("own account blocked", func(t *testing.T) {
		h := newHarness(t, nil)
		h.withAccounts(t, map[teams.Kind]teams.Opened{teams.KindBitbucket: {Username: "plat-bot", Undecryptable: true}})
		w := h.signedPost(t, scanPayloadBy(webhook.EventCommentAdded, "plat-bot", scanBranch, "svc", comment(7, 0, "bob", "@plat-bot hi")))
		if got := decodeBody(t, w); got["status"] != "ignored" || !strings.Contains(fmt.Sprint(got["reason"]), "undecryptable") {
			t.Errorf("= %v, want the blocked-account answer", got)
		}
		if len(h.q.tags)+len(h.q.keys) != 0 {
			t.Error("a blocked team's scan PR comment reached the queue")
		}
	})
}

// A human's PR from a scan-named branch, and the bot's PR on another
// branch, are no scan PRs: dispatched as always. Only the scan branch by
// another author is looked up; a look-up fault is no scan PR.
func TestWebhook_OnlyTheBotsScanBranchIsAScanPR(t *testing.T) {
	h := newHarness(t, nil)
	wantBody(t, h.signedPost(t, scanPayloadBy(webhook.EventOpened, "alice", "noergler/security-scan-x", "svc", "")),
		http.StatusOK, map[string]any{"status": "accepted", "pr_id": float64(42), "queue": "queued"})
	if len(h.q.keys) != 1 {
		t.Errorf("Submit keys = %v, want the review", h.q.keys)
	}
	if n := h.scans.lookupCount(); n != 1 {
		t.Errorf("look-ups = %d, want 1", n)
	}

	h = newHarness(t, nil)
	wantBody(t, h.signedPost(t, scanPayloadBy(webhook.EventMerged, testBot, "feature/x", "svc", "")),
		http.StatusOK, map[string]any{"status": "accepted", "reason": "merged-rollup", "queue": "queued"})
	h.q.runAll()
	if got := h.rv.String(); got != "merged" {
		t.Errorf("reviewer calls = %q, want the rollup", got)
	}
	if n := h.scans.lookupCount(); n != 0 {
		t.Errorf("an ordinary PR looked up %d times", n)
	}

	h = newHarness(t, nil)
	h.scans.live[42] = store.ScanPR{Project: "PLAT", Repo: "svc", Branch: scanBranch}
	h.scans.lookupErr = fmt.Errorf("db down")
	wantBody(t, h.signedPost(t, scanPayloadBy(webhook.EventOpened, "alice", scanBranch, "svc", "")),
		http.StatusOK, map[string]any{"status": "accepted", "pr_id": float64(42), "queue": "queued"})
	if !strings.Contains(h.logs.String(), "scan PR look-up failed") {
		t.Errorf("fault not logged: %s", h.logs.String())
	}
}

// A scan PR opened under the shared bot stays one after the team switched
// to its own bot: the store row recognises it at 12b. A mention of the new
// bot gets the notice, a decline stamps the row and deletes the branch,
// nothing is reviewed.
func TestWebhook_ScanPRAfterBotSwitch(t *testing.T) {
	newH := func(t *testing.T) *harness {
		h := newHarness(t, nil)
		h.withAccounts(t, map[teams.Kind]teams.Opened{teams.KindBitbucket: {Username: "plat-bot", Token: "plat-tok"}})
		h.scans.live[42] = store.ScanPR{Project: "PLAT", Repo: "svc", Branch: scanBranch}
		return h
	}
	for _, c := range []struct {
		name, event, extra, job string
	}{
		{"opened", webhook.EventOpened, "", ""},
		{"push", webhook.EventFromRefUpdated, "", ""},
		{"mention", webhook.EventCommentAdded, comment(7, 0, "bob", "@plat-bot why?"), "scan-pr-notice"},
		{"declined", webhook.EventDeclined, "", "scan-pr-closed"},
	} {
		t.Run(c.name, func(t *testing.T) {
			h := newH(t)
			// Authored by the shared bot, the team's bot before the switch.
			w := h.signedPost(t, scanPayloadBy(c.event, testBot, scanBranch, "svc", c.extra))
			if w.Code != http.StatusOK {
				t.Fatalf("status = %d", w.Code)
			}
			if len(h.q.keys) != 0 {
				t.Errorf("Submit keys = %v, want none", h.q.keys)
			}
			var want []string
			if c.job != "" {
				want = []string{c.job}
			}
			if !slices.Equal(h.q.names, want) {
				t.Errorf("jobs = %v, want %v", h.q.names, want)
			}
			h.q.runAll()
			if got := h.rv.String(); got != "" {
				t.Errorf("reviewer calls = %q, want none", got)
			}
			if c.event == webhook.EventDeclined {
				if want := []string{"42:" + store.ScanPRDeclined}; !slices.Equal(h.scans.closed, want) {
					t.Errorf("closed = %v, want %v", h.scans.closed, want)
				}
				if !strings.Contains(h.logs.String(), "scan PR declined, branch deleted") {
					t.Errorf("branch not deleted: %s", h.logs.String())
				}
			}
			if c.event == webhook.EventCommentAdded && len(h.scans.claimed) != 1 {
				t.Errorf("notice threads claimed = %v, want one", h.scans.claimed)
			}
		})
	}
}

// The close jobs stamp the event's state and delete the row's branch; a PR
// the store does not know as a live scan PR deletes nothing.
func TestScanPRClosed(t *testing.T) {
	key := store.PRKey{Project: "PLAT", Repo: "svc", PRID: 42}
	for _, state := range []string{store.ScanPRMerged, store.ScanPRDeclined, store.ScanPRDeleted} {
		t.Run(state, func(t *testing.T) {
			h := newHarness(t, nil)
			h.scans.live[42] = store.ScanPR{Project: "PLAT", Repo: "svc", Branch: scanBranch}
			bb := newFakeScanBB()
			d := Deps{Log: h.log, ScanPRs: h.scans}
			d.scanPRClosed(context.Background(), bb, key, state)
			if want := []string{"42:" + state}; !slices.Equal(h.scans.closed, want) {
				t.Errorf("closed = %v, want %v", h.scans.closed, want)
			}
			if !slices.Equal(bb.deleted, []string{scanBranch}) {
				t.Errorf("deleted = %v, want %s", bb.deleted, scanBranch)
			}
			if want := "PLAT/svc#42: scan PR " + state + ", branch deleted"; !strings.Contains(h.logs.String(), want) {
				t.Errorf("log lacks %q: %s", want, h.logs.String())
			}
		})
	}

	t.Run("branch already gone", func(t *testing.T) {
		h := newHarness(t, nil)
		h.scans.live[42] = store.ScanPR{Project: "PLAT", Repo: "svc", Branch: scanBranch}
		bb := newFakeScanBB()
		bb.deleteErr = &bitbucket.StatusError{Status: http.StatusNotFound}
		Deps{Log: h.log, ScanPRs: h.scans}.scanPRClosed(context.Background(), bb, key, store.ScanPRDeclined)
		if !strings.Contains(h.logs.String(), "branch deleted") {
			t.Errorf("a 404 is a deleted branch: %s", h.logs.String())
		}
	})

	t.Run("unknown scan PR", func(t *testing.T) {
		h := newHarness(t, nil)
		bb := newFakeScanBB()
		Deps{Log: h.log, ScanPRs: h.scans}.scanPRClosed(context.Background(), bb, key, store.ScanPRMerged)
		if len(bb.deleted) != 0 || len(h.scans.closed) != 0 {
			t.Errorf("deleted = %v, closed = %v, want nothing", bb.deleted, h.scans.closed)
		}
	})
}

// One notice per thread: a reply under the bot's comment gets it, a second
// reply in the thread, a reply to the human's comment and a reply to the
// notice itself do not. A reply to a human without a mention is theirs.
func TestScanPRNotice(t *testing.T) {
	key := store.PRKey{Project: "PLAT", Repo: "svc", PRID: 42}
	setup := func(t *testing.T) (*harness, *fakeScanBB, func(id, parent int, text string) []int) {
		h := newHarness(t, nil)
		bb := newFakeScanBB()
		bb.add(501, testBot, "finding")
		bb.add(600, "carol", "human comment")
		d := Deps{Log: h.log, ScanPRs: h.scans}
		send := func(id, parent int, text string) []int {
			before := len(bb.replies)
			bb.add(id, "bob", text)
			p := &webhook.Payload{CommentParentID: parent, Comment: &webhook.Comment{ID: id, Text: text}}
			p.Comment.Author.Name = "bob"
			d.scanPRNotice(context.Background(), bb, lang.EN, key, p, webhook.MentionsBot(text, testBot))
			return bb.replies[before:]
		}
		return h, bb, send
	}

	t.Run("one notice per thread, no ping-pong", func(t *testing.T) {
		_, bb, send := setup(t)
		if got := send(7, 501, "this is not relevant"); !slices.Equal(got, []int{7}) {
			t.Fatalf("first reply: notices under %v, want one under 7", got)
		}
		notice := bb.nextID
		if !strings.Contains(bb.comments[notice].Text, "scheduled security scan") {
			t.Errorf("notice text = %q", bb.comments[notice].Text)
		}
		if got := send(8, 501, "really, it is not"); len(got) != 0 {
			t.Errorf("second reply in the thread: notices under %v, want none", got)
		}
		if got := send(9, notice, "ok thanks"); len(got) != 0 {
			t.Errorf("reply to the notice: notices under %v, want none", got)
		}
		if got := send(10, 7, "@noergler hello?"); len(got) != 0 {
			t.Errorf("mention under the human's comment: notices under %v, want none", got)
		}
	})

	t.Run("reply to a human without a mention", func(t *testing.T) {
		_, bb, send := setup(t)
		if got := send(7, 600, "agreed"); len(got) != 0 {
			t.Errorf("notices under %v, want none", got)
		}
		if !slices.Equal(bb.fetches, []int{600}) {
			t.Errorf("fetches = %v, want the parent read", bb.fetches)
		}
	})

	t.Run("mention at top level", func(t *testing.T) {
		_, bb, send := setup(t)
		if got := send(7, 0, "@noergler can you fix this?"); !slices.Equal(got, []int{7}) {
			t.Errorf("notices under %v, want one under 7", got)
		}
		if len(bb.fetches) != 0 {
			t.Errorf("a mention needs no parent read: %v", bb.fetches)
		}
		if got := send(8, 7, "@noergler please?"); len(got) != 0 {
			t.Errorf("follow-up in the same thread: notices under %v, want none", got)
		}
	})

	t.Run("German team", func(t *testing.T) {
		if got := scanPRNoticeText(lang.DE); strings.Contains(got, "ß") || !strings.Contains(got, "Security-Scans") {
			t.Errorf("German notice = %q", got)
		}
	})
}
