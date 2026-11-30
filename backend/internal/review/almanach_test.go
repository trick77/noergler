package review

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"log/slog"
	"strings"
	"testing"

	"github.com/trick77/noergler/internal/config"
	"github.com/trick77/noergler/internal/inference"
	"github.com/trick77/noergler/internal/store"
	"github.com/trick77/noergler/internal/webhook"
)

func goodNoteResult() inference.AlmanachNoteResult {
	s := "Der Adapter liest den Mandanten aus der Kopfzeile."
	return inference.AlmanachNoteResult{
		Outcome: inference.OutcomeOK,
		Note: inference.AlmanachNote{
			Summary: &s, ChangeKind: "bugfix",
			Bugfix:     &inference.AlmanachBugfix{Symptom: "Falscher Mandant.", Cause: "Stiller Rückfall.", CauseKind: "input_validation"},
			Components: []inference.AlmanachItem{{Name: "Datei-Adapter", Text: "Liest Sammeldateien, Grösse egal.", Files: []string{"intake/file/reader.go"}}},
		},
		Cost: inference.CallCost{Answered: true, Model: "m"},
	}
}

// withAlmanach turns the feed on for the harness and gives the fake model
// a note to answer with.
func withAlmanach(h *harness) {
	h.al.enabled = true
	h.llm.note = goodNoteResult()
}

// After a review posts, one more turn continues its conversation: the same
// prompt, the model's review answer, the note instruction. The note lands
// in the store with the run id, the ticket and the posted-findings facts;
// the call is recorded in Almanach's ledger, not the PR's; and the review
// was posted before the spawned call ran.
func TestAlmanachNoteFollowsTheReview(t *testing.T) {
	h := newHarness(t, withAlmanach)
	h.llm.review.Raw = `{"overview":"the answer"}`
	sched := &deferredScheduler{}
	if !h.r.ReviewPullRequestStaged(context.Background(), prPayload(webhook.EventOpened), "platform", false, sched) {
		t.Fatal("not handed off")
	}
	sched.finish()
	if len(sched.spawned) != 1 || sched.spawned[0].name != "almanach note" {
		t.Fatalf("spawned = %+v, want one almanach note", sched.spawned)
	}
	if len(h.llm.Notes) != 0 || len(h.st.Notes) != 0 {
		t.Fatal("the note call ran on the worker, before the spawn")
	}
	if len(h.bb.Posted) == 0 {
		t.Fatal("the review was not posted before the note was spawned")
	}

	sched.spawned[0].fn(sched.spawned[0].ctx)

	if len(h.llm.Notes) != 1 {
		t.Fatalf("note calls = %d, want 1", len(h.llm.Notes))
	}
	req := h.llm.Notes[0]
	if req.ReviewPrompt != h.llm.Reviews[0].Prompt || req.ReviewAnswer != `{"overview":"the answer"}` {
		t.Errorf("the note does not continue the review conversation: %+v", req)
	}
	if !strings.Contains(req.Instruction, "my-repo") || !strings.Contains(req.Instruction, "Swiss Standard German") {
		t.Errorf("instruction = %q", req.Instruction)
	}
	if req.PromptTokens <= h.llm.Reviews[0].PromptTokens {
		t.Errorf("note tokens %d must exceed the review's %d: the answer and the turn are counted", req.PromptTokens, h.llm.Reviews[0].PromptTokens)
	}
	if len(h.st.Notes) != 1 {
		t.Fatalf("notes stored = %d, want 1", len(h.st.Notes))
	}
	n := h.st.Notes[0]
	if n.RunID != 1 || n.ChangeKind != "bugfix" || n.ModelLabel != h.llm.Label() || n.TeamSlug != "payments" {
		t.Errorf("stored note = %+v", n)
	}
	var stored inference.AlmanachNote
	if err := json.Unmarshal(n.Note, &stored); err != nil || stored.Components[0].Text != "Liest Sammeldateien, Grösse egal." {
		t.Errorf("stored note json = %s (%v): Swiss spelling expected", n.Note, err)
	}
	if len(h.st.AlmanachCalls) != 1 || h.st.AlmanachCalls[0].NoteStatus != store.NoteWritten || h.st.AlmanachCalls[0].Outcome != "ok" {
		t.Errorf("call rows = %+v", h.st.AlmanachCalls)
	}
	if len(h.st.CommentCalls) != 0 {
		t.Error("the note call reached the PR's ledger")
	}
	if len(h.al.Emitted) != 0 {
		t.Error("a note was sent before the merge")
	}
}

// No almanach block, no call; a failed review, no call; a conversation
// that does not fit, no call and a log line.
func TestAlmanachNoteGates(t *testing.T) {
	t.Run("off", func(t *testing.T) {
		h := newHarness(t, nil)
		h.llm.review.Raw = "x"
		h.r.ReviewPullRequestStaged(context.Background(), prPayload(webhook.EventOpened), "platform", false, &inlineScheduler{})
		if len(h.llm.Notes) != 0 {
			t.Error("note call without an almanach block")
		}
	})
	t.Run("review failed", func(t *testing.T) {
		h := newHarness(t, withAlmanach)
		var buf bytes.Buffer
		h.r.log = slog.New(slog.NewTextHandler(&buf, nil))
		h.llm.review = inference.ReviewResult{Outcome: inference.OutcomeUnparseable, Review: inference.ParsedReview{Summary: inference.NewReviewSummary()}, Raw: "garbage"}
		h.r.ReviewPullRequestStaged(context.Background(), prPayload(webhook.EventOpened), "platform", false, &inlineScheduler{})
		if len(h.llm.Notes) != 0 {
			t.Error("note call after a failed review")
		}
		wantLogged(t, buf.String(), "PROJ/my-repo#42: almanach note skipped, review outcome unparseable")
	})
	t.Run("does not fit", func(t *testing.T) {
		h := newHarness(t, withAlmanach)
		h.llm.review.Raw = strings.Repeat("x", 4*(h.llm.window))
		h.r.ReviewPullRequestStaged(context.Background(), prPayload(webhook.EventOpened), "platform", false, &inlineScheduler{})
		if len(h.llm.Notes) != 0 {
			t.Error("note call over the fit ceiling")
		}
	})
}

// What the model sends back is checked, not trusted: a note over a cap or
// with a secret drops whole, an empty one is "nothing learned", an
// unparseable answer is invalid, no answer is no answer. Every outcome
// leaves a call row saying so, and only a standing note a row.
func TestAlmanachNoteStatuses(t *testing.T) {
	// Over the harness's total cap (6000): prose has no cap of its own.
	long := strings.Repeat("ä", 6001)
	cases := []struct {
		name   string
		tweak  func(*inference.AlmanachNoteResult)
		status string
		stored int
	}{
		{"too long", func(r *inference.AlmanachNoteResult) { r.Note.Components[0].Text = long }, inference.AlmanachTooLong, 0},
		{"secret", func(r *inference.AlmanachNoteResult) { r.Note.Components[0].Text = "aB3dE5fG7hI9jK1lM3nO5pQ7rS9tU" }, inference.AlmanachSecret, 0},
		{"invalid shape", func(r *inference.AlmanachNoteResult) { r.Note.ChangeKind = "feature" }, inference.AlmanachInvalid, 0},
		{"nothing learned", func(r *inference.AlmanachNoteResult) { r.Note = inference.AlmanachNote{ChangeKind: "chore"} }, inference.AlmanachNothingLearned, 0},
		{"unparseable", func(r *inference.AlmanachNoteResult) {
			*r = inference.AlmanachNoteResult{Outcome: inference.OutcomeUnparseable, Cost: inference.CallCost{Answered: true}}
		}, inference.AlmanachInvalid, 0},
		{"cut by the output limit", func(r *inference.AlmanachNoteResult) {
			*r = inference.AlmanachNoteResult{Outcome: inference.OutcomeUnparseable, Cut: true, Cost: inference.CallCost{Answered: true}}
		}, inference.AlmanachTooLong, 0},
		{"no answer", func(r *inference.AlmanachNoteResult) {
			*r = inference.AlmanachNoteResult{Outcome: inference.OutcomeTimedOut}
		}, inference.AlmanachNoAnswer, 0},
		{"written", func(*inference.AlmanachNoteResult) {}, store.NoteWritten, 1},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			h := newHarness(t, withAlmanach)
			h.llm.review.Raw = "x"
			c.tweak(&h.llm.note)
			h.r.ReviewPullRequestStaged(context.Background(), prPayload(webhook.EventOpened), "platform", false, &inlineScheduler{})
			if len(h.st.AlmanachCalls) != 1 || h.st.AlmanachCalls[0].NoteStatus != c.status {
				t.Fatalf("call rows = %+v, want one with status %q", h.st.AlmanachCalls, c.status)
			}
			if len(h.st.Notes) != c.stored {
				t.Errorf("notes stored = %d, want %d", len(h.st.Notes), c.stored)
			}
		})
	}
}

// A store that refuses the note is neither the model's fault nor a closed
// PR: the ledger says store_failed, and the call still has its row.
func TestStoreFaultOnTheNoteIsItsOwnStatus(t *testing.T) {
	h := newHarness(t, withAlmanach)
	h.llm.review.Raw = "x"
	h.st.noteErr = errors.New("db hiccup")
	h.r.ReviewPullRequestStaged(context.Background(), prPayload(webhook.EventOpened), "platform", false, &inlineScheduler{})
	if len(h.st.AlmanachCalls) != 1 || h.st.AlmanachCalls[0].NoteStatus != store.NoteStoreFailed {
		t.Fatalf("call rows = %+v, want one with status store_failed", h.st.AlmanachCalls)
	}
	if len(h.st.Notes) != 0 {
		t.Error("a note was recorded as written")
	}
}

// Two rounds of one PR can be on the pool at once; the first to finish
// must not make the merge believe the second is done.
func TestInflightCountsRounds(t *testing.T) {
	var s inflightSet
	k := store.PRKey{Project: "P", Repo: "r", PRID: 1}
	s.add(k)
	s.add(k)
	s.remove(k)
	if !s.has(k) {
		t.Fatal("one round finished, the other is still in flight")
	}
	s.remove(k)
	if s.has(k) {
		t.Fatal("both rounds finished")
	}
	s.remove(k)
	if s.has(k) {
		t.Fatal("a stray remove must not go negative")
	}
}

// panickingNoteLLM is the fake model with a note call that panics.
type panickingNoteLLM struct{ *fakeLLM }

func (panickingNoteLLM) AlmanachNote(context.Context, inference.AlmanachNoteRequest) inference.AlmanachNoteResult {
	panic("gateway blew up")
}

// panickingCallStore is the fake store with a call ledger write that
// panics: the note row is already there.
type panickingCallStore struct{ *fakeStore }

func (panickingCallStore) InsertAlmanachCall(context.Context, store.AlmanachCall) error {
	panic("ledger blew up")
}

// A round that panics on the pool (which recovers it) still lands: it
// leaves the flight, else every later merge would defer its emit to it
// forever, and it sends the note a merge already deferred to it.
func TestPanickedRoundStillLands(t *testing.T) {
	for _, c := range []struct {
		name  string
		panic func(*harness)
		emits int
	}{
		{"before the note row", func(h *harness) { h.r.llm = panickingNoteLLM{h.llm} }, 0},
		{"after the note row", func(h *harness) { h.r.store = panickingCallStore{h.st} }, 1},
	} {
		t.Run(c.name, func(t *testing.T) {
			h := newHarness(t, withAlmanach)
			h.llm.review.Raw = "x"
			sched := &deferredScheduler{}
			h.r.ReviewPullRequestStaged(context.Background(), prPayload(webhook.EventOpened), "platform", false, sched)
			sched.finish()
			if len(sched.spawned) != 1 {
				t.Fatalf("spawned = %+v, want one almanach note", sched.spawned)
			}
			h.r.HandlePRMerged(context.Background(), prPayload(webhook.EventMerged))
			if len(h.st.Finalized) != 1 || len(h.al.Emitted) != 0 {
				t.Fatal("the merge did not finalize and defer its emit to the round")
			}

			c.panic(h)
			func() {
				defer func() {
					if recover() == nil {
						t.Fatal("the note round did not panic")
					}
				}()
				sched.spawned[0].fn(sched.spawned[0].ctx)
			}()

			if len(h.al.Emitted) != c.emits {
				t.Errorf("emitted %d notes, want %d", len(h.al.Emitted), c.emits)
			}
			h.r.almanachInflight.mu.Lock()
			left := len(h.r.almanachInflight.keys)
			h.r.almanachInflight.mu.Unlock()
			if left != 0 {
				t.Errorf("%d PRs still in flight after the round panicked", left)
			}
		})
	}
}

// A round that finds its PR merged sends its own note and nothing else:
// the team's catch-up drain is the merge's job on the worker, not the
// pool's.
func TestRoundEmitsOnlyItsOwnNote(t *testing.T) {
	h := newHarness(t, withAlmanach)
	h.llm.review.Raw = "x"
	h.al.refuse = true
	h.r.ReviewPullRequestStaged(context.Background(), prPayload(webhook.EventOpened), "platform", false, &inlineScheduler{})
	h.r.HandlePRMerged(context.Background(), prPayload(webhook.EventMerged))
	h.al.refuse = false
	h.al.Emitted = nil

	second := prPayload(webhook.EventOpened)
	second.PullRequest.ID = 43
	sched := &deferredScheduler{}
	h.r.ReviewPullRequestStaged(context.Background(), second, "platform", false, sched)
	sched.finish()
	merged := prPayload(webhook.EventMerged)
	merged.PullRequest.ID = 43
	h.r.HandlePRMerged(context.Background(), merged)
	if len(h.al.Emitted) != 0 {
		t.Fatalf("the merge emitted while the note was in flight: %+v", h.al.Emitted)
	}
	sched.spawned[0].fn(sched.spawned[0].ctx)
	if len(h.al.Emitted) != 1 || h.al.Emitted[0].PRID != 43 {
		t.Errorf("emitted = %+v, want PR 43 alone; PR 42 waits for the next merge", h.al.Emitted)
	}
}

// A repo the team gave up while the note call ran gets no row: the spawned
// writer re-asks ownership, as post does.
func TestAlmanachNoteReasksOwnership(t *testing.T) {
	h := newHarness(t, withAlmanach)
	h.llm.review.Raw = "x"
	sched := &deferredScheduler{}
	h.r.ReviewPullRequestStaged(context.Background(), prPayload(webhook.EventOpened), "platform", false, sched)
	sched.finish()
	h.r.owns = func(string, string) bool { return false }
	sched.spawned[0].fn(sched.spawned[0].ctx)
	if len(h.st.Notes) != 0 {
		t.Error("a note was written for a repo the team no longer claims")
	}
}

// The merge stamps the note final and sends the team's pending notes on,
// with the team's claims for the project; Almanach's 2xx marks the round
// emitted; a redelivered merge sends nothing again. No model call.
func TestMergedFinalizesAndEmitsTheNote(t *testing.T) {
	h := newHarness(t, withAlmanach)
	h.llm.review.Raw = "x"
	h.r.team = func() *config.Team {
		return &config.Team{Projects: []config.ProjectScope{{Key: "PROJ"}, {Key: "OTHER", Repos: []string{"x"}}}}
	}
	h.r.ReviewPullRequestStaged(context.Background(), prPayload(webhook.EventOpened), "platform", false, &inlineScheduler{})
	if len(h.st.Notes) != 1 {
		t.Fatalf("notes = %d", len(h.st.Notes))
	}
	calls := len(h.llm.Notes)

	p := prPayload(webhook.EventMerged)
	p.PullRequest.Properties = &webhook.Properties{MergeCommit: &webhook.MergeCommit{ID: "merge1"}}
	h.r.HandlePRMerged(context.Background(), p)

	if len(h.st.Finalized) != 1 || h.st.Finalized[0].MergeCommit != "merge1" || h.st.Finalized[0].SourceCommit != "src1" {
		t.Fatalf("finalized = %+v", h.st.Finalized)
	}
	if len(h.al.Emitted) != 1 {
		t.Fatalf("emitted = %d, want 1", len(h.al.Emitted))
	}
	got := h.al.Emitted[0]
	if got.PRKey != "PROJ/my-repo#42" || got.MergeCommitSHA != "merge1" || got.ChangeKind != "bugfix" || got.RunID != 1 {
		t.Errorf("note = %+v", got)
	}
	if len(got.Claims) != 1 || got.Claims[0].ProjectKey != "PROJ" || got.Claims[0].RepoSlug != "" {
		t.Errorf("claims = %+v, want the whole-project claim on PROJ", got.Claims)
	}
	if len(h.st.EmittedRuns) != 1 || h.st.EmittedRuns[0] != got.RunID {
		t.Errorf("emitted stamp = %v, want the sent run id", h.st.EmittedRuns)
	}
	if len(h.llm.Notes) != calls {
		t.Error("the merge made a model call")
	}

	h.r.HandlePRMerged(context.Background(), p)
	if len(h.al.Emitted) != 1 {
		t.Error("a redelivered merge sent the note again")
	}
}

// Almanach refusing a note leaves it pending; the team's next merge sends
// it along with the new one, oldest first.
func TestRefusedNoteGoesWithTheNextMerge(t *testing.T) {
	h := newHarness(t, withAlmanach)
	h.llm.review.Raw = "x"
	h.al.refuse = true
	first := prPayload(webhook.EventOpened)
	h.r.ReviewPullRequestStaged(context.Background(), first, "platform", false, &inlineScheduler{})
	h.r.HandlePRMerged(context.Background(), prPayload(webhook.EventMerged))
	if len(h.al.Emitted) != 1 || len(h.st.EmittedRuns) != 0 {
		t.Fatalf("refused note: emitted %d stamped %v", len(h.al.Emitted), h.st.EmittedRuns)
	}

	h.al.refuse = false
	second := prPayload(webhook.EventOpened)
	second.PullRequest.ID = 43
	h.r.ReviewPullRequestStaged(context.Background(), second, "platform", false, &inlineScheduler{})
	merged := prPayload(webhook.EventMerged)
	merged.PullRequest.ID = 43
	h.r.HandlePRMerged(context.Background(), merged)
	if len(h.al.Emitted) != 3 || h.al.Emitted[1].PRID != 42 || h.al.Emitted[2].PRID != 43 {
		t.Fatalf("emitted = %+v, want the old note first, then the new", h.al.Emitted)
	}
	if len(h.st.EmittedRuns) != 2 {
		t.Errorf("stamped = %v, want both", h.st.EmittedRuns)
	}
}

// A merge that lands while this PR's note call is still in flight stamps
// the row and leaves the emit to the round: the newer note is seconds away,
// and it sends itself once it sees the stamp.
func TestMergeDuringTheNoteCallDefersTheEmit(t *testing.T) {
	h := newHarness(t, withAlmanach)
	h.llm.review.Raw = "x"
	sched := &deferredScheduler{}
	h.r.ReviewPullRequestStaged(context.Background(), prPayload(webhook.EventOpened), "platform", false, sched)
	sched.finish()

	h.r.HandlePRMerged(context.Background(), prPayload(webhook.EventMerged))
	if len(h.st.Finalized) != 1 {
		t.Fatal("the merge did not finalize")
	}
	if len(h.al.Emitted) != 0 {
		t.Fatal("the merge emitted while the note was in flight")
	}

	sched.spawned[0].fn(sched.spawned[0].ctx)
	if len(h.al.Emitted) != 1 || len(h.st.EmittedRuns) != 1 {
		t.Errorf("the round did not emit the finalized note: emitted %d stamped %v", len(h.al.Emitted), h.st.EmittedRuns)
	}
}

// Declined and deleted forget the note; the store keeps a final one.
func TestDeclinedAndDeletedDropTheNote(t *testing.T) {
	for _, ev := range []string{webhook.EventDeclined, webhook.EventDeleted} {
		h := newHarness(t, withAlmanach)
		p := prPayload(ev)
		if ev == webhook.EventDeclined {
			h.r.HandlePRDeclined(context.Background(), p)
		} else {
			h.r.HandlePRDeleted(context.Background(), p)
		}
		if h.st.NoteDeletes != 1 {
			t.Errorf("%s: DeleteAlmanachNote called %d times, want 1", ev, h.st.NoteDeletes)
		}
		if len(h.llm.Notes) != 0 || len(h.al.Emitted) != 0 {
			t.Errorf("%s: a call or an emit on a closed PR", ev)
		}
	}
	h := newHarness(t, nil)
	h.r.HandlePRDeclined(context.Background(), prPayload(webhook.EventDeclined))
	if h.st.NoteDeletes != 0 {
		t.Error("a team without almanach touched the notes table")
	}
}

// A merge says what it has for Almanach, so an empty Almanach after a merge
// is readable from noergler's log: never reviewed, no note written, the
// note final, already sent.
func TestMergeLogsWhatItHasForAlmanach(t *testing.T) {
	merge := func(h *harness) string {
		var buf bytes.Buffer
		h.r.log = slog.New(slog.NewTextHandler(&buf, nil))
		h.r.HandlePRMerged(context.Background(), prPayload(webhook.EventMerged))
		return buf.String()
	}
	t.Run("never reviewed", func(t *testing.T) {
		h := newHarness(t, withAlmanach)
		wantLogged(t, merge(h), "PROJ/my-repo#42: no almanach note, no PR row (never reviewed, or purged)")
		if len(h.st.Finalized) != 0 || len(h.al.Emitted) != 0 {
			t.Error("a merge noergler never reviewed left a stub or sent a note")
		}
	})
	t.Run("no note written", func(t *testing.T) {
		h := newHarness(t, withAlmanach)
		h.llm.review.Raw = "x"
		h.llm.note = inference.AlmanachNoteResult{Outcome: inference.OutcomeError, Err: errors.New("boom")}
		h.r.ReviewPullRequestStaged(context.Background(), prPayload(webhook.EventOpened), "platform", false, &inlineScheduler{})
		wantLogged(t, merge(h), "PROJ/my-repo#42: almanach note final without a note, nothing to send")
		if len(h.al.Emitted) != 0 {
			t.Error("a stub was sent")
		}
	})
	t.Run("final, then already sent", func(t *testing.T) {
		h := newHarness(t, withAlmanach)
		h.llm.review.Raw = "x"
		h.r.ReviewPullRequestStaged(context.Background(), prPayload(webhook.EventOpened), "platform", false, &inlineScheduler{})
		// The closing quote ends the text handler's msg: "final" alone,
		// not the "final without a note" line.
		wantLogged(t, merge(h), `PROJ/my-repo#42: almanach note final"`)
		wantLogged(t, merge(h), "PROJ/my-repo#42: almanach note already sent")
	})
	t.Run("refused, then redelivered", func(t *testing.T) {
		h := newHarness(t, withAlmanach)
		h.llm.review.Raw = "x"
		h.al.refuse = true
		h.r.ReviewPullRequestStaged(context.Background(), prPayload(webhook.EventOpened), "platform", false, &inlineScheduler{})
		wantLogged(t, merge(h), "PROJ/my-repo#42: almanach note not sent (refused or behind older notes), left for the next merge")
		h.al.refuse = false
		if logs := merge(h); strings.Contains(logs, "not sent") {
			t.Errorf("a sent note logged as unsent:\n%s", logs)
		}
		if len(h.st.EmittedRuns) != 1 {
			t.Errorf("stamped = %v, want the redelivery to send it", h.st.EmittedRuns)
		}
	})
	t.Run("finalize fault", func(t *testing.T) {
		h := newHarness(t, withAlmanach)
		h.llm.review.Raw = "x"
		h.r.ReviewPullRequestStaged(context.Background(), prPayload(webhook.EventOpened), "platform", false, &inlineScheduler{})
		h.st.failAll = true
		logs := merge(h)
		wantLogged(t, logs, "PROJ/my-repo#42: almanach note not final, FinalizeAlmanachNote failed")
		if strings.Contains(logs, "no PR row") {
			t.Errorf("a store fault read as a missing PR row:\n%s", logs)
		}
	})
	t.Run("merged during a round that writes nothing", func(t *testing.T) {
		h := newHarness(t, withAlmanach)
		h.llm.review.Raw = "x"
		h.llm.note = inference.AlmanachNoteResult{Outcome: inference.OutcomeError, Err: errors.New("boom")}
		sched := &deferredScheduler{}
		h.r.ReviewPullRequestStaged(context.Background(), prPayload(webhook.EventOpened), "platform", false, sched)
		sched.finish()
		merge(h)
		var buf bytes.Buffer
		h.r.log = slog.New(slog.NewTextHandler(&buf, nil))
		sched.spawned[0].fn(sched.spawned[0].ctx)
		wantLogged(t, buf.String(), "PROJ/my-repo#42: merged without an almanach note, nothing to send")
	})
}

// A store fault on the rollup claim is its own line, never the "already
// emitted or nothing billed" skip: the rollup is lost, not redundant.
func TestRollupClaimFaultIsNotASkip(t *testing.T) {
	h := newHarness(t, nil)
	var buf bytes.Buffer
	h.r.log = slog.New(slog.NewTextHandler(&buf, nil))
	h.st.failAll = true
	h.r.HandlePRMerged(context.Background(), prPayload(webhook.EventMerged))
	logs := buf.String()
	wantLogged(t, logs, "PROJ/my-repo#42: rollup not emitted, ClaimRollup failed")
	if strings.Contains(logs, "already emitted or nothing billed") {
		t.Errorf("a store fault read as a skip:\n%s", logs)
	}
}

// A round whose note sits past the oldest almanachDrain pending notes sends
// nothing and says so: the next merge's drain takes it.
func TestRoundNotInTheDrainSaysSo(t *testing.T) {
	h := newHarness(t, withAlmanach)
	h.llm.review.Raw = "x"
	h.al.refuse = true
	for id := 1; id <= almanachDrain; id++ {
		open, merged := prPayload(webhook.EventOpened), prPayload(webhook.EventMerged)
		open.PullRequest.ID, merged.PullRequest.ID = id, id
		h.r.ReviewPullRequestStaged(context.Background(), open, "platform", false, &inlineScheduler{})
		h.r.HandlePRMerged(context.Background(), merged)
	}
	h.al.refuse = false
	h.al.Emitted = nil

	sched := &deferredScheduler{}
	h.r.ReviewPullRequestStaged(context.Background(), prPayload(webhook.EventOpened), "platform", false, sched)
	sched.finish()
	h.r.HandlePRMerged(context.Background(), prPayload(webhook.EventMerged))
	var buf bytes.Buffer
	h.r.log = slog.New(slog.NewTextHandler(&buf, nil))
	sched.spawned[0].fn(sched.spawned[0].ctx)
	if len(h.al.Emitted) != 0 {
		t.Fatalf("emitted = %+v, want nothing: the note is past the drain", h.al.Emitted)
	}
	wantLogged(t, buf.String(), "PROJ/my-repo#42: almanach note not in this drain (behind older notes or already sent), nothing sent")
}

// A note Almanach answers "ignored" is marked sent, never resent, and
// marked ignored: the Teams page counts it.
func TestIgnoredNoteIsMarkedIgnored(t *testing.T) {
	h := newHarness(t, withAlmanach)
	h.llm.review.Raw = "x"
	h.al.ignore = true
	h.r.ReviewPullRequestStaged(context.Background(), prPayload(webhook.EventOpened), "platform", false, &inlineScheduler{})
	h.r.HandlePRMerged(context.Background(), prPayload(webhook.EventMerged))
	if len(h.st.EmittedRuns) != 1 || len(h.st.IgnoredRuns) != 1 || h.st.IgnoredRuns[0] != h.st.EmittedRuns[0] {
		t.Fatalf("emitted %v ignored %v, want the one run both", h.st.EmittedRuns, h.st.IgnoredRuns)
	}
	h.r.HandlePRMerged(context.Background(), prPayload(webhook.EventMerged))
	if len(h.al.Emitted) != 1 {
		t.Errorf("an ignored note was sent again: %d sends", len(h.al.Emitted))
	}
}
