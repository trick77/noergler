package review

import (
	"context"
	"errors"
	"strings"
	"testing"

	"github.com/trick77/noergler/internal/bitbucket"
	"github.com/trick77/noergler/internal/inference"
	"github.com/trick77/noergler/internal/lang"
	"github.com/trick77/noergler/internal/prompts"
	"github.com/trick77/noergler/internal/store"
	"github.com/trick77/noergler/internal/webhook"
)

func anchored(id int, author, text, path string, line int) *bitbucket.Comment {
	c := &bitbucket.Comment{ID: id, Text: text, Anchor: &bitbucket.CommentAnchor{Path: path, Line: line, FileType: "TO"}}
	c.Author.Name = author
	return c
}

// A question on a line of code keeps that line with noergler's answer, the
// cheapest way: its own (one fetch, a root), its parent's, or the answer
// it replies to.
func TestQAAnswerKeepsTheQuestionsLine(t *testing.T) {
	want := &store.BotReplyAnchor{Path: "a.go", Line: 2, Commit: "src1"}
	for name, setup := range map[string]func(*harness, *webhook.Payload){
		"root question": func(h *harness, _ *webhook.Payload) {
			h.bb.comments[77] = anchored(77, "alice", "@noergler thread-safe?", "a.go", 2)
		},
		"reply to an inline root": func(h *harness, p *webhook.Payload) {
			h.bb.comments[41] = anchored(41, "bob", "is this right?", "a.go", 2)
			p.CommentParentID = 41
		},
		"under noergler's answer": func(h *harness, p *webhook.Payload) {
			bot := &bitbucket.Comment{ID: 950, Text: "Use a mutex."}
			bot.Author.Name = "noergler"
			h.bb.comments[950] = bot
			h.st.botReplies = map[int]*store.BotReply{950: {CommentID: 950, Kind: store.BotReplyAnswer,
				Anchor: &store.BotReplyAnchor{Path: "a.go", Line: 2, Commit: "src1"}}}
			p.CommentParentID = 950
		},
	} {
		t.Run(name, func(t *testing.T) {
			h := newHarness(t, nil)
			h.r.mentionTmpl = prompts.Mention
			h.llm.mention = inference.MentionResult{Outcome: inference.OutcomeOK, Answer: "Yes."}
			p := mentionPayload("@noergler why?", "alice")
			setup(h, p)

			h.r.HandleMention(context.Background(), p, "platform", &inlineScheduler{})

			last := h.st.BotReplies[len(h.st.BotReplies)-1]
			if last.Anchor == nil || *last.Anchor != *want {
				t.Errorf("answer kept %+v, want %+v", last.Anchor, want)
			}
			if pr := h.llm.Mentions[0].Prompt; !strings.Contains(pr, inference.ApplyOfferYes) || strings.Contains(pr, inference.ApplyOfferNo) {
				t.Errorf("a question on a code line was not allowed to offer the fix")
			}
		})
	}
	t.Run("old side or general", func(t *testing.T) {
		h := newHarness(t, nil)
		h.r.mentionTmpl = prompts.Mention
		h.llm.mention = inference.MentionResult{Outcome: inference.OutcomeOK, Answer: "Yes."}
		c := anchored(77, "alice", "q", "a.go", 2)
		c.Anchor.FileType = "FROM"
		h.bb.comments[77] = c

		h.r.HandleMention(context.Background(), mentionPayload("@noergler why?", "alice"), "platform", &inlineScheduler{})

		if a := h.st.BotReplies[len(h.st.BotReplies)-1].Anchor; a != nil {
			t.Errorf("an old-side line kept %+v", a)
		}
		// No line, no offer: "apply it" would only be told it cannot.
		if pr := h.llm.Mentions[0].Prompt; !strings.Contains(pr, inference.ApplyOfferNo) || strings.Contains(pr, inference.ApplyOfferYes) {
			t.Errorf("a question on no code line was allowed to offer the fix")
		}
	})
}

// answerHarness: alice, the PR author, replies "setz das um" under
// noergler's Q&A answer 950 on a.go:2, and the model reads it as `apply`.
func answerHarness(t *testing.T) (*harness, *webhook.Payload) {
	t.Helper()
	h := newHarness(t, nil)
	h.r.mentionTmpl = prompts.Mention
	h.st.languages = map[string]lang.Lang{"alice": lang.EN}
	bot := &bitbucket.Comment{ID: 950, Text: "Validate the input in new()."}
	bot.Author.Name = "noergler"
	h.bb.comments[950] = bot
	h.st.botReplies = map[int]*store.BotReply{950: {CommentID: 950, Kind: store.BotReplyAnswer,
		Anchor: &store.BotReplyAnchor{Path: "a.go", Line: 2, Commit: "src1"}}}
	h.llm.mention = inference.MentionResult{Outcome: inference.OutcomeOK, Answer: "On it.", Apply: true}
	h.llm.fix = inference.FindingFixResult{Outcome: inference.OutcomeOK, Fix: inference.FindingFix{
		Feasible: true, Old: "func new() {}", New: "func new() { validate() }", CommitSubject: "validate the input",
	}, Cost: inference.CallCost{NanoUSD: ptri(2_000_000), Answered: true}}
	p := mentionPayload("gute Idee, setz das um", "alice")
	p.CommentParentID = 950
	return h, p
}

func TestApplyQAAnswerCommits(t *testing.T) {
	h, p := answerHarness(t)

	h.r.HandleMention(context.Background(), p, "platform", &inlineScheduler{})

	if len(h.llm.Mentions) != 1 || h.llm.Mentions[0].Fix == nil ||
		!strings.Contains(h.llm.Mentions[0].Fix.Prompt, "Validate the input in new().") {
		t.Fatalf("want one Q&A call carrying the fix of the answer, got %+v", h.llm.Mentions)
	}
	if len(h.bb.Edits) != 1 || h.bb.Edits[0].Content != "package a\nfunc new() { validate() }\n" ||
		!strings.HasSuffix(h.bb.Edits[0].Message, "commentId=950") {
		t.Fatalf("edits = %+v", h.bb.Edits)
	}
	if len(h.bb.Replies) != 1 || !strings.Contains(h.bb.Replies[0].Text, "Applied in") || strings.Contains(h.bb.Replies[0].Text, "On it.") {
		t.Errorf("replies = %+v, want code's confirmation, not the model's sentence", h.bb.Replies)
	}
	if len(h.st.Fixes) != 1 || h.st.Fixes[0] != (store.FindingFix{AnswerCommentID: 950, TeamSlug: "platform", Outcome: store.FixCommitted, CommitSHA: "c0ffee1234567890"}) {
		t.Errorf("fixes = %+v", h.st.Fixes)
	}
	// The confirmation is about answer 950 and keeps its line: "apply it"
	// under it is answer 950 again ("already applied").
	if last := h.st.BotReplies[len(h.st.BotReplies)-1]; last.Source != 950 || last.Anchor == nil {
		t.Errorf("confirmation kept %+v", last)
	}
	kinds := []string{}
	for _, c := range h.st.CommentCalls {
		kinds = append(kinds, c.Kind)
	}
	if strings.Join(kinds, ",") != "fix" {
		t.Errorf("recorded calls = %v, want the fix (the fake Q&A has no rounds)", kinds)
	}
}

// Only the PR author may have it applied; anyone else is told so, no call
// is paid and nothing is recorded (user, 2026-11-13).
func TestApplyQAAnswerOnlyForThePRAuthor(t *testing.T) {
	h, p := answerHarness(t)
	p.Comment.Author.Name = "bob"
	h.st.languages = map[string]lang.Lang{"bob": lang.DE}

	h.r.HandleMention(context.Background(), p, "platform", &inlineScheduler{})

	if h.llm.Mentions[0].Fix != nil || len(h.bb.Edits) != 0 || len(h.st.Fixes) != 0 {
		t.Errorf("fix request %v, edits %d, fixes %d: want none", h.llm.Mentions[0].Fix != nil, len(h.bb.Edits), len(h.st.Fixes))
	}
	if len(h.bb.Replies) != 1 || !strings.Contains(h.bb.Replies[0].Text, "Umsetzen lasse ich mich nur vom PR-Autor") { //nolint:misspell // German
		t.Errorf("replies = %+v", h.bb.Replies)
	}
}

func TestApplyQAAnswerSaysWhyNot(t *testing.T) {
	for name, c := range map[string]struct {
		tweak func(*harness)
		say   string
		fixes int
	}{
		"no code line": {func(h *harness) { h.st.botReplies[950].Anchor = nil }, "not on a line of code", 1},
		"applied already": {func(h *harness) {
			h.st.Fixes = []store.FindingFix{{AnswerCommentID: 950, Outcome: store.FixCommitted, CommitSHA: "abcdef1234"}}
		}, "Already applied in `abcdef12`", 1},
		"no write permission": {func(h *harness) {
			h.bb.editErr = &bitbucket.StatusError{Method: "PUT", Path: "/browse/a.go", Status: 403}
		}, "no write permission", 1},
	} {
		t.Run(name, func(t *testing.T) {
			h, p := answerHarness(t)
			c.tweak(h)

			h.r.HandleMention(context.Background(), p, "platform", &inlineScheduler{})

			if len(h.bb.Replies) != 1 || !strings.Contains(h.bb.Replies[0].Text, c.say) {
				t.Errorf("replies = %+v, want %q", h.bb.Replies, c.say)
			}
			if len(h.st.Fixes) != c.fixes {
				t.Errorf("fixes = %+v", h.st.Fixes)
			}
		})
	}
}

// "apply it" under a reply of the fix flow (the not-author notice, a
// "please ask again") applies the answer that reply is about.
func TestApplyUnderAReplyAboutTheAnswer(t *testing.T) {
	h, p := answerHarness(t)
	notice := &bitbucket.Comment{ID: 960, Text: "Only the PR author can have me apply this."}
	notice.Author.Name = "noergler"
	h.bb.comments[960] = notice
	h.st.botReplies[960] = &store.BotReply{CommentID: 960, Kind: store.BotReplyAnswer, Source: 950,
		Anchor: h.st.botReplies[950].Anchor}
	p.CommentParentID = 960

	h.r.HandleMention(context.Background(), p, "platform", &inlineScheduler{})

	if len(h.bb.Edits) != 1 || !strings.Contains(h.llm.Mentions[0].Fix.Prompt, "Validate the input in new().") ||
		strings.Contains(h.llm.Mentions[0].Fix.Prompt, "Only the PR author") {
		t.Errorf("edits %d: want answer 950 applied, not the notice", len(h.bb.Edits))
	}
	if len(h.st.Fixes) != 1 || h.st.Fixes[0].AnswerCommentID != 950 {
		t.Errorf("fixes = %+v", h.st.Fixes)
	}
}

// The not-author notice is kept about the answer, so the author's "apply
// it" under it works (it says so).
func TestNotAuthorNoticeIsAboutTheAnswer(t *testing.T) {
	h, p := answerHarness(t)
	p.Comment.Author.Name = "bob"

	h.r.HandleMention(context.Background(), p, "platform", &inlineScheduler{})

	if last := h.st.BotReplies[len(h.st.BotReplies)-1]; last.Kind != store.BotReplyAnswer || last.Source != 950 || last.Anchor == nil {
		t.Errorf("notice kept %+v", last)
	}
	if len(h.bb.Replies) != 1 || !strings.Contains(h.bb.Replies[0].Text, "reply 'apply it' here") {
		t.Errorf("replies = %+v, want the hint", h.bb.Replies)
	}
}

// Off a code line the author's "apply it" could only be refused: the
// not-author notice points to no such reply.
func TestNotAuthorNoticeOffACodeLineGivesNoHint(t *testing.T) {
	h, p := answerHarness(t)
	h.st.botReplies[950].Anchor = nil
	p.Comment.Author.Name = "bob"

	h.r.HandleMention(context.Background(), p, "platform", &inlineScheduler{})

	if len(h.bb.Replies) != 1 || !strings.Contains(h.bb.Replies[0].Text, "Only the PR author can have me apply this.") ||
		strings.Contains(h.bb.Replies[0].Text, "apply it") {
		t.Errorf("replies = %+v, want the notice without the hint", h.bb.Replies)
	}
}

// `apply` where no Q&A answer of noergler's is replied to: the model's
// sentence (which may promise the change) is never posted.
func TestApplyElsewhereSaysWhyNot(t *testing.T) {
	h := newHarness(t, nil)
	h.r.mentionTmpl = prompts.Mention
	h.st.languages = map[string]lang.Lang{"alice": lang.EN}
	h.llm.mention = inference.MentionResult{Outcome: inference.OutcomeOK, Answer: "On it!", Apply: true}

	h.r.HandleMention(context.Background(), mentionPayload("@noergler apply it", "alice"), "platform", &inlineScheduler{})

	if len(h.bb.Replies) != 1 || strings.Contains(h.bb.Replies[0].Text, "On it!") ||
		!strings.Contains(h.bb.Replies[0].Text, "I can't apply that here.") {
		t.Errorf("replies = %+v", h.bb.Replies)
	}
}

// A question on one commit's diff keeps that commit's line, never head's.
func TestQuestionOnACommitDiffKeepsThatCommit(t *testing.T) {
	c := anchored(77, "alice", "q", "a.go", 2)
	c.Anchor.DiffType, c.Anchor.ToHash = "COMMIT", "old1"
	if a := usableAnchor(c, "src1"); a == nil || a.Commit != "old1" {
		t.Errorf("anchor = %+v, want commit old1", a)
	}
	c.Anchor.ToHash = ""
	if a := usableAnchor(c, "src1"); a != nil {
		t.Errorf("a commit diff without its hash kept %+v", a)
	}
	c.Anchor.DiffType = "EFFECTIVE"
	if a := usableAnchor(c, "src1"); a == nil || a.Commit != "src1" {
		t.Errorf("the PR diff's line = %+v, want head", a)
	}
	// Not yet drifted after a push: its own to-commit, not head.
	c.Anchor.ToHash = "old2"
	if a := usableAnchor(c, "src1"); a == nil || a.Commit != "old2" {
		t.Errorf("the PR diff's line with its hash = %+v, want old2", a)
	}
}

// A range thread's anchor.line is its last line: the flows take the
// range's first, from multilineMarker.startLine, where the finding sits.
func TestUsableAnchorTakesARangesStartLine(t *testing.T) {
	c := anchored(78, "alice", "q", "a.go", 18)
	c.Anchor.MultilineMarker = &bitbucket.MultilineMarker{StartLine: 12}
	if a := usableAnchor(c, "src1"); a == nil || a.Line != 12 {
		t.Errorf("anchor = %+v, want line 12", a)
	}
	c.Anchor.MultilineMarker.StartLine = 0
	if a := usableAnchor(c, "src1"); a == nil || a.Line != 18 {
		t.Errorf("anchor without a start = %+v, want line 18", a)
	}
}

// An unread "applied already?" never commits: fails closed, says so.
func TestApplyQAAnswerFailsClosedOnAnUnreadState(t *testing.T) {
	h, p := answerHarness(t)
	h.st.answerFixErr = errors.New("db down")

	h.r.HandleMention(context.Background(), p, "platform", &inlineScheduler{})

	if len(h.bb.Edits) != 0 || h.llm.Mentions[0].Fix != nil {
		t.Errorf("edits %d, fix request %v: want neither", len(h.bb.Edits), h.llm.Mentions[0].Fix != nil)
	}
	if len(h.bb.Replies) != 1 || !strings.Contains(h.bb.Replies[0].Text, "could not be read just now") {
		t.Errorf("replies = %+v", h.bb.Replies)
	}
}

// A notice under an apply request (a timeout) and an answer under a reply
// of the fix flow stay about the answer: "apply it" under them applies it.
func TestRepliesInTheFixFlowStayAboutTheAnswer(t *testing.T) {
	t.Run("timeout notice", func(t *testing.T) {
		h, p := answerHarness(t)
		h.llm.mention = inference.MentionResult{Outcome: inference.OutcomeTimedOut, Err: context.DeadlineExceeded}

		h.r.HandleMention(context.Background(), p, "platform", &inlineScheduler{})

		if last := h.st.BotReplies[len(h.st.BotReplies)-1]; last.Kind != store.BotReplyAnswer || last.Source != 950 {
			t.Errorf("notice kept %+v", last)
		}
	})
	t.Run("an explanation under the confirmation", func(t *testing.T) {
		h, p := answerHarness(t)
		confirm := &bitbucket.Comment{ID: 970, Text: "Applied in abc."}
		confirm.Author.Name = "noergler"
		h.bb.comments[970] = confirm
		h.st.botReplies[970] = &store.BotReply{CommentID: 970, Kind: store.BotReplyAnswer, Source: 950,
			Anchor: h.st.botReplies[950].Anchor}
		h.llm.mention = inference.MentionResult{Outcome: inference.OutcomeOK, Answer: "Because of X."}
		p.Comment.Text = "why that way?"
		p.CommentParentID = 970

		h.r.HandleMention(context.Background(), p, "platform", &inlineScheduler{})

		if last := h.st.BotReplies[len(h.st.BotReplies)-1]; last.Source != 950 || last.Anchor == nil {
			t.Errorf("explanation kept %+v, want it about answer 950", last)
		}
		// "apply it" under it applies answer 950, never this one: no offer.
		if !strings.Contains(h.llm.Mentions[0].Prompt, inference.ApplyOfferNo) ||
			strings.Contains(h.llm.Mentions[0].Prompt, inference.ApplyOfferYes) {
			t.Errorf("an answer under the fix flow was allowed to offer its own fix")
		}
	})
}

// Without `apply` it is a question like any other: answered, nothing
// committed, even though the fix was ready.
func TestQAAnswerWithoutApplyIsAQuestion(t *testing.T) {
	h, p := answerHarness(t)
	h.llm.mention.Apply = false
	h.llm.mention.Answer = "Because new() is public."

	h.r.HandleMention(context.Background(), p, "platform", &inlineScheduler{})

	if len(h.bb.Edits) != 0 || len(h.bb.Replies) != 1 || !strings.Contains(h.bb.Replies[0].Text, "Because new() is public.") {
		t.Errorf("edits %d, replies %+v", len(h.bb.Edits), h.bb.Replies)
	}
}
