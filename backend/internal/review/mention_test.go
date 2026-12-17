package review

import (
	"context"
	"strings"
	"testing"
	"time"

	"github.com/trick77/noergler/internal/bitbucket"
	"github.com/trick77/noergler/internal/inference"
	"github.com/trick77/noergler/internal/lang"
	"github.com/trick77/noergler/internal/prompts"
	"github.com/trick77/noergler/internal/render"
	"github.com/trick77/noergler/internal/store"
	"github.com/trick77/noergler/internal/webhook"
)

func mentionPayload(text, author string) *webhook.Payload {
	p := prPayload(webhook.EventCommentAdded)
	p.Comment = &webhook.Comment{ID: 77, Text: text, Author: webhook.User{Name: author}}
	return p
}

func TestMentionIgnoresOwnCommentAndNonOpenPR(t *testing.T) {
	// The gate matches the trigger case-insensitively, so the self check must
	// too: otherwise a BITBUCKET_USERNAME cased differently from Bitbucket's
	// name turns every bot notice (they all mention the bot) into a paid call.
	t.Run("the bot's own comment, cased differently", func(t *testing.T) {
		h := newHarness(t, nil)
		h.r.HandleMention(context.Background(), mentionPayload("@noergler review", "Noergler"), "platform", &inlineScheduler{})
		if len(h.llm.Reviews)+len(h.llm.Mentions) != 0 {
			t.Error("the bot must not answer itself")
		}
	})

	t.Run("a non-open PR", func(t *testing.T) {
		h := newHarness(t, nil)
		p := mentionPayload("@noergler what is this?", "alice")
		p.PullRequest.State = "MERGED"
		h.r.HandleMention(context.Background(), p, "platform", &inlineScheduler{})
		if len(h.llm.Reviews)+len(h.llm.Mentions) != 0 {
			t.Error("a mention on a non-open PR must be ignored")
		}
	})

	t.Run("an absent state is treated as open", func(t *testing.T) {
		h := newHarness(t, nil)
		p := mentionPayload("@noergler what is this?", "alice")
		p.PullRequest.State = ""
		h.r.HandleMention(context.Background(), p, "platform", &inlineScheduler{})
		if len(h.llm.Mentions) != 1 {
			t.Error("a payload without a state must still be answered")
		}
	})
}

// An empty question or a review keyword re-runs the review; anything else is
// answered as Q&A.
func TestMentionRouting(t *testing.T) {
	cases := []struct {
		text       string
		wantReview bool
	}{
		{"@noergler", true},
		{"@noergler review this", true},
		{"@noergler re-review", true},
		{"@noergler what does this do?", false},
	}
	for _, c := range cases {
		t.Run(c.text, func(t *testing.T) {
			h := newHarness(t, nil)
			h.r.HandleMention(context.Background(), mentionPayload(c.text, "alice"), "platform", &inlineScheduler{})

			if c.wantReview {
				if len(h.llm.Reviews) != 1 {
					t.Errorf("expected a full review, got %d reviews and %d mentions",
						len(h.llm.Reviews), len(h.llm.Mentions))
				}
				return
			}
			if len(h.llm.Mentions) != 1 {
				t.Errorf("expected a Q&A call, got %d reviews and %d mentions",
					len(h.llm.Reviews), len(h.llm.Mentions))
			}
		})
	}
}

func TestMentionReactivatesIgnoredPR(t *testing.T) {
	h := newHarness(t, nil)
	now := time.Now()
	h.st.skipState = &store.SkipState{IgnoredAt: &now}

	h.r.HandleMention(context.Background(), mentionPayload("@noergler what is this?", "alice"), "platform", &inlineScheduler{})

	if h.st.Reactived != 1 {
		t.Errorf("Reactivate called %d times, want 1", h.st.Reactived)
	}
}

func TestMentionQAPostsAThreadedReply(t *testing.T) {
	h := newHarness(t, nil)
	h.llm.mention = inference.MentionResult{Outcome: inference.OutcomeOK, Answer: "It locks the map."}

	h.r.HandleMention(context.Background(), mentionPayload("@noergler is the lock held?", "alice"), "platform", &inlineScheduler{})

	if len(h.bb.Replies) != 1 {
		t.Fatalf("expected one reply, got %d", len(h.bb.Replies))
	}
	if h.bb.Replies[0].Text != "It locks the map." {
		t.Errorf("reply = %q", h.bb.Replies[0].Text)
	}
	if h.bb.Replies[0].Line != 77 {
		t.Errorf("reply threaded under comment %d, want 77", h.bb.Replies[0].Line)
	}
	// Q&A writes nothing: no run row, no findings, no summary.
	if len(h.st.Runs) != 0 || len(h.bb.Posted) != 0 || len(h.bb.Inline) != 0 {
		t.Error("Q&A must not write a run row or post comments")
	}
	// The answer's own id is kept, so a plain reply under it finds the bot.
	if len(h.st.BotReplies) != 1 || h.st.BotReplies[0].Kind != store.BotReplyAnswer ||
		h.bb.comments[h.st.BotReplies[0].CommentID] == nil {
		t.Errorf("bot replies = %+v, want the posted answer's id as an answer", h.st.BotReplies)
	}
}

// A hard error posts nothing (OutcomeError).
func TestMentionQAErrorPostsNothing(t *testing.T) {
	h := newHarness(t, nil)
	h.llm.mention = inference.MentionResult{Outcome: inference.OutcomeError}
	h.r.HandleMention(context.Background(), mentionPayload("@noergler explain this", "alice"), "platform", &inlineScheduler{})
	if len(h.bb.Replies) != 0 {
		t.Errorf("an errored mention must not reply, got %q", h.bb.Replies[0].Text)
	}
}

// The mention prompt carries the question and the file group, and a mention
// review is recorded as a mention run rather than an auto one.
func TestMentionReviewIsRecordedAsAMentionRun(t *testing.T) {
	h := newHarness(t, nil)
	h.llm.review = okResultWith()

	h.r.HandleMention(context.Background(), mentionPayload("@noergler review", "alice"), "platform", &inlineScheduler{})

	if len(h.st.Runs) != 1 {
		t.Fatalf("expected one run row, got %d", len(h.st.Runs))
	}
	if h.st.Runs[0].Kind != store.RunMention {
		t.Errorf("run kind = %q, want %q", h.st.Runs[0].Kind, store.RunMention)
	}
}

func TestMentionPromptCarriesTheQuestion(t *testing.T) {
	h := newHarness(t, nil)
	h.llm.mention = inference.MentionResult{Outcome: inference.OutcomeOK, Answer: "answer"}

	h.r.HandleMention(context.Background(), mentionPayload("@noergler why is a.go locked?", "alice"), "platform", &inlineScheduler{})

	if len(h.llm.Mentions) != 1 {
		t.Fatalf("expected one mention call, got %d", len(h.llm.Mentions))
	}
	prompt := h.llm.Mentions[0].Prompt
	if !strings.Contains(prompt, "why is a.go locked?") {
		t.Errorf("prompt is missing the question: %q", prompt)
	}
	if !strings.Contains(prompt, "a.go") {
		t.Errorf("prompt is missing the file group: %q", prompt)
	}
}

// Every round of a Q&A tool loop is recorded as a question call under the
// comment it answers; the rows sum to the loop's total.
func TestMentionQARecordsEveryRound(t *testing.T) {
	h := newHarness(t, nil)
	a, b := int64(1_000_000), int64(3_000_000)
	h.llm.mention = inference.MentionResult{Outcome: inference.OutcomeOK, Answer: "ok",
		Rounds: []inference.CallCost{{Answered: true, NanoUSD: &a}, {Answered: true, NanoUSD: &b}}}

	h.r.HandleMention(context.Background(), mentionPayload("@noergler why?", "alice"), "platform", &inlineScheduler{})

	if len(h.st.CommentCalls) != 2 {
		t.Fatalf("comment calls = %+v, want one per round", h.st.CommentCalls)
	}
	for _, c := range h.st.CommentCalls {
		if c.Kind != store.CallQuestion || c.CommentID != 77 {
			t.Errorf("call = %+v, want a question under comment 77", c)
		}
	}
	if total, _ := h.st.PRCost(context.Background(), store.PRKey{}); total == nil || *total != a+b {
		t.Errorf("PR cost = %v, want the rounds summed", total)
	}
}

// At the cap a question gets no answer and no gateway call: the PR gets the
// cap banner, its one notice (decided: a mention no longer overrides the
// cap).
func TestMentionQAStopsAtTheCap(t *testing.T) {
	h := newHarness(t, nil)
	h.st.prCost = ptri(6_000_000_000)

	h.r.HandleMention(context.Background(), mentionPayload("@noergler is the lock held?", "alice"), "platform", &inlineScheduler{})

	if len(h.llm.Mentions) != 0 || len(h.bb.Replies) != 0 {
		t.Errorf("calls = %d, replies = %d: want neither at the cap", len(h.llm.Mentions), len(h.bb.Replies))
	}
	if len(h.bb.Posted) != 1 || !strings.Contains(h.bb.Posted[0].Text, "Cost limit exceeded") {
		t.Errorf("want the cap banner, got %+v", h.bb.Posted)
	}
}

// A summary that already carries the cap banner is left alone: no second
// Bitbucket write per refused comment, and a blocked push's "not reviewed"
// sentence stays.
func TestCapBannerIsWrittenOnce(t *testing.T) {
	h := newHarness(t, nil)
	h.st.prCost = ptri(6_000_000_000)
	body := render.CostLimitBanner(lang.EN, 6, 5, true) + "\n\nsummary"
	h.st.summary = &store.SummaryComment{ID: 900, Version: 1}
	h.bb.comments = map[int]*bitbucket.Comment{900: {ID: 900, Version: 1, Text: body}}

	h.r.HandleMention(context.Background(), mentionPayload("@noergler why?", "alice"), "platform", &inlineScheduler{})

	if len(h.bb.Updates) != 0 || len(h.bb.Posted) != 0 {
		t.Errorf("updates = %d, posts = %d: the banner was there already", len(h.bb.Updates), len(h.bb.Posted))
	}
}

// A Q&A on a PR never reviewed writes its row first, keeping any pointer, so
// its calls are counted and capped from the first one on.
func TestMentionQAWritesThePRRow(t *testing.T) {
	h := newHarness(t, nil)
	h.llm.mention = inference.MentionResult{Outcome: inference.OutcomeOK, Answer: "ok"}

	h.r.HandleMention(context.Background(), mentionPayload("@noergler why?", "alice"), "platform", &inlineScheduler{})

	if len(h.st.Upserts) != 1 || !h.st.Upserts[0].KeepPointer || h.st.Upserts[0].LastReviewedCommit != nil {
		t.Errorf("upserts = %+v, want one that keeps the pointer", h.st.Upserts)
	}
}

// A mention replying to someone's comment carries that comment, its author
// and where it sits, so "answer Peter's question" has the question; the
// answer then names no one.
func TestMentionCarriesTheRepliedToComment(t *testing.T) {
	h := newHarness(t, nil)
	h.r.mentionTmpl = prompts.Mention
	h.r.displayName = defaultNameRE
	h.llm.mention = inference.MentionResult{Outcome: inference.OutcomeOK, Answer: "Three retries cap the backoff."}
	parent := &bitbucket.Comment{ID: 41, Text: "Why is the retry loop capped at 3?",
		Anchor: &bitbucket.CommentAnchor{Path: "a.go", Line: 2}}
	parent.Author.Name, parent.Author.DisplayName = "pmuster", "Muster Peter (PMU)"
	h.bb.comments[41] = parent
	p := mentionPayload("@noergler can you answer Peter's question?", "jsaner")
	p.Comment.Author.DisplayName = "Saner Jan (SJH)"
	p.CommentParentID = 41

	h.r.HandleMention(context.Background(), p, "platform", &inlineScheduler{})

	if len(h.llm.Mentions) != 1 {
		t.Fatalf("expected one mention call, got %d", len(h.llm.Mentions))
	}
	prompt := h.llm.Mentions[0].Prompt
	for _, want := range []string{"Author: Muster Peter (PMU)", "Location: a.go:2", "Why is the retry loop capped at 3?",
		"## The developer's first name\n\n_Unknown._"} {
		if !strings.Contains(prompt, want) {
			t.Errorf("prompt lacks %q:\n%s", want, prompt)
		}
	}
	if len(h.bb.Replies) != 1 || h.bb.Replies[0].Line != 77 {
		t.Fatalf("replies = %+v, want one under the mention", h.bb.Replies)
	}
}

// No parent to show: top-level, under the summary, or unreadable. The Q&A
// runs as before.
func TestMentionWithoutARepliedToComment(t *testing.T) {
	for name, c := range map[string]struct {
		parent  int
		summary bool
		fetched bool
	}{
		"summary":     {parent: 555, summary: true},
		"fetch fails": {parent: 41, fetched: true},
	} {
		t.Run(name, func(t *testing.T) {
			h := newHarness(t, nil)
			h.r.mentionTmpl = prompts.Mention
			if c.summary {
				h.st.skipState = &store.SkipState{Summary: &store.SummaryComment{ID: 555, Version: 1}}
			}
			h.llm.mention = inference.MentionResult{Outcome: inference.OutcomeOK, Answer: "ok"}
			p := mentionPayload("@noergler why?", "alice")
			p.CommentParentID = c.parent

			h.r.HandleMention(context.Background(), p, "platform", &inlineScheduler{})

			if len(h.llm.Mentions) != 1 || !strings.Contains(h.llm.Mentions[0].Prompt, inference.NoParentComment) {
				t.Fatalf("want one answer without a parent, got %+v", h.llm.Mentions)
			}
			if got := len(h.bb.FetchedC) > 0; got != c.fetched {
				t.Errorf("fetched = %v (%v), want %v", got, h.bb.FetchedC, c.fetched)
			}
		})
	}
}

// The parent is capped.
func TestMentionCapsALongRepliedToComment(t *testing.T) {
	h := newHarness(t, nil)
	h.r.mentionTmpl = prompts.Mention
	h.llm.mention = inference.MentionResult{Outcome: inference.OutcomeOK, Answer: "ok"}
	parent := &bitbucket.Comment{ID: 41, Text: strings.Repeat("ü", maxParentRunes+10)}
	parent.Author.Name = "pmuster"
	h.bb.comments[41] = parent
	p := mentionPayload("@noergler answer that", "alice")
	p.CommentParentID = 41

	h.r.HandleMention(context.Background(), p, "platform", &inlineScheduler{})

	if strings.Contains(h.llm.Mentions[0].Prompt, strings.Repeat("ü", maxParentRunes+1)) {
		t.Error("the parent comment was not capped")
	}
}

// Under the asker's own comment the asker keeps the name; under someone
// else's the answer names no one and a leading address to the parent's
// author is cut (user, 2026-10-20).
func TestMentionParentAuthorAndTheAskersName(t *testing.T) {
	ask := func(t *testing.T, parentName, parentDisplay, answer string) *harness {
		h := newHarness(t, nil)
		h.r.mentionTmpl = prompts.Mention
		h.r.displayName = defaultNameRE
		h.llm.mention = inference.MentionResult{Outcome: inference.OutcomeOK, Answer: answer}
		parent := &bitbucket.Comment{ID: 41, Text: "Why 3?"}
		parent.Author.Name, parent.Author.DisplayName = parentName, parentDisplay
		h.bb.comments[41] = parent
		p := mentionPayload("@noergler see above", "jsaner")
		p.Comment.Author.DisplayName = "Saner Jan (SJH)"
		p.CommentParentID = 41
		h.r.HandleMention(context.Background(), p, "platform", &inlineScheduler{})
		return h
	}
	own := ask(t, "JSaner", "Saner Jan (SJH)", "ok")
	if !strings.Contains(own.llm.Mentions[0].Prompt, "## The developer's first name\n\nJan\n") {
		t.Errorf("own parent: prompt lacks the asker's name:\n%s", own.llm.Mentions[0].Prompt)
	}
	other := ask(t, "pmuster", "Muster Peter (PMU)", "Peter, three retries cap the backoff.")
	if len(other.bb.Replies) != 1 || other.bb.Replies[0].Text != "Three retries cap the backoff." {
		t.Errorf("other's parent: replies = %+v, want the address cut", other.bb.Replies)
	}
}

// A block its author left open is closed even uncut, with its own fence.
func TestMentionClosesAnAuthorsOpenFence(t *testing.T) {
	h := newHarness(t, nil)
	h.r.mentionTmpl = prompts.Mention
	h.llm.mention = inference.MentionResult{Outcome: inference.OutcomeOK, Answer: "ok"}
	parent := &bitbucket.Comment{ID: 41, Text: "see:\n~~~\npanic: nil map"}
	parent.Author.Name = "pmuster"
	h.bb.comments[41] = parent
	p := mentionPayload("@noergler answer that", "alice")
	p.CommentParentID = 41

	h.r.HandleMention(context.Background(), p, "platform", &inlineScheduler{})

	if prompt := h.llm.Mentions[0].Prompt; !strings.Contains(prompt, "panic: nil map\n~~~\n\n## Where the question sits") ||
		strings.Contains(prompt, "[... cut]") {
		t.Errorf("the open fence was not closed:\n%s", prompt)
	}
}

// pkgJSONDiff changes line 42 of a package.json, a file no review shows.
const pkgJSONDiff = "diff --git a/package.json b/package.json\n" +
	"--- a/package.json\n+++ b/package.json\n" +
	"@@ -41,3 +41,3 @@\n" +
	`     "serve": "ng serve",` + "\n" +
	`-    "test": "ng test",` + "\n" +
	`+    "test": "NODE_OPTIONS=--experimental-vm-modules ng test",` + "\n" +
	`     "e2e": "npm run e2e",` + "\n"

// A question on a line of a file the Q&A does not show (.json is skipped)
// gets that line's hunk and its location, never silence about the diff; one
// on a reviewed file gets the location only, the file is already there.
func TestMentionShowsWhereTheQuestionSits(t *testing.T) {
	ask := func(t *testing.T, path string, line int, ref func(*bitbucket.Comment)) string {
		t.Helper()
		h := newHarness(t, nil)
		h.r.mentionTmpl = prompts.Mention
		h.bb.prDiff = sampleDiff + pkgJSONDiff
		h.bb.comments[77] = anchored(77, "alice", "@noergler was macht diese Option?", path, line)
		if ref != nil {
			ref(h.bb.comments[77])
		}
		h.llm.mention = inference.MentionResult{Outcome: inference.OutcomeOK, Answer: "answer"}
		h.r.HandleMention(context.Background(), mentionPayload("@noergler was macht diese Option?", "alice"), "platform", &inlineScheduler{})
		if len(h.llm.Mentions) != 1 {
			t.Fatalf("expected one mention call, got %d", len(h.llm.Mentions))
		}
		return h.llm.Mentions[0].Prompt
	}

	t.Run("skipped file", func(t *testing.T) {
		prompt := ask(t, "package.json", 42, nil)
		if !strings.Contains(prompt, "## File: package.json") || !strings.Contains(prompt, "--experimental-vm-modules") {
			t.Errorf("prompt lacks the excerpt:\n%s", prompt)
		}
		if !strings.Contains(prompt, "42 +    \"test\"") {
			t.Errorf("excerpt not numbered as the file:\n%s", prompt)
		}
		if !strings.Contains(prompt, "## Where the question sits\n\nLocation: package.json:42\n") {
			t.Errorf("prompt lacks the location:\n%s", prompt)
		}
	})

	t.Run("anchor counted on another commit", func(t *testing.T) {
		prompt := ask(t, "package.json", 42, func(c *bitbucket.Comment) { c.Anchor.ToHash = "old1" })
		if strings.Contains(prompt, "--experimental-vm-modules") {
			t.Errorf("a drifted line must not pull an excerpt:\n%s", prompt)
		}
		if !strings.Contains(prompt, "Location: package.json\n") {
			t.Errorf("prompt lacks the file:\n%s", prompt)
		}
	})

	t.Run("reviewed file", func(t *testing.T) {
		prompt := ask(t, "a.go", 2, nil)
		if n := strings.Count(prompt, "## File: a.go"); n != 1 {
			t.Errorf("a.go shown %d times, want once", n)
		}
		if strings.Contains(prompt, "## File: package.json") {
			t.Error("an excerpt of a file the question is not on")
		}
		if !strings.Contains(prompt, "Location: a.go:2\n") {
			t.Errorf("prompt lacks the location:\n%s", prompt)
		}
	})

	t.Run("no code line", func(t *testing.T) {
		h := newHarness(t, nil)
		h.r.mentionTmpl = prompts.Mention
		h.bb.prDiff = sampleDiff + pkgJSONDiff
		h.llm.mention = inference.MentionResult{Outcome: inference.OutcomeOK, Answer: "answer"}
		h.r.HandleMention(context.Background(), mentionPayload("@noergler was macht das?", "alice"), "platform", &inlineScheduler{})
		if p := h.llm.Mentions[0].Prompt; !strings.Contains(p, inference.NoQuestionLocation) || strings.Contains(p, "## File: package.json") {
			t.Errorf("general question:\n%s", p)
		}
	})
}
