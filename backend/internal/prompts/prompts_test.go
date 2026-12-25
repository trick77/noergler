package prompts

import (
	"regexp"
	"strings"
	"testing"
)

// The embed works and each prompt still carries its placeholders.
func TestPromptsAreEmbedded(t *testing.T) {
	for name, c := range map[string]struct{ text, placeholder string }{
		"review":         {Review, "{files}"},
		"review tools":   {Review, "{context_tools}"},
		"mention tools":  {Mention, "{context_tools}"},
		"mention":        {Mention, "{question}"},
		"mention parent": {Mention, "{parent_comment}"},
		"mention apply":  {Mention, "{apply_offer}"},
		"mention where":  {Mention, "{question_location}"},
		"finding_reply":  {FindingReply, "{reply}"},
		"reply name":     {FindingReply, "{author_first_name}"},
		"finding_fix":    {FindingFix, "{code}"},
		"fix commit":     {FindingFix, "{commit_language}"},
		"merge conflict": {MergeConflict, "{conflicts}"},
		"almanach note":  {AlmanachNote, "{note_limit}"},
	} {
		if !strings.Contains(c.text, c.placeholder) {
			t.Errorf("%s prompt lacks %s: the embed is broken or the prompt lost it", name, c.placeholder)
		}
	}
}

// Dispute signals are consulted on a reply to a finding only: the
// finding-reply prompt carries them once, as untrusted input, and no other
// prompt carries them at all.
func TestDisputeSignalsOnlyInTheFindingReply(t *testing.T) {
	const ph = "{dispute_signals}"
	if strings.Count(FindingReply, ph) != 1 {
		t.Errorf("finding_reply carries %s %d times, want once", ph, strings.Count(FindingReply, ph))
	}
	if u := strings.Index(FindingReply, "## Untrusted input"); u < 0 || strings.Index(FindingReply, ph) < u {
		t.Errorf("%s is not below the untrusted marker", ph)
	}
	for name, text := range map[string]string{"review": Review, "mention": Mention, "almanach note": AlmanachNote, "finding_fix": FindingFix, "merge_conflict": MergeConflict} {
		if strings.Contains(text, ph) {
			t.Errorf("%s prompt carries %s", name, ph)
		}
	}
}

// The prompts that decide a change request ("apply", "requests_fix") never
// call noergler read-only: the model read it as "I cannot change code" and
// refused every fix request with that reason.
func TestChangeRequestPromptsNotReadOnly(t *testing.T) {
	readOnly := regexp.MustCompile(`(?i)read[\s_-]*only|nur[\s-]*lesend|schreibgeschützt`)
	for name, text := range map[string]string{"mention": Mention, "finding_reply": FindingReply} {
		if readOnly.MatchString(text) {
			t.Errorf("%s prompt calls noergler read-only", name)
		}
	}
}

// The self-help tools of the mention Q&A.
var helpTools = []string{"noergler_help", "api_reference", "team_cost"}

// The mention Q&A answers about noergler in general, names its help
// tools, and still refuses everything else.
func TestMentionAnswersAboutNoergler(t *testing.T) {
	for _, tool := range helpTools {
		if !strings.Contains(Mention, "`"+tool+"`") {
			t.Errorf("mention prompt does not name %s", tool)
		}
	}
	if !strings.Contains(Mention, `"I can only help with questions about the code in this PR or about noergler."`) {
		t.Error("mention prompt lacks the refusal for questions about neither")
	}
	if strings.Contains(Mention, `about the code in this PR."`) {
		t.Error("mention prompt still carries the refusal of every question about noergler in general")
	}
	if !strings.Contains(Mention, "never name a tool") {
		t.Error("mention prompt lost the rule for a model without tools")
	}
}

// api_reference returns no base_url without a known address: the curl
// example then carries a placeholder, never a host the model made up for a
// command that sends the team secret.
func TestMentionCurlWithoutBaseURL(t *testing.T) {
	var rule string
	for line := range strings.Lines(Mention) {
		if strings.HasPrefix(line, "- `api_reference`") {
			rule = line
		}
	}
	for _, want := range []string{"when no `base_url` is returned", "`$NOERGLER_URL` as the host", "never an invented host", "`$SECRET`"} {
		if !strings.Contains(rule, want) {
			t.Errorf("the api_reference rule lacks %q: %q", want, rule)
		}
	}
}

// Handbook, API reference and team cost reach a model through the mention
// Q&A's tools only: no other prompt names them.
func TestHelpToolsOnlyInTheMention(t *testing.T) {
	for name, text := range map[string]string{"review": Review, "finding_reply": FindingReply,
		"finding_fix": FindingFix, "merge_conflict": MergeConflict, "almanach note": AlmanachNote} {
		for _, tool := range helpTools {
			if strings.Contains(text, tool) {
				t.Errorf("%s prompt names %s", name, tool)
			}
		}
	}
}

// The mention prompt's tail: our own blocks above the untrusted marker, then
// stable per PR first, per question last (prefix cache).
func TestMentionPlaceholderOrder(t *testing.T) {
	order := []string{"{context_tools}", "{output_language}", "## Untrusted input", "{repo_instructions}", "{ticket_context}", "{pr_description}", "{diff}",
		"{parent_comment}", "{question_location}", "{apply_offer}", "{asker_first_name}", "{question}"}
	last := -1
	for _, ph := range order {
		i := strings.Index(Mention, ph)
		if i <= last {
			t.Fatalf("%s at %d, want after %d: order is %v", ph, i, last, order)
		}
		last = i
	}
}

// The review prompt's tail goes from stable to per-push, for the prefix
// cache: the previous overview changes on every push, so it comes last. Our
// own blocks sit above the untrusted marker.
func TestReviewPlaceholderOrder(t *testing.T) {
	order := []string{"{context_tools}", "{output_language}", "## Untrusted input", "{files}", "{cumulative_pr_diff}", "{previously_posted_findings}", "{previous_overview}"}
	last := -1
	for _, ph := range order {
		i := strings.Index(Review, ph)
		if i <= last {
			t.Fatalf("%s at %d, want after %d: order is %v", ph, i, last, order)
		}
		last = i
	}
}
