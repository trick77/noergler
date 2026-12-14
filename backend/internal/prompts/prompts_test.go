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
		"mention":        {Mention, "{question}"},
		"mention parent": {Mention, "{parent_comment}"},
		"mention apply":  {Mention, "{apply_offer}"},
		"finding_reply":  {FindingReply, "{reply}"},
		"reply name":     {FindingReply, "{author_first_name}"},
		"finding_fix":    {FindingFix, "{code}"},
		"fix commit":     {FindingFix, "{commit_language}"},
		"merge conflict": {MergeConflict, "{conflicts}"},
		"almanach note":  {AlmanachNote, "{note_limit}"},
		"security scan":  {SecurityScan, "{scan_files}"},
		"security judge": {SecurityJudge, "{judge_files}"},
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

// The security prompts are rendered in one pass: each placeholder once, and
// the big file block last so the fixed text before it is a cacheable prefix.
func TestSecurityPromptPlaceholders(t *testing.T) {
	placeholder := regexp.MustCompile(`\{[a-z_]+\}`)
	for name, c := range map[string]struct {
		text string
		want []string
	}{
		"security scan":  {SecurityScan, []string{"{scan_repo}", "{scan_files}"}},
		"security judge": {SecurityJudge, []string{"{judge_candidates}", "{judge_files}"}},
	} {
		for _, ph := range c.want {
			if n := strings.Count(c.text, ph); n != 1 {
				t.Errorf("%s carries %s %d times, want once", name, ph, n)
			}
		}
		all := placeholder.FindAllString(c.text, -1)
		if last := c.want[len(c.want)-1]; len(all) == 0 || all[len(all)-1] != last {
			t.Errorf("%s: last placeholder is %v, want %s", name, all, last)
		}
		if len(all) != len(c.want) {
			t.Errorf("%s: placeholders %v, want exactly %v", name, all, c.want)
		}
	}
}

// The review prompt's tail goes from stable to per-push, for the prefix
// cache: the previous overview changes on every push, so it comes last.
func TestReviewPlaceholderOrder(t *testing.T) {
	order := []string{"{files}", "{cumulative_pr_diff}", "{previously_posted_findings}", "{previous_overview}"}
	last := -1
	for _, ph := range order {
		i := strings.Index(Review, ph)
		if i <= last {
			t.Fatalf("%s at %d, want after %d: order is %v", ph, i, last, order)
		}
		last = i
	}
}
