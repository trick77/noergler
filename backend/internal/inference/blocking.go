package inference

import (
	"fmt"
	"regexp"
	"strings"
	"unicode"
	"unicode/utf8"

	"github.com/trick77/noergler/internal/lang"
)

// Blocking rules (user, 2026-11-15): a line of the repo's AGENTS.md marked
// `[blocking]` is a rule whose violation becomes a Bitbucket task on the
// finding's line, which blocks the merge where the repo's "incomplete
// tasks" merge check is on. Code decides which rules block, never the
// model: the model only names the rule a finding violates
// (`blocking_rule`), and CheckBlocking accepts that bluntly or downgrades
// the finding to a plain comment. Never dropped: the finding stands either
// way.

const (
	// MaxBlockingRules caps the rules one AGENTS.md may mark; the rest are
	// left plain guidelines (user, 2026-11-15).
	MaxBlockingRules = 10
	// MaxBlockingTasks caps the blocking tasks one review posts; the rest
	// post as plain comments (user, 2026-11-15).
	MaxBlockingTasks = 3
	// BlockingMinConfidence is the confidence a finding needs to block
	// (user, 2026-11-15): the prompt's "exact line identified, failing
	// input describable". The schema's floor is 80, so 80 filters nothing.
	BlockingMinConfidence = 90
	// maxBlockingRuleRunes caps one rule's text: it rides the prompt, the
	// task and the findings row.
	maxBlockingRuleRunes = 300
)

// BlockingRule is one rule AGENTS.md marks `[blocking]`. ID is its place
// among this review's rules (B1, B2, ...), for the model's answer only:
// it shifts when AGENTS.md changes, so a stored finding keeps Text.
type BlockingRule struct {
	ID   string
	Text string
	// Dir is the directory of the AGENTS.md below the root the rule comes
	// from ("services/pay/"), "" for the root file. A rule with a Dir
	// covers only the files in or below it (user, 2026-11-22).
	Dir string
}

// Covers reports whether the rule applies to file: a root rule to every
// file, a nested one to the files in or below its directory.
func (r BlockingRule) Covers(file string) bool {
	return r.Dir == "" || strings.HasPrefix(file, r.Dir)
}

// RuleSource is one AGENTS.md: its directory ("" for the root) and text.
type RuleSource struct {
	Dir  string
	Text string
}

// blockingMarker is `[blocking]` at the start of a line, after optional
// indentation and one list marker (`- `, `* `, `+ `, `1. `, `1) `: the
// ones listItem knows), any case. RE2 classes are ASCII: the indentation
// is matched as Unicode space.
var blockingMarker = regexp.MustCompile(`(?i)^[\s\p{Zs}]*(?:(?:[-*+]|\p{Nd}+[.)])[\s\p{Zs}]+)?\[blocking\][\s\p{Zs}]*(.*)$`)

// fenceLine opens or closes a code fence (``` or ~~~): a marked line inside
// one is an example, not a rule.
var fenceLine = regexp.MustCompile("^[\\s\\p{Zs}]*(```|~~~)")

// listItem starts a list item or a heading: it ends a wrapped rule.
var listItem = regexp.MustCompile(`^[\s\p{Zs}]*(?:[-*+][\s\p{Zs}]|\p{Nd}+[.)][\s\p{Zs}]|#)`)

// ExtractBlockingRules reads the marked rules off agentsMD, in file order,
// numbered from B1. A rule wrapped over indented lines is one rule, its
// whitespace folded (NormalizeRule): a blank line, a list item, a heading,
// a fence or a line at the margin ends it. A repeated text counts once; an
// empty one never. over is the texts of the marked rules past
// MaxBlockingRules, left plain: still marked, so their open tasks stay.
func ExtractBlockingRules(agentsMD string) (rules []BlockingRule, over []string) {
	return ExtractBlockingRulesFrom([]RuleSource{{Text: agentsMD}})
}

// ExtractBlockingRulesFrom is ExtractBlockingRules over several files in
// the order given (the root first, then the nested ones in path order):
// one numbering, one MaxBlockingRules cap shared by all, so the root's
// rules come first. A text repeats only where no file above already marks
// it: the same rule in two sibling modules is two rules, each covering its
// own, but a repeat of the root's or of a parent directory's takes no
// slot, since that rule covers the files already. Sources in path order
// put a parent before its children.
func ExtractBlockingRulesFrom(sources []RuleSource) (rules []BlockingRule, over []string) {
	dirs := map[string][]string{} // text -> the directories marking it
	covered := func(text, dir string) bool {
		for _, d := range dirs[text] {
			if strings.HasPrefix(dir, d) {
				return true
			}
		}
		return false
	}
	for _, s := range sources {
		for _, t := range markedTexts(s.Text) {
			text := capRunes(NormalizeRule(t), maxBlockingRuleRunes)
			if text == "" || covered(text, s.Dir) {
				continue
			}
			dirs[text] = append(dirs[text], s.Dir)
			if len(rules) == MaxBlockingRules {
				over = append(over, text)
				continue
			}
			rules = append(rules, BlockingRule{ID: fmt.Sprintf("B%d", len(rules)+1), Text: text, Dir: s.Dir})
		}
	}
	return rules, over
}

// markedTexts are the raw texts of agentsMD's marked rules, in file order,
// wrapped lines joined.
func markedTexts(agentsMD string) []string {
	var texts []string
	open := false // the last text may take a continuation line
	fence := ""
	for line := range strings.SplitSeq(agentsMD, "\n") {
		line = strings.TrimRight(line, "\r")
		if m := fenceLine.FindStringSubmatch(line); m != nil {
			switch fence {
			case "":
				fence = m[1]
			case m[1]:
				fence = ""
			}
			open = false
			continue
		}
		if fence != "" {
			continue
		}
		if m := blockingMarker.FindStringSubmatch(line); m != nil {
			texts, open = append(texts, m[1]), true
			continue
		}
		indented := strings.TrimLeftFunc(line, unicode.IsSpace) != line
		if open && indented && strings.TrimSpace(line) != "" && !listItem.MatchString(line) {
			texts[len(texts)-1] += " " + line
			continue
		}
		open = false
	}
	return texts
}

// NormalizeRule is a rule's text as rules are compared: whitespace runs
// folded, case kept. A rule re-wrapped in AGENTS.md is the same rule; a
// reworded one is another.
func NormalizeRule(text string) string {
	return strings.Join(strings.Fields(text), " ")
}

// capRunes cuts s to n runes, the last an ellipsis.
func capRunes(s string, n int) string {
	if utf8.RuneCountInString(s) <= n {
		return s
	}
	return strings.TrimSpace(lang.TruncateRunes(s, n-1)) + "…"
}

// RenderBlockingRules is the {blocking_rules} block: the rules with their
// ids, "" when there are none (no block, no instruction).
func RenderBlockingRules(rules []BlockingRule) string {
	if len(rules) == 0 {
		return ""
	}
	var b strings.Builder
	b.WriteString("### Blocking rules\n\n")
	b.WriteString("The project marks these guidelines as blocking. A finding that violates one of them names its id in `blocking_rule`:\n\n")
	for _, r := range rules {
		if r.Dir != "" {
			fmt.Fprintf(&b, "- %s (only files under `%s`): %s\n", r.ID, r.Dir, r.Text)
			continue
		}
		fmt.Fprintf(&b, "- %s: %s\n", r.ID, r.Text)
	}
	return strings.TrimRight(b.String(), "\n")
}

// RuleIDStripper takes one review's rule ids out of the model's prose
// (user, 2026-12-15: "blockierende Regel B7" read as confusing, the team
// never numbered its rules). The ids number the rules for the model's
// `blocking_rule` answer only; the prompt forbids them in prose, this
// catches the slips. Only an id after a rule word ("rule B7", "Regel B7",
// "Blockierregel B7", "rules B1 and B7") or alone in parentheses ("(B7)",
// "(see rule B7)"): a bare "B7" may be a cell or a name. A bare "(B7)" is
// taken out of prose only, never out of a code span (`hash(B1)`), and only
// in the id's own case. Built once per review; nil (no rules) strips
// nothing.
type RuleIDStripper struct {
	afterWord, wordParens, bareParens *regexp.Regexp
}

// NewRuleIDStripper is the stripper of rules' ids, nil when there are none.
func NewRuleIDStripper(rules []BlockingRule) *RuleIDStripper {
	if len(rules) == 0 {
		return nil
	}
	ids := make([]string, 0, len(rules))
	for _, r := range rules {
		ids = append(ids, regexp.QuoteMeta(r.ID))
	}
	// Spaces and tabs only: a newline before "(" or after "rule" is a
	// paragraph or list break, never swallowed. Markdown emphasis or a
	// code span may wrap the id; an apostrophe never ("rule B1's").
	const sp = `[ \t\p{Zs}]`
	mark := "(?:\\*\\*|[*_`\"])?"
	one := mark + `(?:` + strings.Join(ids, "|") + `)\b` + mark
	list := one + `(?:` + sp + `*(?:,|/|&|and|und|or|oder)` + sp + `*` + one + `)*`
	word := `(?i:rules?|regeln?)`
	return &RuleIDStripper{
		afterWord:  regexp.MustCompile(`(?i)` + `(rules?|regeln?)` + sp + `+` + list),
		wordParens: regexp.MustCompile(`(?i)` + sp + `*\([^()\n]*?` + word + sp + `+` + list + sp + `*\)`),
		bareParens: regexp.MustCompile(sp + `*\(` + sp + `*` + list + sp + `*\)`),
	}
}

// Text is t without the ids.
func (s *RuleIDStripper) Text(t string) string {
	if s == nil {
		return t
	}
	t = s.wordParens.ReplaceAllString(t, "")
	// Even segments are prose, odd ones inside a code span; a fence's
	// three backticks keep the parity, an unclosed span runs to the end.
	segs := strings.Split(t, "`")
	for i := 0; i < len(segs); i += 2 {
		segs[i] = s.bareParens.ReplaceAllString(segs[i], "")
	}
	return s.afterWord.ReplaceAllString(strings.Join(segs, "`"), "$1")
}

// Review is p with the ids taken out of every finding's headline and
// comment, the summary's prose and the review focus, on copies; n counts
// the texts changed.
func (s *RuleIDStripper) Review(p ParsedReview) (out ParsedReview, n int) {
	out = p
	if s == nil {
		return out, 0
	}
	strip := func(t string) string {
		u := s.Text(t)
		if u != t {
			n++
		}
		return u
	}
	out.Findings = make([]ReviewFinding, len(p.Findings))
	for i, f := range p.Findings {
		f.Comment = strip(f.Comment)
		if f.Headline != nil {
			h := strip(*f.Headline)
			f.Headline = &h
		}
		out.Findings[i] = f
	}
	sum := &out.Summary
	sum.Overview = strip(sum.Overview)
	sum.LatestPush = strip(sum.LatestPush)
	sum.SecurityPerformance = strip(sum.SecurityPerformance)
	sum.TestCoverage = strip(sum.TestCoverage)
	sum.VerdictRationale = strip(sum.VerdictRationale)
	sum.Strengths = make([]string, len(p.Summary.Strengths))
	for i, v := range p.Summary.Strengths {
		sum.Strengths[i] = strip(v)
	}
	out.Focus = make([]FocusItem, len(p.Focus))
	for i, f := range p.Focus {
		f.Why = strip(f.Why)
		out.Focus[i] = f
	}
	return out, n
}

// BlockingOutcome is what became of a finding the model marked with
// `blocking_rule`. The values are log and findings-row vocabulary
// (findings.blocking_outcome): do not reword them.
type BlockingOutcome string

const (
	// BlockingTask is posted as a Bitbucket task.
	BlockingTask BlockingOutcome = "task"
	// BlockingUnknownRule means the id names no rule of this review.
	BlockingUnknownRule BlockingOutcome = "downgraded_unknown_rule"
	// BlockingSeverity means a `suggestion`, which never blocks a merge.
	BlockingSeverity BlockingOutcome = "downgraded_severity"
	// BlockingConfidence means no confidence, or under
	// BlockingMinConfidence.
	BlockingConfidence BlockingOutcome = "downgraded_confidence"
	// BlockingCap means past MaxBlockingTasks in this review.
	BlockingCap BlockingOutcome = "downgraded_cap"
	// BlockingTasksOff means the instance's or the team's task switch is
	// off.
	BlockingTasksOff BlockingOutcome = "downgraded_tasks_off"
	// BlockingTaskFailed means Bitbucket refused the task, so the finding
	// went up as a plain comment rather than not at all.
	BlockingTaskFailed BlockingOutcome = "downgraded_task_failed"
	// BlockingRuleRemoved marks a task noergler resolved because its rule
	// left AGENTS.md (or was reworded): stored on the row afterwards, never
	// a claim's outcome. Such a finding holds back no new task.
	BlockingRuleRemoved BlockingOutcome = "rule_removed"
)

// Marked reports whether the model named a blocking rule on f.
func (f ReviewFinding) Marked() bool {
	return f.BlockingRule != nil && strings.TrimSpace(*f.BlockingRule) != ""
}

// IsTask reports whether f is (to be) posted as a blocking task.
func (f ReviewFinding) IsTask() bool { return f.Blocking == BlockingTask }

// CompareFindings orders findings by severity, a blocking task first
// within one: the comment cap and the summary's list cap must never cut a
// task for a plain finding. For a stable sort.
func CompareFindings(a, b ReviewFinding) int {
	if d := SeverityRank(a.Severity) - SeverityRank(b.Severity); d != 0 {
		return d
	}
	return taskRank(a) - taskRank(b)
}

func taskRank(f ReviewFinding) int {
	if f.IsTask() {
		return 0
	}
	return 1
}

// CheckBlocking is the blunt check of one marked finding: the rule must be
// one of rules and cover the finding's file, the severity `issue`, the
// confidence at least BlockingMinConfidence. ok false = downgraded, for
// the reason given. The rule is returned whenever its id is known, ok or
// not. A rule that does not cover the file is BlockingUnknownRule (user,
// 2026-11-22): for that file there is no such rule, and the outcome needs
// no value of its own; the returned rule tells the two apart. The caps and
// the switches are the caller's.
func CheckBlocking(f ReviewFinding, rules []BlockingRule) (rule *BlockingRule, outcome BlockingOutcome, ok bool) {
	id := strings.ToUpper(strings.TrimSpace(*f.BlockingRule))
	for i := range rules {
		if rules[i].ID == id {
			rule = &rules[i]
			break
		}
	}
	switch {
	case rule == nil:
		return nil, BlockingUnknownRule, false
	case !rule.Covers(f.File):
		return rule, BlockingUnknownRule, false
	case f.Severity != "issue":
		return rule, BlockingSeverity, false
	case f.Confidence == nil || *f.Confidence < BlockingMinConfidence:
		return rule, BlockingConfidence, false
	}
	return rule, BlockingTask, true
}
