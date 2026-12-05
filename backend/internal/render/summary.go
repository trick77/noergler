package render

import (
	"cmp"
	"fmt"
	"math"
	"path"
	"slices"
	"strings"

	"github.com/trick77/noergler/internal/config"
	"github.com/trick77/noergler/internal/inference"
	"github.com/trick77/noergler/internal/jira"
	"github.com/trick77/noergler/internal/lang"
)

// verdictLabels maps the model's verdict enum to its rendered label. An
// unrecognised value falls back to approve.
var verdictLabels = map[lang.Lang]map[string]string{
	lang.EN: {
		"approve":                "Approve ✅",
		"approve_with_followups": "Approve with follow-ups ⚠️",
		"request_changes":        "Request changes 🛑",
	},
	lang.DE: {
		"approve":                "Freigeben ✅",
		"approve_with_followups": "Freigeben mit Nacharbeiten ⚠️",
		"request_changes":        "Änderungen nötig 🛑",
	},
}

// SummaryInput is everything the PR summary comment renders. It is the PR
// summary: the whole PR on every run, never one push. The comment is
// replaced on each run, so what it leaves out of the PR is gone.
//
// Pointer fields are the ones where absent and zero differ: a nil cost means
// the run was not priced (and the line is omitted entirely), while 0.0 would
// print "$0.00" and read as a broken integration.
type SummaryInput struct {
	// Lang is the PR author's language; the zero value renders German.
	Lang lang.Lang

	// Findings are this run's new ones; EarlierOpen the PR's earlier
	// findings still open after it, on any run, a full one included. The
	// issue list is both.
	Findings    []inference.ReviewFinding
	EarlierOpen []inference.ReviewFinding
	// EarlierUnknown: the earlier findings could not be read, so the list
	// is this run's only, and the summary says so rather than read as the
	// whole PR.
	EarlierUnknown bool
	// Cut is the new findings the comment cap kept off the PR. The verdict
	// counts them, so the list says they exist.
	Cut     int
	Summary inference.ReviewSummary

	// FixedEarlier is the earlier findings this run retired: fixed claims
	// (incremental reviews only) and suggestions the author applied (any
	// review, full ones too).
	FixedEarlier int
	// Dropped is what validation kept off the PR.
	//
	// Decided, not complete: the line counts only what this run checked.
	// Repeats of earlier findings, the cap and refused inline posts are
	// logged, not counted here. A repeat is already listed as the earlier
	// finding; the cap has its own bullet; a refused post is still in the
	// list.
	Dropped int

	// Focus is where to read first, as ValidateFocus kept it; none, no
	// section.
	Focus []inference.FocusItem

	AgentsMDFound bool
	// AgentsMDName is the team's rules file name, "" for the default
	// (AGENTS.md); every line about the file names it so.
	AgentsMDName string
	// AgentsMDEmpty: the root AGENTS.md is blank, so the review ran on
	// general rules only.
	AgentsMDEmpty bool
	// AgentsMDNested are the AGENTS.md files below the root the prompt
	// carried, in path order, with their tokens; AgentsMDLeftOut the ones
	// that applied to the PR but were left out, and why.
	AgentsMDNested  []AgentsMDFile
	AgentsMDLeftOut []AgentsMDLeft
	// AgentsMDIncomplete is why the nested lookup did not probe every
	// candidate directory (LookupProbeCap, LookupUnreadable), "" when it did.
	AgentsMDIncomplete string
	// SkippedFiles were too large for the size gate; OverBudgetFiles were
	// left out of the prompt because the PR is over the model's token budget
	// (named to the model only), whatever their own size. Both are not
	// reviewed. ContentSkippedFiles were reviewed from their diff without
	// full file context, and are never in either list.
	SkippedFiles        []string
	OverBudgetFiles     []string
	ContentSkippedFiles []string

	// AgentsMDTokens is what the repo's AGENTS.md cost the prompt, for the
	// bloat warning.
	AgentsMDTokens int

	Ticket       *jira.Ticket
	ParentTicket *jira.Ticket

	ComplianceRequirements     []inference.ComplianceRequirement
	ComplianceExtractionFailed bool
	// ComplianceHistoryUnknown: an incremental review that could not read
	// the PR's whole diff, so what earlier pushes implemented went unchecked.
	ComplianceHistoryUnknown bool
	TicketComplianceCheck    bool
	JiraEnabled              bool
	// JiraUnavailable: the PR names a ticket but Jira did not serve it (or,
	// with Ticket set, did not serve its parent).
	JiraUnavailable bool

	ElapsedSeconds  float64
	ElapsedPresent  bool
	ReviewedCommit  string
	IncrementalFrom string
	TotalFiles      int
	FilesCountsSet  bool
	DiffAdded       int
	DiffRemoved     int
	ModelLabel      string
	// PRURL is the PR's page on the dashboard, every run of it included;
	// empty (no public URL configured) prints no link rather than one to
	// nowhere.
	PRURL string

	// RunCostUSD is nil when the gateway did not price the run.
	RunCostUSD *float64
	// CumulativeCostUSD is the PR total including this run; only read when
	// RunCostUSD is set, so an unpriced run shows no total.
	CumulativeCostUSD *float64
	MaxPRCostUSD      float64

	// AgentsMDWarnTokens is the soft threshold the scope line reports
	// against; 0 or less disables the stats entirely.
	AgentsMDWarnTokens int

	// Visual is one line per changed test screenshot of the PR; none, no
	// section. VisualUnread: the PR's changes could not be read this run,
	// so the section says so rather than vanishing from a PR that has one.
	Visual       []VisualLine
	VisualUnread bool
}

// VisualStatus is what a screenshot's line can say.
type VisualStatus int

// The statuses of a screenshot's line. Only VisualDescribed carries Text,
// the model's line, this run's or stored; the rest say why there is none.
const (
	VisualDescribed VisualStatus = iota
	VisualNoVision
	VisualOverCap
	VisualNoRoom
	VisualTooLarge
	VisualUnreadable
	VisualNoAnswer
	// VisualLFS: the raw endpoint served a Git LFS pointer, not the image.
	VisualLFS
)

// VisualLine is one screenshot in the Visual changes section.
type VisualLine struct {
	Path   string
	Status VisualStatus
	Text   string
	// Variants is how many browser or platform variants of it were left
	// out as showing the same change.
	Variants int
}

// Summary renders the PR summary comment: the whole PR, every open finding,
// on every run.
//
// Section order is fixed (TestSummarySectionOrder): the PR summary heading,
// Recommendation, Issues and suggestions, Overview (with the change since
// the previous review on an incremental run), Review focus, Security and
// performance, Test coverage, Strengths, Visual changes, the ticket block
// when a ticket is linked, and the footnote after a horizontal rule.
// Overview, issues and recommendation always render; any other section with
// nothing to say, omitted or a sentinel, is left out.
func Summary(in SummaryInput) string {
	if in.Lang != lang.EN {
		in = swissInput(in)
	}
	if labels := CriterionLabels(in.Ticket, in.ParentTicket); len(labels) > 0 {
		in = mapProse(in, func(s string) string { return spanLabels(s, labels) })
	}
	var sections []string
	p := in.Lang.Pick

	// Named for the PR (user, 2026-10-28), and nothing between it and the
	// recommendation: a commit range there read as the scope of the review
	// (user, 2026-11-25).
	sections = append(sections, p("### PR Review-Zusammenfassung", "### PR review summary"))

	// What the reader acts on first (the summary often goes unread past the
	// top): the recommendation and the open findings, then what the PR
	// does and where to look. A section with nothing to say is left out.
	sections = append(sections, renderRecommendation(in))
	sections = append(sections, renderIssues(in))
	sections = append(sections, renderOverview(in))
	if len(in.Focus) > 0 {
		sections = append(sections, renderFocus(in))
	}

	security := strings.TrimSpace(in.Summary.SecurityPerformance)
	if security != "" && !IsNoneSentinel(security) {
		sections = append(sections, p("### Sicherheit und Performance\n", "### Security and performance\n")+WrapProse(security))
	}
	coverage := strings.TrimSpace(in.Summary.TestCoverage)
	if coverage != "" && !IsNoneSentinel(coverage) && !notAssessable(coverage) {
		sections = append(sections, p("### Testabdeckung\n", "### Test coverage\n")+WrapProse(coverage))
	}
	if strengths := renderStrengths(in); strengths != "" {
		sections = append(sections, strengths)
	}

	if len(in.Visual) > 0 || in.VisualUnread {
		sections = append(sections, renderVisual(in))
	}

	if in.Ticket != nil {
		sections = append(sections, renderTicket(in))
	}

	if footnote := renderFootnote(in); footnote != "" {
		sections = append(sections, footnote)
	}

	return strings.Join(sections, "\n\n")
}

// swissInput is in with SwissSS applied to every text the model wrote, on
// copies: the caller's findings are stored as they came.
func swissInput(in SummaryInput) SummaryInput {
	in = mapProse(in, lang.SwissSS)
	reqs := make([]inference.ComplianceRequirement, len(in.ComplianceRequirements))
	for i, r := range in.ComplianceRequirements {
		r.Requirement = lang.SwissSS(r.Requirement)
		reqs[i] = r
	}
	if in.ComplianceRequirements != nil {
		in.ComplianceRequirements = reqs
	}
	return in
}

// mapProse is in with f applied to the model's prose, on copies. Requirement
// lines are left out: each caller treats them on its own.
func mapProse(in SummaryInput, f func(string) string) SummaryInput {
	s := in.Summary
	s.Overview = f(s.Overview)
	s.LatestPush = f(s.LatestPush)
	s.SecurityPerformance = f(s.SecurityPerformance)
	s.TestCoverage = f(s.TestCoverage)
	s.VerdictRationale = f(s.VerdictRationale)
	s.Strengths = make([]string, len(in.Summary.Strengths))
	for i, v := range in.Summary.Strengths {
		s.Strengths[i] = f(v)
	}
	in.Summary = s
	focus := make([]inference.FocusItem, len(in.Focus))
	for i, x := range in.Focus {
		x.Why = f(x.Why)
		focus[i] = x
	}
	in.Focus = focus
	in.Findings = mapFindings(in.Findings, f)
	in.EarlierOpen = mapFindings(in.EarlierOpen, f)
	visual := make([]VisualLine, len(in.Visual))
	for i, v := range in.Visual {
		v.Text = f(v.Text)
		visual[i] = v
	}
	in.Visual = visual
	return in
}

// maxVisualLines caps the Visual changes section; the rest are counted.
const maxVisualLines = 20

// renderVisual is one line per changed test screenshot: what the model saw,
// or why it was not compared. Never a finding (INVARIANTS: prompt and
// findings).
func renderVisual(in SummaryInput) string {
	p := in.Lang.Pick
	lines := []string{p("### Visuelle Änderungen", "### Visual changes")}
	if in.VisualUnread {
		lines = append(lines, p("_Diesmal nicht gelesen: die Änderungen des PR waren nicht abrufbar._",
			"_Not read this run: the PR's changes could not be fetched._"))
	}
	// The file name, not the path: a snapshot path is wider than a line on
	// its own, and the description then always started under it (user,
	// 2026-10-28). A name two screenshots share keeps its path.
	names := map[string]int{}
	for _, v := range in.Visual {
		names[path.Base(v.Path)]++
	}
	nameOf := func(v VisualLine) string {
		if name := path.Base(v.Path); names[name] == 1 {
			return name
		}
		return v.Path
	}

	// Screenshots whose described line is the same sentence fold into one
	// line: ten tests that all picked up the new font said "the edit field
	// uses the new font" ten times over (user, 2026-10-30). Exact text after
	// whitespace, a rule in code, never a judgement: one word apart stays
	// apart. Status lines never fold; the path is their content. The fold
	// is rendering only: the store, the log and the Almanach keep one entry
	// per pair.
	type visualGroup struct {
		names    []string
		status   VisualStatus
		text     string
		variants int
	}
	var groups []*visualGroup
	byText := map[string]*visualGroup{}
	for _, v := range in.Visual {
		var text string
		if v.Status == VisualDescribed {
			text = VisualFoldKey(v.Text)
		}
		if g := byText[text]; text != "" && g != nil {
			g.names = append(g.names, nameOf(v))
			g.variants += v.Variants
			continue
		}
		g := &visualGroup{names: []string{nameOf(v)}, status: v.Status, text: text, variants: v.Variants}
		groups = append(groups, g)
		if text != "" {
			byText[text] = g
		}
	}

	for i, g := range groups {
		if i == maxVisualLines {
			lines = append(lines, fmt.Sprintf(p("_… und %d weitere._", "_… and %d more._"), len(groups)-i))
			break
		}
		text := g.text
		switch g.status {
		case VisualDescribed:
		case VisualNoVision:
			text = p("_nicht verglichen: das Modell nimmt keine Bilder._", "_not compared: the model takes no images._")
		case VisualOverCap:
			text = fmt.Sprintf(p("_noch nicht verglichen: mehr als %d neue pro Review._",
				"_not compared yet: more than %d new ones per review._"), inference.MaxVisualImages)
		case VisualNoRoom:
			text = p("_nicht verglichen: kein Platz im Prompt._", "_not compared: no room left in the prompt._")
		case VisualTooLarge:
			text = p("_nicht verglichen: Bild zu gross._", "_not compared: image too large._")
		case VisualUnreadable:
			text = p("_nicht verglichen: Bild nicht lesbar._", "_not compared: image could not be read._")
		case VisualLFS:
			text = p("_nicht verglichen: liegt in Git LFS._", "_not compared: stored in Git LFS._")
		default:
			text = p("_nicht verglichen: das Modell hat nichts dazu gesagt._", "_not compared: the model said nothing about it._")
		}
		// A folded line names up to maxFoldedNames screenshots and counts
		// the rest; one name only when any of them had to be a path, or the
		// subject is wider than the line again. Variants keep their own
		// suffix, summed, so "more" means screenshots on every line.
		shown := g.names
		if len(shown) > maxFoldedNames {
			shown = shown[:maxFoldedNames]
		}
		if len(g.names) > 1 && slices.ContainsFunc(shown, func(n string) bool { return strings.Contains(n, "/") }) {
			shown = shown[:1]
		}
		subject := "`" + strings.Join(shown, "`, `") + "`"
		if more := len(g.names) - len(shown); more > 0 {
			subject += " " + p("und ", "and ") + PluralIn(in.Lang, more, "weiterer", "weitere", "more", "more")
		}
		line := fmt.Sprintf("- %s — %s", subject, text)
		if g.variants > 0 {
			line += " _(" + PluralIn(in.Lang, g.variants, "weitere Variante", "weitere Varianten",
				"more variant", "more variants") + ")_"
		}
		lines = append(lines, WrapProse(line))
	}
	return strings.Join(lines, "\n")
}

// VisualFoldKey is a described line as the fold compares it: whitespace
// collapsed, nothing else. The review hands earlier sentences to the model
// in this form, so a copy folds with them.
func VisualFoldKey(text string) string {
	return strings.Join(strings.Fields(text), " ")
}

// maxFoldedNames is how many screenshots a folded line names before counting
// the rest, so one shared sentence never drags a wall of paths behind it.
const maxFoldedNames = 3

// mapFindings copies findings with fn applied to their prose.
func mapFindings(in []inference.ReviewFinding, fn func(string) string) []inference.ReviewFinding {
	out := make([]inference.ReviewFinding, len(in))
	for i, f := range in {
		f.Comment = fn(f.Comment)
		if f.Headline != nil {
			h := fn(*f.Headline)
			f.Headline = &h
		}
		out[i] = f
	}
	return out
}

func renderOverview(in SummaryInput) string {
	p := in.Lang.Pick
	body := p("_Nicht angegeben._", "_Not provided._")
	if in.Summary.Overview != "" {
		body = WrapProse(strings.TrimSpace(in.Summary.Overview))
	}
	out := p("### Überblick\n", "### Overview\n") + body
	if change := renderChange(in); change != "" {
		out += "\n\n" + change
	}
	return out
}

// renderChange is the paragraph under the overview on what this run added to
// the PR, filled from its own field so the overview stays the whole PR's.
// Empty on a full review, whatever the model put there.
//
// "Since the previous review", never "push": the range starts at the last
// reviewed commit and spans several pushes after a skipped or failed run.
func renderChange(in SummaryInput) string {
	if in.IncrementalFrom == "" || in.ReviewedCommit == "" {
		return ""
	}
	line := fmt.Sprintf(in.Lang.Pick("_Änderung seit dem vorherigen Review_ (`%s` .. `%s`)",
		"_Change since the previous review_ (`%s` .. `%s`)"),
		ShortSHA(in.IncrementalFrom, 10), ShortSHA(in.ReviewedCommit, 10))
	// A sentinel says nothing: dropped.
	if change := strings.TrimSpace(in.Summary.LatestPush); change != "" && !IsNoneSentinel(change) {
		line += ": " + change
	}
	return wrapParagraph(line)
}

// oneLine is model text as one list item holds it: every run of
// whitespace, newlines included, one space.
func oneLine(s string) string {
	return strings.Join(strings.Fields(s), " ")
}

func renderStrengths(in SummaryInput) string {
	p := in.Lang.Pick
	heading := p("### Stärken", "### Strengths")
	var b strings.Builder
	b.WriteString(heading)
	for _, s := range in.Summary.Strengths {
		if s = oneLine(s); s != "" && !IsNoneSentinel(s) {
			b.WriteString("\n" + WrapProse("- "+s))
		}
	}
	if b.Len() == len(heading) {
		return ""
	}
	return b.String()
}

// renderFocus is the places the model says to read first, each checked
// against the diff (inference.ValidateFocus): never a finding.
func renderFocus(in SummaryInput) string {
	p := in.Lang.Pick
	lines := []string{p("### Review-Fokus", "### Review focus")}
	for _, f := range in.Focus {
		lines = append(lines, WrapProse(fmt.Sprintf("- `%s:%d` — %s", f.File, f.Line, f.Why)))
	}
	return strings.Join(lines, "\n")
}

// The prompt quotes its sentinels in English, and the German output block
// asks for quoted fixed sentences in German, so either language arrives. A
// section with only one of them is left out.
const coverageNotAssessable = "Test coverage not assessable from diff alone."

// coverageNotAssessableDE is the same sentence as a German review writes it.
const coverageNotAssessableDE = "Testabdeckung allein aus dem Diff nicht beurteilbar."

// IsNoneSentinel reports whether s is the prompt's "None." / "None notable."
// sentinel, in English or German.
func IsNoneSentinel(s string) bool {
	switch strings.ToLower(strings.TrimSuffix(strings.TrimSpace(s), ".")) {
	case "none", "none notable", "keine", "keines", "nichts", "nichts auffälliges", "nichts nennenswertes":
		return true
	}
	return false
}

// notAssessable reports whether a test-coverage sentence only says the diff
// cannot tell, in English or German.
func notAssessable(s string) bool {
	s = strings.TrimSpace(s)
	return strings.EqualFold(s, coverageNotAssessable) || strings.EqualFold(s, coverageNotAssessableDE)
}

// renderAccounting is the line under the issues that says what the list
// leaves out: earlier findings this run retired and dropped ones. Empty when
// there is nothing to say, so a first review reads as before.
func renderAccounting(in SummaryInput) string {
	p := in.Lang.Pick
	var parts []string
	if in.EarlierUnknown {
		parts = append(parts, p("Frühere Findings nicht lesbar: die Liste zeigt nur diesen Lauf.",
			"Earlier findings unreadable: the list shows this run's only."))
	}
	if in.FixedEarlier > 0 {
		parts = append(parts, PluralIn(in.Lang, in.FixedEarlier, "früheres Finding", "frühere Findings",
			"earlier finding", "earlier findings")+p(" seit dem vorherigen Review behoben.", " fixed since the previous review."))
	}
	if in.Dropped > 0 {
		parts = append(parts, PluralIn(in.Lang, in.Dropped, "Finding", "Findings", "finding", "findings")+
			p(" von der Validierung verworfen.", " dropped by validation."))
	}
	if len(parts) == 0 {
		return ""
	}
	return "_" + strings.Join(parts, " ") + "_"
}

// listedFinding is one line of the PR summary's issue list.
type listedFinding struct {
	inference.ReviewFinding
	isNew bool
}

// maxListedFindings caps the PR summary's issue list (user, 2026-10-28);
// the rest are counted under it, issues first in either part.
const maxListedFindings = 30

// prFindings is every open finding of the PR, issues first; within a
// severity blocking tasks first, then the earlier ones, in the order they
// were posted.
func prFindings(in SummaryInput) []listedFinding {
	all := make([]listedFinding, 0, len(in.EarlierOpen)+len(in.Findings))
	for _, f := range in.EarlierOpen {
		all = append(all, listedFinding{ReviewFinding: f})
	}
	for _, f := range in.Findings {
		all = append(all, listedFinding{ReviewFinding: f, isNew: true})
	}
	slices.SortStableFunc(all, func(a, b listedFinding) int {
		return inference.CompareFindings(a.ReviewFinding, b.ReviewFinding)
	})
	return all
}

// renderIssues lists every open finding of the PR as a numbered headline;
// the detail lives on the inline comments. This run's are marked new when
// earlier ones are listed beside them.
func renderIssues(in SummaryInput) string {
	p := in.Lang.Pick
	lines := []string{p("### Probleme und Vorschläge", "### Issues and suggestions")}
	accounting := renderAccounting(in)
	all := prFindings(in)
	if len(all) == 0 && in.Cut == 0 {
		none := p("\nKeine.", "\nNone.")
		if accounting != "" {
			return lines[0] + none + "\n\n" + accounting
		}
		return lines[0] + none
	}

	securityCount, taskCount := 0, 0
	for _, f := range all {
		if isSecurity(f.ReviewFinding) {
			securityCount++
		}
		if f.IsTask() {
			taskCount++
		}
	}
	// Open blocking tasks first: they hold the merge where the repo's
	// "incomplete tasks" merge check is on.
	if taskCount > 0 {
		lines = append(lines, "- "+PluralIn(in.Lang, taskCount,
			"offener blockierender Task", "offene blockierende Tasks", "open blocking task", "open blocking tasks")+
			fmt.Sprintf(p(": Der Merge wartet, bis sie erledigt sind (blockierende Regeln aus %s).",
				": the merge waits until they are resolved (blocking rules from %s)."), in.mdName()))
	}
	if securityCount > 0 {
		lines = append(lines, fmt.Sprintf(p("- %s 🔒 — sorgfältig prüfen", "- %s 🔒 — review carefully"),
			PluralIn(in.Lang, securityCount, "mögliches Sicherheitsproblem", "mögliche Sicherheitsprobleme",
				"potential security issue", "potential security issues")))
	}
	if in.Cut > 0 {
		// Says what was not posted, not what is listed: the list has its own
		// cap. The verdict counts the cut ones, so the summary names them.
		lines = append(lines, "- "+PluralIn(in.Lang, in.Cut,
			"weiteres neues Finding", "weitere neue Findings", "more new finding", "more new findings")+
			p(" über dem Kommentar-Limit nicht gepostet.", " over the comment cap not posted."))
	}
	if securityCount > 0 || in.Cut > 0 || taskCount > 0 {
		lines = append(lines, "")
	}
	markNew := len(in.EarlierOpen) > 0
	shown := all[:min(len(all), maxListedFindings)]
	for i, f := range shown {
		headline := ""
		if f.Headline != nil {
			headline = oneLine(*f.Headline)
		}
		if headline == "" {
			headline = p("(keine Beschreibung)", "(no description)")
			if f.Comment != "" {
				first, _, _ := strings.Cut(f.Comment, "\n")
				headline = oneLine(first)
			}
		}
		if f.IsTask() {
			headline += p(" _(blockierender Task)_", " _(blocking task)_")
		}
		if markNew && f.isNew {
			headline += p(" _(neu)_", " _(new)_")
		}
		lines = append(lines, fmt.Sprintf("%d. %s", i+1, headline))
	}
	if more := len(all) - len(shown); more > 0 {
		lines = append(lines, p("- … und ", "- … and ")+PluralIn(in.Lang, more,
			"weiteres offenes Finding.", "weitere offene Findings.", "more open finding.", "more open findings."))
	}
	if accounting != "" {
		lines = append(lines, "", accounting)
	}
	return strings.Join(lines, "\n")
}

// renderTicket shows the ticket and the requirements proven implemented,
// never one as unmet and never a verdict over the ticket: a PR is a delta,
// so "not met" is never proven (the requirement can be met outside it), and
// a count of the proven ones would need a total only the model gives. An
// unmet requirement that reaches here anyway is left out.
func renderTicket(in SummaryInput) string {
	var reqs []inference.ComplianceRequirement
	if in.TicketComplianceCheck {
		for _, r := range in.ComplianceRequirements {
			if r.Met {
				reqs = append(reqs, r)
			}
		}
	}
	hasCompliance := len(reqs) > 0
	p := in.Lang.Pick

	heading := "### Ticket"
	if hasCompliance {
		heading = p("### Belegt umgesetzt", "### Shown implemented")
	}

	lines := []string{heading}
	if in.ParentTicket != nil {
		lines = append(lines, fmt.Sprintf("**[%s](%s)** — %s", in.ParentTicket.Key, in.ParentTicket.URL, in.ParentTicket.Title))
		lines = append(lines, fmt.Sprintf("**↳ [%s](%s)** — %s", in.Ticket.Key, in.Ticket.URL, in.Ticket.Title))
	} else {
		lines = append(lines, fmt.Sprintf("**[%s](%s)** — %s", in.Ticket.Key, in.Ticket.URL, in.Ticket.Title))
	}

	if hasCompliance {
		labels := CriterionLabels(in.Ticket, in.ParentTicket)
		for _, r := range reqs {
			requirement := labelRequirement(r.Requirement, labels)
			if requirement == "" {
				requirement = "???"
			}
			lines = append(lines, fmt.Sprintf("- %s ✅", requirement))
		}
		if in.ComplianceHistoryUnknown {
			lines = append(lines, p("_Nur aus der Änderung seit dem vorherigen Review belegt: der Diff des ganzen PRs war nicht lesbar_",
				"_Shown from the change since the previous review only: the PR's whole diff could not be read_"))
		}
		return strings.Join(lines, "\n")
	}

	// Order matters: a missing AC means there was nothing to extract, so
	// "extraction failed" would be misleading. Ticket-side conditions are
	// checked before LLM-side ones.
	var reason string
	switch {
	case !in.TicketComplianceCheck:
		reason = p("_Compliance-Prüfung in den Einstellungen deaktiviert_", "_Compliance check disabled in config_")
	case in.Ticket.AcceptanceCriteria == "" && in.JiraUnavailable:
		// The parent, where a subtask's criteria usually live, was never
		// read: "none found" would be false.
		reason = p("_Akzeptanzkriterien nicht geprüft: Jira lieferte das Parent-Ticket nicht_",
			"_Acceptance criteria not checked: Jira did not serve the parent ticket_")
	case in.Ticket.AcceptanceCriteria == "":
		reason = p("_Keine Akzeptanzkriterien im Ticket gefunden_", "_No acceptance criteria found in ticket_")
	case in.ComplianceExtractionFailed:
		reason = p("_Compliance-Auswertung im LLM-Review fehlgeschlagen — siehe Logs_",
			"_Compliance extraction failed during LLM review — check logs_")
	case in.ComplianceHistoryUnknown:
		// What earlier pushes implemented could not be checked: "none
		// shown" would be a claim about lines nobody read.
		reason = p("_Anforderungen nicht geprüft: der Diff des ganzen PRs war nicht lesbar_",
			"_Requirements not checked: the PR's whole diff could not be read_")
	default:
		reason = p("_Keine Anforderung im Code belegt_", "_No requirement shown implemented in the code_")
	}
	return strings.Join(append(lines, reason), "\n")
}

func renderRecommendation(in SummaryInput) string {
	p := in.Lang.Pick
	labels := verdictLabels[in.Lang.Or(lang.DE)]
	label, ok := labels[in.Summary.VerdictDecision]
	if !ok {
		label = labels[inference.DefaultVerdictDecision]
	}
	rationale := cmp.Or(WrapProse(strings.TrimSpace(in.Summary.VerdictRationale)),
		p("_Keine Begründung angegeben._", "_No rationale provided._"))
	return fmt.Sprintf(p("### Empfehlung\n**%s** — %s", "### Recommendation\n**%s** — %s"), label, rationale)
}

// renderFootnote is the footer under a rule: a bullet for each thing the
// author can act on, then one telemetry line ending in the PR's dashboard
// page. Everything else (tokens, prompt parts, cross-file symbols, key
// spend) lives on that page and its run pages, not in the PR (decided).
func renderFootnote(in SummaryInput) string {
	p := in.Lang.Pick
	var warn []string

	if in.AgentsMDEmpty {
		// Every review, so an AGENTS.md emptied by accident shows (user,
		// 2026-11-23). Nested files may still carry tokens: the bloat line
		// below counts them, and "without project rules" would be wrong.
		line := p(
			"`%s` ist leer: Review ohne Projektregeln. Invarianten und Konventionen dort machen es gezielter. ℹ️",
			"`%s` is empty: reviewed without project rules. Invariants and conventions there make it more targeted. ℹ️")
		if len(in.AgentsMDNested) > 0 {
			line = p(
				"`%s` im Root ist leer: Projektregeln nur aus Unterordnern. Invarianten und Konventionen dort machen das Review gezielter. ℹ️",
				"Root `%s` is empty: project rules from subdirectories only. Invariants and conventions there make the review more targeted. ℹ️")
		}
		warn = append(warn, fmt.Sprintf(line, in.mdName()))
		if line := agentsMDBloatLine(in); line != "" {
			warn = append(warn, line)
		}
	} else if !in.AgentsMDFound {
		warn = append(warn, fmt.Sprintf(p(
			"Tipp: Eine `%s` mit dem, was im Code nicht steht (Invarianten, Konventionen, Entscheide), "+
				"macht das Review gezielter. 💡",
			"Tip: `%s` with what the code does not show (invariants, conventions, decisions) "+
				"makes the review more targeted. 💡"),
			in.mdName()))
	} else if line := agentsMDBloatLine(in); line != "" {
		warn = append(warn, line)
	}
	// The nested files that applied: a monorepo's author learns which
	// rules this review held the PR to (user, 2026-11-22). None, no line:
	// the root file alone is true of every reviewed PR.
	if len(in.AgentsMDNested) > 0 {
		paths := make([]string, len(in.AgentsMDNested))
		for i, f := range in.AgentsMDNested {
			paths[i] = f.Path
		}
		warn = append(warn, p("Zusätzlich angewendet: ", "Also applied: ")+codeList(paths)+" ℹ️")
	}
	for _, reason := range []string{LeftTokenLimit, LeftOversize} {
		var paths []string
		for _, l := range in.AgentsMDLeftOut {
			if l.Reason == reason {
				paths = append(paths, l.Path)
			}
		}
		if len(paths) > 0 {
			warn = append(warn, leftOutLabel(in.Lang, reason, in.mdName())+codeList(paths)+" ⚠️")
		}
	}
	// A lookup cut short is one line, never the paths it missed: most
	// candidate directories hold no file at all.
	switch in.AgentsMDIncomplete {
	case LookupUnreadable:
		warn = append(warn, fmt.Sprintf(p("Suche nach %s in Unterordnern abgebrochen (Bitbucket-Fehler) ⚠️",
			"Lookup of %s below the root stopped (Bitbucket error) ⚠️"), in.mdName()))
	case LookupProbeCap:
		warn = append(warn, fmt.Sprintf(p("Nicht jeder Ordner auf eine %s geprüft (zu viele Ordner im PR) ⚠️",
			"Not every directory checked for %s (too many in this PR) ⚠️"), in.mdName()))
	}
	// Only when Jira is on: "Jira is not enabled" is true of every PR of the
	// team and gives the author nothing to do.
	// "Unavailable", not "unreachable": a team's own token rejected or
	// unreadable lands here too, with Jira itself up.
	switch {
	case in.JiraUnavailable && in.Ticket != nil:
		warn = append(warn, p("Jira nicht verfügbar, Parent-Ticket nicht geprüft ⚠️",
			"Jira unavailable, parent ticket not checked ⚠️"))
	case in.JiraUnavailable:
		warn = append(warn, p("Jira nicht verfügbar, Ticket-Prüfung übersprungen ⚠️",
			"Jira unavailable, ticket check skipped ⚠️"))
	case in.Ticket == nil && in.JiraEnabled:
		warn = append(warn, p("Kein Ticket in Branch-Name oder PR-Titel gefunden ℹ️",
			"No ticket found in branch name or PR title ℹ️"))
	}
	if len(in.SkippedFiles) > 0 {
		warn = append(warn, p("Nicht geprüft (zu gross): ", "Not reviewed (too large): ")+baseNames(in.SkippedFiles)+" ⚠️")
	}
	if len(in.OverBudgetFiles) > 0 {
		warn = append(warn, p("Nicht geprüft (PR über dem Token-Budget des Modells): ",
			"Not reviewed (PR over the model's token budget): ")+baseNames(in.OverBudgetFiles)+" ⚠️")
	}
	if len(in.ContentSkippedFiles) > 0 {
		warn = append(warn, p("Ohne vollen Datei-Kontext geprüft (zu gross): ",
			"Reviewed without full file context (too large): ")+baseNames(in.ContentSkippedFiles)+" ⚠️")
	}

	tele := telemetryLine(in)
	if len(warn) == 0 && tele == "" {
		return ""
	}
	var b strings.Builder
	b.WriteString("---")
	for _, line := range warn {
		b.WriteString("\n- _" + line + "_")
	}
	if tele != "" {
		if len(warn) > 0 {
			b.WriteString("\n")
		}
		b.WriteString("\n_" + tele + "_")
	}
	return b.String()
}

// telemetryLine is the footer's one line of figures: model, files, lines,
// elapsed, cost, and the link to the PR's page.
func telemetryLine(in SummaryInput) string {
	p := in.Lang.Pick
	var parts []string
	if in.ModelLabel != "" {
		parts = append(parts, "`"+in.ModelLabel+"`")
	}
	// Every reviewable file, over the same set as the +/- lines. How many of
	// them were not reviewed is counted from the warning lines above (size
	// gate and token budget), so the two never disagree.
	if in.FilesCountsSet {
		files := PluralIn(in.Lang, in.TotalFiles, "Datei", "Dateien", "file", "files")
		if n := len(in.SkippedFiles) + len(in.OverBudgetFiles); n > 0 {
			files += fmt.Sprintf(p(", %d nicht geprüft", ", %d not reviewed"), n)
		}
		parts = append(parts, files)
	}
	if d := diffParts(in.DiffAdded, in.DiffRemoved); d != "" {
		parts = append(parts, d)
	}
	if in.ElapsedPresent {
		parts = append(parts, Elapsed(in.ElapsedSeconds))
	}
	// A summary is always a review that called the model, so a missing cost
	// is an unpriced call: said so, never $0.00, and with no PR total, which
	// is only read when this run is priced.
	if in.RunCostUSD != nil {
		cost := fmt.Sprintf("$%.2f", *in.RunCostUSD)
		if in.CumulativeCostUSD != nil {
			cost += fmt.Sprintf(p(", PR $%.2f von $%.2f", ", PR $%.2f of $%.2f"), *in.CumulativeCostUSD, in.MaxPRCostUSD)
		}
		parts = append(parts, cost)
	} else {
		parts = append(parts, p("Kosten nicht gemeldet", "cost not reported"))
	}
	if in.PRURL != "" {
		parts = append(parts, fmt.Sprintf(p("[Details zum Review](%s)", "[Review details](%s)"), in.PRURL))
	}
	return strings.Join(parts, " · ")
}

// Elapsed is a run's wall clock as the dashboard prints it: 850ms, 12.3s,
// 1m 13s. Each form is rounded before it is chosen, so 59.96s reads 1m 0s,
// never 60.0s, and 119.5s reads 2m 0s, never 1m 60s.
func Elapsed(seconds float64) string {
	ms := int64(math.Round(seconds * 1000))
	tenths := int64(math.Round(float64(ms) / 100))
	switch {
	case ms < 1000:
		return fmt.Sprintf("%dms", ms)
	case tenths < 600:
		return fmt.Sprintf("%d.%ds", tenths/10, tenths%10)
	}
	total := int64(math.Round(float64(ms) / 1000))
	return fmt.Sprintf("%dm %ds", total/60, total%60)
}

// AgentsMDFile is one nested AGENTS.md the prompt carried.
type AgentsMDFile struct {
	Path   string
	Tokens int
}

// AgentsMDLeft is one nested AGENTS.md that applied but was left out.
type AgentsMDLeft struct {
	Path   string
	Reason string
}

// Why a nested AGENTS.md was left out (store.AgentsMDLeft's values).
const (
	LeftTokenLimit = "token_limit"
	LeftOversize   = "oversize"
)

// Why the nested lookup did not probe every candidate directory
// (store.AgentsMDFacts.Incomplete's values).
const (
	LookupProbeCap   = "probe_cap"
	LookupUnreadable = "unreadable"
)

func leftOutLabel(l lang.Lang, reason, name string) string {
	if reason == LeftOversize {
		return l.Pick("Nicht berücksichtigt (Datei zu gross): ", "Not used (file too large): ")
	}
	return fmt.Sprintf(l.Pick("Nicht berücksichtigt (über dem %s-Token-Limit): ",
		"Not used (over the %s token limit): "), name)
}

// mdName is the team's rules file name, AGENTS.md when none was given.
func (in SummaryInput) mdName() string {
	return cmp.Or(in.AgentsMDName, config.DefaultAgentsMDName)
}

// bloatNamed is how many files the bloat line names, largest first.
const bloatNamed = 3

// agentsMDBloatLine warns when what the prompt carries of AGENTS.md, the
// root and every nested file together, is over the soft threshold (user,
// 2026-11-22), and is empty otherwise: "AGENTS.md was used" is true of
// every reviewed PR and moved to the run page. With nested files it names
// the largest, so the author knows which one to trim.
func agentsMDBloatLine(in SummaryInput) string {
	p := in.Lang.Pick
	tokens := in.AgentsMDTokens
	for _, f := range in.AgentsMDNested {
		tokens += f.Tokens
	}
	if in.AgentsMDWarnTokens <= 0 || tokens <= in.AgentsMDWarnTokens {
		return ""
	}
	if len(in.AgentsMDNested) == 0 {
		return fmt.Sprintf(p("`%s` belegt ~%d von %d Tokens (%d%%) — droht den Kontext aufzublähen, besser kürzen ⚠️",
			"`%s` takes ~%d of %d tokens (%d%%) — risk of context bloat, consider trimming ⚠️"),
			in.mdName(), tokens, in.AgentsMDWarnTokens, pct(tokens, in.AgentsMDWarnTokens))
	}
	// A root not read (0 tokens) is nothing to trim: not named.
	var files []AgentsMDFile
	if in.AgentsMDTokens > 0 {
		files = append(files, AgentsMDFile{Path: in.mdName(), Tokens: in.AgentsMDTokens})
	}
	files = append(files, in.AgentsMDNested...)
	slices.SortStableFunc(files, func(a, b AgentsMDFile) int { return b.Tokens - a.Tokens })
	var named []string
	for _, f := range files[:min(len(files), bloatNamed)] {
		named = append(named, fmt.Sprintf("`%s` ~%d", f.Path, f.Tokens))
	}
	return fmt.Sprintf(p("`%s`-Dateien belegen zusammen ~%d von %d Tokens (%d%%), am meisten: %s — droht den Kontext aufzublähen, besser kürzen ⚠️",
		"`%s` files take ~%d of %d tokens together (%d%%), largest: %s — risk of context bloat, consider trimming ⚠️"),
		in.mdName(), tokens, in.AgentsMDWarnTokens, pct(tokens, in.AgentsMDWarnTokens), strings.Join(named, ", "))
}

func diffParts(added, removed int) string {
	var parts []string
	if added != 0 {
		parts = append(parts, fmt.Sprintf("+%d", added))
	}
	if removed != 0 {
		parts = append(parts, fmt.Sprintf("-%d", removed))
	}
	return strings.Join(parts, " / ")
}

// codeList is paths in full, each in backticks: every AGENTS.md has the
// same base name.
func codeList(paths []string) string {
	out := make([]string, len(paths))
	for i, p := range paths {
		out[i] = "`" + p + "`"
	}
	return strings.Join(out, ", ")
}

// baseNames renders a comma-separated list of quoted file basenames.
//
// path.Base("") is ".", not "", so the empty case is guarded rather than
// left to path.Base.
func baseNames(paths []string) string {
	out := make([]string, len(paths))
	for i, p := range paths {
		name := ""
		if p != "" {
			name = path.Base(p)
		}
		out[i] = "`" + name + "`"
	}
	return strings.Join(out, ", ")
}

// ShortSHA truncates a commit to n characters for log lines and notices.
func ShortSHA(s string, n int) string {
	if len(s) > n {
		return s[:n]
	}
	return s
}
