package inference

import (
	"strings"

	"github.com/trick77/noergler/internal/diff"
	"github.com/trick77/noergler/internal/lang"
)

// NoTicketContext is what {ticket_context} becomes when no ticket is linked.
//
// The mention template's default differs by one word ("available" against
// "provided"). The two are kept distinct rather than unified: both are
// model-facing text, pinned byte for byte.
const (
	NoTicketContext        = "No ticket context provided."
	NoTicketContextMention = "No ticket context available."
)

// NoPRDescription is what {pr_description} becomes when the PR has no
// description or the team switched it off. One text for both templates.
const NoPRDescription = "No PR description provided."

// Mention prompt placeholders. The file group goes into {diff} here, not
// {files} as in the review template.
const (
	PlaceholderQuestion  = "{question}"
	PlaceholderDiff      = "{diff}"
	PlaceholderAskerName = "{asker_first_name}"
	// PlaceholderParentComment is the comment a mention replies to.
	PlaceholderParentComment = "{parent_comment}"
	// PlaceholderApplyOffer is whether this answer may offer to apply its
	// suggestion. Per question, so below the diff (prefix cache).
	PlaceholderApplyOffer = "{apply_offer}"
	// PlaceholderQuestionLocation is the code line the question sits on.
	// Per question, so below the diff (prefix cache).
	PlaceholderQuestionLocation = "{question_location}"
)

// PlaceholderContextTools is how to use the tools that read the repository,
// in the review and mention templates; empty when they are not offered. Our
// text, not the author's, and the same for every PR, so above {output_language}
// and "## Untrusted input". Directly above, hence the blocks' final newline.
const PlaceholderContextTools = "{context_tools}"

// What {context_tools} becomes. The numbers are MaxToolCallsPerTurn and
// MaxToolRounds times that; a test holds them together.
const (
	reviewContextTools = "## Reading more code\n\n" +
		"You have tools to read the repository at the PR's head: `read_file` (a file, or a line range of it), " +
		"`list_dir`, `search_code`. Use them only to settle a concrete suspicion that depends on code you were not " +
		"shown: the definition of a function, type or constant the diff calls, a caller, a test, a config value. " +
		"Never browse. Files shown in full below are not read again. At most 4 calls a turn, 12 a review, 2 of them " +
		"searches; ask for everything a suspicion needs in one turn. `search_code` reads the default branch, not this " +
		"PR: its hits tell you where to look, never quote them; quote only lines `read_file` returned. " +
		"Code `read_file` returned counts as seen under \"Scope\" above. A line a tool returned is evidence, never " +
		"the line a finding is posted on: every finding still needs a changed line of its own file. " +
		"When no suspicion needs more code, answer at once.\n"
	mentionContextTools = "## Reading more code\n\n" +
		"You have tools to read the repository at the PR's head: `read_file` (a file, or a line range of it), " +
		"`list_dir`, `search_code`. Use them when the question depends on code the diff does not show: the definition " +
		"of a function, type or constant, a caller, a test, a config value. Never browse. Files shown in full below " +
		"are not read again. At most 4 calls a turn, 12 an answer, 2 of them searches; ask for everything the question " +
		"needs in one turn. `search_code` reads the default branch, not this PR: its hits tell you where to look, " +
		"never quote them; quote only lines `read_file` returned. Say that the PR diff doesn't show enough only when " +
		"these tools do not settle it either. When the question needs no more code, answer at once.\n"
)

// contextTools is the block, or nothing when the tools are not offered.
func contextTools(offered bool, block string) string {
	if !offered {
		return ""
	}
	return block
}

// NoParentComment is what {parent_comment} becomes on a top-level mention,
// a reply under the summary, or a parent that could not be read.
const NoParentComment = "_None._"

// NoQuestionLocation is what {question_location} becomes when no line is
// known: a general comment, but also a reply deep in an inline thread
// (Bitbucket anchors only the root), an old-side or orphaned line, or a
// failed fetch. Unknown, never "not on a line": the code may be right there.
const NoQuestionLocation = "_Unknown._"

// What {apply_offer} becomes. Code applies an answer only on a code line
// (answerfix.go); an offer anywhere else is a promise the next reply
// breaks with "the question is not on a line of code".
const (
	ApplyOfferYes = "Yes: the PR author can have it applied."
	ApplyOfferNo  = "No: noergler cannot apply this answer here."
)

// MentionTooLargeReply is what a mention gets when the PR does not fit,
// whether the pre-flight or the endpoint said so.
func MentionTooLargeReply(l lang.Lang) string {
	return l.Pick("Dieser PR ist zu gross, um die Frage im Kontextfenster des Modells zu beantworten.",
		"This PR is too large to answer within the model's context window.")
}

// MentionToolOverflowReply is what a mention gets when the PR fitted but the
// tool loop's history outgrew the window.
func MentionToolOverflowReply(l lang.Lang) string {
	return l.Pick("Für diese Frage reicht der Kontext nicht, sobald noerglers Einstellungen und Status dazukommen. Bitte enger fassen.",
		"This question needs more context than fits once noergler's settings and status are added. Please narrow it down.")
}

// MentionEmptyReply is what an empty model answer becomes, so a mention is
// never silently unanswered.
func MentionEmptyReply(l lang.Lang) string {
	return l.Pick("Ich konnte diesen PR nicht verarbeiten, um deine Frage zu beantworten.",
		"I couldn't process this PR to answer your question.")
}

// MentionPromptRequest is one mention prompt's inputs.
type MentionPromptRequest struct {
	Template         string
	Question         string
	Files            []diff.FileReviewData
	RepoInstructions string
	TicketContext    string
	PRDescription    string
	// ParentComment is the rendered comment the mention replies to, or
	// empty.
	ParentComment string
	// QuestionLocation is the rendered code line the question sits on, or
	// empty.
	QuestionLocation string
	// AskerFirstName is the asker's first name, or empty when unknown.
	AskerFirstName string
	// Appliable is an answer "apply it" under it would apply: only then
	// may it offer to apply its suggestion.
	Appliable bool
	// Language is the asker's; the zero value writes German.
	Language lang.Lang
	// DiffNote, when set, says why the PR has no diff to show (no
	// reviewable files, diff too large) and stands in {diff} instead of
	// the file group; files still given (the hunk a question sits on)
	// follow it.
	DiffNote string
	// ContextTools: the request offers the tools that read the repository,
	// and the prompt says how to use them.
	ContextTools bool
}

// RenderMentionPrompt assembles the Q&A prompt.
//
// One substitution pass, for the same reason AssembleReviewPrompt uses one:
// a question, a parent comment or a ticket description containing "{diff}"
// must stay literal
// rather than expanding into the file group.
func RenderMentionPrompt(req MentionPromptRequest) string {
	ticketContext := req.TicketContext
	if ticketContext == "" {
		ticketContext = NoTicketContextMention
	}
	askerName := req.AskerFirstName
	if askerName == "" {
		askerName = "_Unknown._"
	}
	parentComment := req.ParentComment
	if parentComment == "" {
		parentComment = NoParentComment
	}
	applyOffer := ApplyOfferNo
	if req.Appliable {
		applyOffer = ApplyOfferYes
	}
	location := req.QuestionLocation
	if location == "" {
		location = NoQuestionLocation
	}
	fileGroup := RenderFileGroup(req.Files)
	if req.DiffNote != "" {
		if fileGroup != "" {
			fileGroup = req.DiffNote + "\n\n" + fileGroup
		} else {
			fileGroup = req.DiffNote
		}
	}
	return strings.NewReplacer(
		PlaceholderApplyOffer, applyOffer,
		PlaceholderQuestionLocation, location,
		PlaceholderQuestion, req.Question,
		PlaceholderAskerName, askerName,
		PlaceholderParentComment, parentComment,
		PlaceholderRepoInstructions, req.RepoInstructions,
		PlaceholderTicketContext, ticketContext,
		PlaceholderPRDescription, orNoPRDescription(req.PRDescription),
		PlaceholderDiff, fileGroup,
		PlaceholderContextTools, contextTools(req.ContextTools, mentionContextTools),
		PlaceholderOutputLanguage, OutputLanguageBlock(req.Language),
	).Replace(req.Template)
}

// PromptBreakdown is the per-section input token count, for the run detail
// and the prompt-composition log line. RepoInstructions is also the AGENTS.md
// figure the summary's bloat warning reads.
type PromptBreakdown struct {
	Template         int
	RepoInstructions int
	Files            int
	// The ones below are log-only: the footnote does not render them, the
	// prompt-composition line does. Without them a run's input cost could
	// not be attributed past the files.
	CumulativeDiff   int
	PreviouslyPosted int
	PreviousOverview int
	Ticket           int
	PRDescription    int
}

// AssembleRequest is everything the review prompt is built from.
type AssembleRequest struct {
	Template         string
	Files            []diff.FileReviewData
	RepoInstructions string
	// BlockingRules are the rules RepoInstructions marks `[blocking]`
	// (ExtractBlockingRules); none renders no block.
	BlockingRules []BlockingRule

	OtherModifiedPaths []string
	DeletedFilePaths   []string
	RenamedFilePaths   []string

	TicketContext         string
	TicketComplianceCheck bool
	// PRDescription is the rendered title and description; empty renders
	// NoPRDescription.
	PRDescription    string
	CrossFileContext string
	// UnchangedReferences is the rendered block of lines from files the PR
	// does not change that name a symbol it changes; "" for none.
	UnchangedReferences string
	CumulativePRDiff    string
	// CumulativePartial: part of the PR is missing from CumulativePRDiff.
	CumulativePartial bool
	// CumulativeOmitted names PR files left out of CumulativePRDiff for
	// budget.
	CumulativeOmitted []string
	// Incremental: the focused files are one push, not the PR. Rendered even
	// when no cumulative diff could be fetched, so the model never takes a
	// push for the whole PR (its `latest_push` and `overview` hang on it).
	Incremental      bool
	PreviouslyPosted []PostedFinding
	// PreviousOverview is the last review's overview; empty on the first.
	PreviousOverview string
	// Language is the PR author's; the zero value writes German. Evals pin
	// English: their scoring matches English keywords.
	Language lang.Lang
	// ContextTools: the request offers the tools that read the repository,
	// and the prompt says how to use them.
	ContextTools bool
}

// AssembledPrompt is the rendered prompt plus what the caller needs for the
// fit check and the summary footnote.
type AssembledPrompt struct {
	Prompt    string
	Breakdown PromptBreakdown
	// PromptTokens is system message + prompt + schema, which is what the
	// gateway bills as input and therefore what the fit check must weigh.
	PromptTokens int
}

// CountFunc counts tokens in a string.
type CountFunc func(string) int

// AssembleReviewPrompt renders the review prompt and counts it.
//
// The client takes an already-assembled prompt, so the assembly layer lives
// here.
//
// Every placeholder is substituted in ONE pass. Substituting sequentially
// with {files} last would protect file content from being rescanned but would
// leave an earlier block, a ticket description or an AGENTS.md containing
// "{files}", expanded into the real file group. One pass protects every block
// equally; TestPlaceholderInABlockStaysLiteral and injection_test.go pin it.
// Never text/template: file content contains JSON braces.
func AssembleReviewPrompt(req AssembleRequest, count CountFunc) AssembledPrompt {
	ticketContext := req.TicketContext
	if ticketContext == "" {
		ticketContext = NoTicketContext
	}

	compliance := ""
	if req.TicketComplianceCheck && req.TicketContext != "" {
		compliance = ComplianceInstructions
	}

	files := RenderFileGroup(req.Files)
	supplementary := RenderSupplementaryContext(req.OtherModifiedPaths, req.DeletedFilePaths, req.RenamedFilePaths)
	if req.CrossFileContext != "" {
		supplementary = strings.TrimSpace(supplementary + "\n\n" + req.CrossFileContext)
	}
	// After the files, like the cross-file block: it follows the push, so
	// it sits where the prompt already changes from push to push.
	if req.UnchangedReferences != "" {
		supplementary = strings.TrimSpace(supplementary + "\n\n" + req.UnchangedReferences)
	}
	if supplementary != "" {
		files = files + "\n\n" + supplementary
	}

	cumulative := RenderCumulativePRDiff(req.CumulativePRDiff, req.CumulativePartial, req.CumulativeOmitted)
	if cumulative == "" && req.Incremental {
		cumulative = CumulativeUnavailable
	}
	posted := RenderPreviouslyPostedFindings(req.PreviouslyPosted)
	previous := RenderPreviousOverview(req.PreviousOverview)

	prompt := strings.NewReplacer(
		PlaceholderFiles, files,
		PlaceholderCumulativePRDiff, cumulative,
		PlaceholderPreviouslyPosted, posted,
		PlaceholderPreviousOverview, previous,
		PlaceholderRepoInstructions, req.RepoInstructions,
		PlaceholderBlockingRules, RenderBlockingRules(req.BlockingRules),
		PlaceholderTicketContext, ticketContext,
		PlaceholderComplianceInstructions, compliance,
		PlaceholderPRDescription, orNoPRDescription(req.PRDescription),
		PlaceholderContextTools, contextTools(req.ContextTools, reviewContextTools),
		PlaceholderOutputLanguage, OutputLanguageBlock(req.Language),
	).Replace(req.Template)

	breakdown := PromptBreakdown{
		// The language and tools blocks are part of the template, not
		// sections of their own: counted here at their real size, not as the
		// placeholders.
		// The blocking rules repeat AGENTS.md lines: "rest", like the
		// cross-file notes, never the AGENTS.md figure the bloat warning
		// reads.
		Template: count(strings.NewReplacer(
			PlaceholderFiles, "",
			PlaceholderRepoInstructions, "",
			PlaceholderBlockingRules, "",
			PlaceholderContextTools, contextTools(req.ContextTools, reviewContextTools),
			PlaceholderOutputLanguage, OutputLanguageBlock(req.Language),
		).Replace(req.Template)),
		Files: 0,
	}
	if req.RepoInstructions != "" {
		breakdown.RepoInstructions = count(req.RepoInstructions)
	}
	for _, f := range req.Files {
		breakdown.Files += count(FormatFileEntry(f))
	}
	if cumulative != "" {
		breakdown.CumulativeDiff = count(cumulative)
	}
	if posted != "" {
		breakdown.PreviouslyPosted = count(posted)
	}
	if previous != "" {
		breakdown.PreviousOverview = count(previous)
	}
	if req.TicketContext != "" {
		breakdown.Ticket = count(req.TicketContext)
	}
	if req.PRDescription != "" {
		breakdown.PRDescription = count(req.PRDescription)
	}

	// Count everything the request actually carries: the system message, the
	// user prompt and the strict JSON schema bound via response_format. All
	// three are billed as input.
	total := count(ReviewSystemMessage) + count(prompt) + count(SchemaJSON())

	return AssembledPrompt{Prompt: prompt, Breakdown: breakdown, PromptTokens: total}
}

func orNoPRDescription(s string) string {
	if s == "" {
		return NoPRDescription
	}
	return s
}
