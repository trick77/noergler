// Package review is the PR review pipeline: the guard order, the LLM call,
// the posted comments and the rows they leave behind.
//
// One Reviewer per team. The Bitbucket client and the store are shared by all
// teams; the inference client, review config, Jira client and riptide emitter
// belong to the team.
package review

import (
	"context"
	"errors"
	"log/slog"
	"time"

	"github.com/trick77/noergler/internal/bitbucket"
	"github.com/trick77/noergler/internal/gitrepo"
	"github.com/trick77/noergler/internal/inference"
	"github.com/trick77/noergler/internal/jira"
	"github.com/trick77/noergler/internal/lang"
	"github.com/trick77/noergler/internal/riptide"
	"github.com/trick77/noergler/internal/store"
	"github.com/trick77/ship/kit/logging"
)

// The interfaces below are declared consumer-side, deliberately: the
// adapters export concrete types and this package states what it needs of
// them. That keeps the fakes in the tests small and the dependency arrow
// pointing one way.

// BitbucketClient is the part of the Bitbucket adapter the pipeline uses.
type BitbucketClient interface {
	BotUsername() string
	CommentURL(project, repo string, prID, commentID int) string
	CommitURL(project, repo, commit string) string
	// EditFile is the one write to repository content: a fix the PR author
	// asked for. Never routed through outgoing's comment rewriting.
	EditFile(ctx context.Context, project, repo, branch, path, sourceCommitID, message string, content []byte) (string, error)
	// MergeStatus, GitRemote and BotIdentity serve a merge-conflict
	// request: its merge commit, pushed over git, is the other write to
	// repository content.
	MergeStatus(ctx context.Context, project, repo string, prID int) (bitbucket.MergeStatus, error)
	GitRemote(ctx context.Context, project, repo string, maxBytes int64) (gitrepo.Remote, error)
	BotIdentity(ctx context.Context) (name, email string, err error)
	FetchPRDiff(ctx context.Context, project, repo string, prID, contextLines int) (string, error)
	FetchPRChanges(ctx context.Context, project, repo string, prID int) ([]string, error)
	FetchPRChangeSet(ctx context.Context, project, repo string, prID int) (bitbucket.ChangeSet, error)
	FetchCommitDiff(ctx context.Context, project, repo string, prID int, fromCommit, toCommit string) (string, error)
	FetchFileContent(ctx context.Context, project, repo, commit, path string) (string, error)
	FetchFileBytes(ctx context.Context, project, repo, commit, path string) ([]byte, error)
	// ListDir serves the model's list_dir tool (contexttools.go).
	ListDir(ctx context.Context, project, repo, commit, path string, limit int) (entries []bitbucket.DirEntry, more bool, err error)
	PostInlineComment(ctx context.Context, project, repo string, prID int, file string, line int, rng bitbucket.Range, body string) (int, error)
	PostPRComment(ctx context.Context, project, repo string, prID int, text string) (id, version int, err error)
	ReplyToComment(ctx context.Context, project, repo string, prID, parentCommentID int, text string) (int, error)
	FetchPRComment(ctx context.Context, project, repo string, prID, commentID int) (*bitbucket.Comment, error)
	UpdatePRComment(ctx context.Context, project, repo string, prID, commentID, version int, text string) (int, error)
	ResolveCommentThread(ctx context.Context, project, repo string, prID, commentID int) error
	// FetchPRFileDiff, OpenTasks, PostPRTask, ResolveTask and
	// DefaultBranch serve the SNAPSHOT task (snapshottask.go);
	// PostInlineTask and ResolveTask a blocking rule's task (blocking.go).
	FetchPRFileDiff(ctx context.Context, project, repo string, prID int, path, srcPath string) (string, error)
	OpenTasks(ctx context.Context, project, repo string, prID int) ([]bitbucket.Comment, error)
	PostPRTask(ctx context.Context, project, repo string, prID int, text string) (int, error)
	PostInlineTask(ctx context.Context, project, repo string, prID int, file string, line int, rng bitbucket.Range, body string) (int, error)
	ResolveTask(ctx context.Context, project, repo string, prID, commentID int) error
	DefaultBranch(ctx context.Context, project, repo string) (string, error)
	// SearchCode serves the two code searches a review's code may make,
	// unchanged callers (references.go) and the rules files below the root
	// (nestedagents.go), and the model's search_code tool
	// (contexttools.go, at most maxContextSearches more).
	SearchCode(ctx context.Context, query string, limit int) ([]bitbucket.CodeHit, bool, error)
}

// JiraClient is the part of the Jira adapter the pipeline uses.
//
// FetchTicketWithParent is the only entry point, so the ticket is fetched
// once per review and never a second time while rendering the prompt block.
// A test pins this ("Jira fetched once per review").
type JiraClient interface {
	FetchTicketWithParent(ctx context.Context, key string) (ticket, parent *jira.Ticket, err error)
}

// RiptideEmitter is the part of the riptide adapter the pipeline uses.
type RiptideEmitter interface {
	Enabled() bool
	EmitPRCompleted(ctx context.Context, r riptide.Rollup)
}

// InferenceClient is the part of the inference client the pipeline uses.
type InferenceClient interface {
	Model() string
	// Label is Model plus the reasoning effort: what a reader sees in the
	// summary and what a run row stores.
	Label() string
	Ready() bool
	InputTokenBudget() int
	// FitCeiling is the most a request may occupy; the note call checks
	// the replayed conversation against it before spending anything.
	FitCeiling() int
	// TrustThreshold is trust.threshold: a rate-limited review counts
	// toward ignoring the PR only with a prompt above it.
	TrustThreshold() int
	// Vision is the profile's image support: without it no screenshot is
	// sent.
	Vision() bool
	// TimeoutOf is the bound behind a timed-out call's error (the call cap,
	// or a stream's header or idle bound); the timeout notices and log lines
	// quote it, so they name the bound that fired.
	TimeoutOf(err error) time.Duration
	Review(ctx context.Context, req inference.ReviewRequest) inference.ReviewResult
	Mention(ctx context.Context, req inference.MentionRequest) inference.MentionResult
	// Tools is the profile's tool support.
	Tools() bool
	// StartReview and StartMention are Review and Mention as a loop the
	// caller steps (stageToolRounds). Nil when no tools are offered, with
	// the reason when the request had some: make the plain call then.
	StartReview(req inference.ReviewRequest) (inference.Loop, string)
	StartMention(req inference.MentionRequest) (inference.Loop, string)
	// FindingFix is the fix call on its own, for a stepped mention whose
	// answer says apply; Mention and FindingReply make it themselves.
	FindingFix(ctx context.Context, req inference.FindingFixRequest) inference.FindingFixResult
	FindingReply(ctx context.Context, req inference.FindingReplyRequest) inference.FindingReplyResult
	ResolveConflict(ctx context.Context, req inference.ConflictRequest) inference.ConflictResult
	AlmanachNote(ctx context.Context, req inference.AlmanachNoteRequest) inference.AlmanachNoteResult
}

// Store is the part of the store the pipeline uses. Every call goes through
// safeDB: a DB fault must never fail a review.
type Store interface {
	UpsertPullRequest(ctx context.Context, u store.PRUpsert) (int64, error)
	GetLastReviewedCommit(ctx context.Context, k store.PRKey) (string, bool, error)
	// ReviewedDiffSHA256 is the full PR diff's fingerprint stored with the
	// pointer, "" when none.
	ReviewedDiffSHA256(ctx context.Context, k store.PRKey) (string, error)
	// The rewrite notice (rewritenotice.go): the PR's counter of full
	// reviews forced by rewritten history, and the PR's one and the
	// pusher's weekly notice, reserved before the post and given back when
	// it fails.
	IncrementRewriteFullReviews(ctx context.Context, prID int64) (count int, noticed bool, err error)
	ReserveRewriteNotice(ctx context.Context, prID int64, userID int, now time.Time) (store.RewriteReservation, bool, error)
	ReleaseRewriteNotice(ctx context.Context, prID int64, userID int, res store.RewriteReservation) error
	SetSummaryComment(ctx context.Context, prID int64, commentID, version int) error
	PRLinkToken(ctx context.Context, prID int64) (string, error)
	GetSummaryComment(ctx context.Context, prID int64) (*store.SummaryComment, error)
	// ConflictOffer and SetConflictOffer hold the open merge-conflict
	// offer comment of the PR row; 0 is none.
	ConflictOffer(ctx context.Context, prID int64) (int, error)
	SetConflictOffer(ctx context.Context, prID int64, commentID int) error
	// ConflictChoice and SetConflictChoice hold the open question to the
	// PR's author, which side of a conflict stands (nil: none).
	ConflictChoice(ctx context.Context, k store.PRKey) (*store.ConflictChoice, error)
	SetConflictChoice(ctx context.Context, k store.PRKey, c *store.ConflictChoice) error
	// SnapshotTasks (by the PR's key, with its row id; 0 = no row) and
	// SetSnapshotTasks hold the PR's SNAPSHOT tasks.
	SnapshotTasks(ctx context.Context, k store.PRKey) (int64, []store.SnapshotTask, error)
	SetSnapshotTasks(ctx context.Context, prID int64, tasks []store.SnapshotTask) error
	// RecordSnapshotTasks and RecordEngagement count acts with no table of
	// their own for the metrics (activity_events), each comment once.
	RecordSnapshotTasks(ctx context.Context, prID int64, ids []int) error
	RecordEngagement(ctx context.Context, k store.PRKey, commentID int, trigger, outcome string) (noRow bool, err error)
	GetSkipState(ctx context.Context, k store.PRKey) (*store.SkipState, error)
	MarkIgnored(ctx context.Context, k store.PRKey) error
	MarkStopped(ctx context.Context, k store.PRKey, by string) (int64, error)
	Reactivate(ctx context.Context, k store.PRKey) error
	// IncRateLimitFailures counts a rate-limited review above the trust
	// threshold and returns the new count, ResetRateLimitFailures zeroes it
	// after a successful review; MarkRateLimited ignores the PR for good.
	IncRateLimitFailures(ctx context.Context, k store.PRKey) (int, error)
	ResetRateLimitFailures(ctx context.Context, k store.PRKey) error
	MarkRateLimited(ctx context.Context, k store.PRKey) error
	MarkMerged(ctx context.Context, k store.PRKey) error
	MarkDeclined(ctx context.Context, k store.PRKey) error
	MarkDeleted(ctx context.Context, k store.PRKey) error
	InsertRun(ctx context.Context, r store.Run) (int64, error)
	LastSummary(ctx context.Context, k store.PRKey) (*store.PRSummary, error)
	InsertAttempt(ctx context.Context, a store.Attempt) (int64, error)
	InsertRunDetail(ctx context.Context, attemptID int64, p store.Pipeline) error
	InsertFinding(ctx context.Context, f store.Finding) error
	ExistingFindings(ctx context.Context, k store.PRKey) ([]store.Finding, error)
	MarkFindingFixed(ctx context.Context, findingID, runID int64) error
	// MarkFindingApplied retires a finding whose suggestion the author
	// applied in Bitbucket (fixed.go).
	MarkFindingApplied(ctx context.Context, findingID, runID int64) error
	MarkFindingClosed(ctx context.Context, findingID int64) error
	// MarkRuleRemoved settles a task whose rule left AGENTS.md (blocking.go).
	MarkRuleRemoved(ctx context.Context, findingID int64) error
	MarkFindingOpen(ctx context.Context, findingID int64) error
	FindingByComment(ctx context.Context, k store.PRKey, commentID int) (*store.Finding, error)
	FindingByID(ctx context.Context, k store.PRKey, id int64) (*store.Finding, error)
	MarkFindingReplied(ctx context.Context, findingID int64, dispute *string) error
	RecordFindingFix(ctx context.Context, k store.PRKey, x store.FindingFix) (bool, error)
	AnswerFixCommit(ctx context.Context, answerCommentID int) (string, error)
	// Dispute signals: read and written on the finding-reply path only.
	OpenDisputeSignals(ctx context.Context, team, project, repo string, windowDays, limit int) ([]store.DisputeSignal, error)
	DisputeSignalPRs(ctx context.Context, signalID int64, windowDays int, exclude store.PRKey) ([]store.DisputePR, error)
	RecordDisputeOccurrence(ctx context.Context, team string, k store.PRKey, signalID, findingID int64, rule string) (int64, error)
	InsertBotReply(ctx context.Context, k store.PRKey, commentID int, kind string) error
	InsertFindingBotReply(ctx context.Context, k store.PRKey, commentID int, kind string, findingID int64) error
	InsertAnswerBotReply(ctx context.Context, k store.PRKey, commentID int, anchor *store.BotReplyAnchor, source int) error
	BotReplyByComment(ctx context.Context, k store.PRKey, commentID int) (*store.BotReply, error)
	PRCost(ctx context.Context, k store.PRKey) (*int64, error)
	PRCapState(ctx context.Context, k store.PRKey) (int64, *int64, error)
	InsertCommentCall(ctx context.Context, team string, k store.PRKey, kind string, commentID int64, c store.LLMCall) error
	FreezeFinalCost(ctx context.Context, k store.PRKey) (*int64, error)
	ClaimRollup(ctx context.Context, k store.PRKey, final store.RollupFinal) (*store.RollupSnapshot, error)
	PRStatus(ctx context.Context, k store.PRKey, team string) (*store.PRStatus, error)
	// The team's spend and reviewed PRs since a window start, for team_cost.
	TeamTotalsSince(ctx context.Context, team string, since time.Time) (store.Totals, error)
	TeamReviewedPRsSince(ctx context.Context, team string, since time.Time) (int, error)
	UserLanguage(ctx context.Context, userName string) (lang.Lang, error)
	SetUserLanguage(ctx context.Context, userName string, l lang.Lang) error
	// The Almanach feed: one note per PR, replaced per round, stamped at
	// merge, sent on, and its own call ledger.
	UpsertAlmanachNote(ctx context.Context, n store.AlmanachNote) (string, error)
	FinalizeAlmanachNote(ctx context.Context, k store.PRKey, team string, f store.AlmanachFinal) (bool, error)
	DeleteAlmanachNote(ctx context.Context, k store.PRKey) error
	MarkAlmanachEmitted(ctx context.Context, k store.PRKey, runID int64, ignored bool) error
	PendingAlmanachNotes(ctx context.Context, team string, limit int) ([]store.AlmanachPending, error)
	InsertAlmanachCall(ctx context.Context, c store.AlmanachCall) error
	AlmanachNoteStatus(ctx context.Context, k store.PRKey) (store.AlmanachNoteState, bool, error)
	// What the model said per screenshot pair, kept so the summary's Visual
	// changes section stays the PR's without re-sending images.
	VisualChanges(ctx context.Context, k store.PRKey) (map[store.VisualPair]string, error)
	InsertVisualChange(ctx context.Context, k store.PRKey, p store.VisualPair, text, model string) error
}

// TokenCounter counts tokens in a string.
type TokenCounter interface {
	Count(text string) int
}

// safeDB runs a store call and swallows its failure.
//
// Every store call in the review path fails open, because a DB fault must
// never fail a review; most go through this wrapper. The zero value of T is
// the fallback, which for the pointer and slice returns here is the same
// "not found" the callers already handle. Where that "not found" would log
// a wrong cause (ClaimRollup, FinalizeAlmanachNote, the merge's note reads,
// PendingAlmanachNotes), the caller checks the error itself, warns and
// carries on: never tidy those back into safeDB.
func safeDB[T any](ctx context.Context, log *slog.Logger, what string, fn func() (T, error)) T {
	v, err := fn()
	if err != nil {
		var zero T
		log.WarnContext(ctx, "DB operation failed, using fallback: "+what, logging.Err(err))
		return zero
	}
	return v
}

// safeDBErr is safeDB for a call that returns only an error.
func safeDBErr(ctx context.Context, log *slog.Logger, what string, fn func() error) {
	if err := fn(); err != nil {
		log.WarnContext(ctx, "DB operation failed, using fallback: "+what, logging.Err(err))
	}
}

// recordAttempt writes the dashboard's record of one terminal outcome.
//
// Fails open, like every other store call here: the row is a record of what
// happened, and losing it must never change what happened. A returned error
// would turn a successful review into a failed one.
//
// Returns the attempt id, 0 when nothing was written; the run detail record
// is written under it.
func (r *Reviewer) recordAttempt(ctx context.Context, a store.Attempt) int64 {
	// A Reviewer with no store is a legitimate configuration, not a fault:
	// the author and actor gates decide before anything is wired, and the
	// logging tests drive exactly that shape. Every other store call in this
	// package sits behind a path that has already reached the DB, so this is
	// the only one that has to ask.
	if r.store == nil {
		return 0
	}
	// ErrCallNotRecorded means the attempt (and any billed cost on it) is
	// written and only the call's detail is not: logged as that, with the
	// PR, so nobody reads a lost llm_calls row as a lost attempt.
	// team= rides on ctx (the queue binds it per job).
	id, err := r.store.InsertAttempt(ctx, a)
	switch {
	case errors.Is(err, store.ErrCallNotRecorded):
		r.log.WarnContext(ctx, a.Key.Tag()+": gateway call detail not recorded; the attempt was written", logging.Err(err))
	case err != nil:
		r.log.WarnContext(ctx, "DB operation failed, using fallback: InsertAttempt", logging.Err(err))
		return 0
	}
	return id
}

// prURL is the PR's page, for the summary's footer: the only place the link
// is ever handed out. Empty (no link) without a public URL, a PR row or a
// readable token: the footer never points at a host or a page that does not
// exist. The page is the PR row's, so a lost attempt row keeps the link.
func (r *Reviewer) prURL(ctx context.Context, prID int64) string {
	if r.publicURL == "" || prID == 0 {
		return ""
	}
	token := safeDB(ctx, r.log, "PRLinkToken", func() (string, error) {
		return r.store.PRLinkToken(ctx, prID)
	})
	if token == "" {
		return ""
	}
	return r.publicURL + "/prs/" + token
}

// llmCall is the llm_calls row for a review's gateway call, nil when the
// gateway never answered (a timeout, a transport error, a pre-flight
// too-large): there is nothing it reported to keep.
func (r *Reviewer) llmCall(c inference.CallCost) *store.LLMCall {
	if !c.Answered {
		return nil
	}
	ms := func(d time.Duration) *int64 {
		if d <= 0 {
			return nil
		}
		v := d.Milliseconds()
		return &v
	}
	return &store.LLMCall{
		Profile:               r.llm.Label(),
		Model:                 c.Model,
		Deployment:            c.Deployment,
		ReasoningSent:         c.ReasoningSent,
		FinishReason:          c.FinishReason,
		CallID:                c.CallID,
		GatewayVer:            c.GatewayVersion,
		InputTokens:           c.Usage.Input.Total,
		InputUncachedTokens:   c.Usage.Input.NoCache,
		CacheReadTokens:       c.Usage.Input.CacheRead,
		CacheWriteTokens:      c.Usage.Input.CacheWrite,
		OutputTokens:          c.Usage.Output.Total,
		ReasoningTokens:       c.Usage.Output.Reasoning,
		CostNanoUSD:           c.NanoUSD,
		CostInputNanoUSD:      c.Split.InputNanoUSD,
		CostCacheReadNanoUSD:  c.Split.CacheReadNanoUSD,
		CostCacheWriteNanoUSD: c.Split.CacheWriteNanoUSD,
		CostOutputNanoUSD:     c.Split.OutputNanoUSD,
		CostReasoningNanoUSD:  c.Split.ReasoningNanoUSD,
		CostToolUsageNanoUSD:  c.Split.ToolUsageNanoUSD,
		KeySpendNanoUSD:       c.KeySpendNanoUSD,
		HeadersMS:             ms(c.Timing.Headers),
		TotalMS:               ms(c.Timing.Total),
		Warnings:              c.Warnings,
	}
}

// llmCalls is the llm_calls rows for a review's gateway calls, in the order
// given; an unanswered call has none.
func (r *Reviewer) llmCalls(costs ...inference.CallCost) []store.LLMCall {
	var out []store.LLMCall
	for _, c := range costs {
		if row := r.llmCall(c); row != nil {
			out = append(out, *row)
		}
	}
	return out
}

// runKind spells the auto/mention choice once. prepare, post and recordRun
// all make it, and a fourth inline copy is how the three drift apart.
func runKind(mention bool) store.RunKind {
	if mention {
		return store.RunMention
	}
	return store.RunAuto
}
