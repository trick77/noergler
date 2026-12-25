package review

import (
	"cmp"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"slices"
	"strings"
	"sync"
	"time"

	"github.com/trick77/toolkit/llmwire"

	"github.com/trick77/noergler/internal/bitbucket"
	"github.com/trick77/noergler/internal/config"
	"github.com/trick77/noergler/internal/diff"
	"github.com/trick77/noergler/internal/gitrepo"
	"github.com/trick77/noergler/internal/inference"
	"github.com/trick77/noergler/internal/jira"
	"github.com/trick77/noergler/internal/lang"
	"github.com/trick77/noergler/internal/riptide"
	"github.com/trick77/noergler/internal/store"
)

func quietLogger() *slog.Logger { return slog.New(slog.NewTextHandler(io.Discard, nil)) }

// postedComment is one comment the fake Bitbucket recorded.
type postedComment struct {
	PRID int
	Text string
	File string
	Line int
	// EndLine is the range's last line, 0 on one line.
	EndLine int
	// Range is the whole range as posted, line types included.
	Range bitbucket.Range
}

// rangeAnswer is what rangeErr makes of a range post: posted reports
// whether it is recorded, err what it returns. Called with f.mu held.
func (f *fakeBitbucket) rangeAnswer(line int, rng bitbucket.Range) (posted bool, err error) {
	if rng.End <= line || f.rangeErr == nil {
		return true, nil
	}
	return errors.Is(f.rangeErr, bitbucket.ErrRangeIgnored), f.rangeErr
}

// fakeBitbucket records what was posted and serves canned reads. Every field
// is a hook the test sets when it cares and leaves nil when it does not.
type fakeBitbucket struct {
	mu sync.Mutex

	bot string

	prDiff     string
	prDiffErr  error
	onPRDiff   func() // runs inside FetchPRDiff, e.g. a shutdown landing mid-fetch
	commitDiff string
	commitErr  error
	changes    []string

	files map[string]string // "commit:path" -> content
	blobs map[string][]byte // "commit:path" -> bytes, for FetchFileBytes
	// byteReads counts FetchFileBytes calls; changeSet answers
	// FetchPRChangeSet (head src1 by default), changeSetErr fails it,
	// ChangeSetReads counts it.
	byteReads      int
	changeSet      bitbucket.ChangeSet
	changeSetErr   error
	ChangeSetReads int
	fileErr        map[string]error
	comments       map[int]*bitbucket.Comment
	fetchErr       map[int]error // FetchPRComment fails for these ids

	nextCommentID int
	// postErr, when set, answers each PostPRComment by its text: an error
	// fails that post.
	postErr   func(text string) error
	updateErr error
	inlineErr error
	// rangeErr answers a range post (rng.End > line), comment or task:
	// ErrRangeIgnored records it and returns its id, anything else fails it.
	rangeErr error

	Inline   []postedComment
	Posted   []postedComment
	Updates  []postedComment
	Replies  []postedComment
	FetchedC []int
	// Calls is every reply and resolve in order, "reply:<id>" and
	// "resolve:<id>", for the tests that pin which comes first.
	Calls      []string
	replyErr   error
	resolveErr error
	// Edits is every EditFile call; editErr fails them.
	Edits   []editedFile
	editErr error

	// A merge-conflict request reads the merge status and pushes to
	// remote, a real git server in the test.
	mergeStatus bitbucket.MergeStatus
	mergeErr    error
	remote      gitrepo.Remote
	remoteErr   error
	noBotEmail  bool

	// UpdateVersions records the version each UpdatePRComment was sent
	// with; the optimistic-locking version is otherwise invisible to a
	// test that only reads Updates.
	UpdateVersions []int

	// Tasks is every PostPRTask, ResolvedTasks every ResolveTask id.
	// defaultBranch answers DefaultBranch (refs/heads/master when empty),
	// DefaultBranchCalls counts them.
	Tasks         []postedComment
	ResolvedTasks []int
	// InlineTasks is every PostInlineTask; inlineTaskErr fails it.
	InlineTasks        []postedComment
	inlineTaskErr      error
	defaultBranch      string
	defaultBranchErr   error
	DefaultBranchCalls int
	// searchHits answers SearchCode; Searches records each query. A rules
	// file query (" ext:md ") is answered by rulesHits, rulesMore and
	// rulesErr instead and recorded in RulesSearches.
	searchHits    []bitbucket.CodeHit
	searchErr     error
	Searches      []string
	rulesHits     []bitbucket.CodeHit
	rulesMore     bool
	rulesErr      error
	RulesSearches []string
	// FileReads is every FetchFileContent, as "commit:path".
	FileReads []string
	// dirs answers ListDir by "commit:path", the root's path being ""; a
	// path not in it is a 404. dirErr fails one, dirMore says it holds
	// more. DirReads is every call, as "commit:path".
	dirs         map[string][]bitbucket.DirEntry
	dirErr       map[string]error
	dirMore      bool
	DirReads     []string
	openTasksErr error
}

func (f *fakeBitbucket) ListDir(_ context.Context, _, _, commit, path string, _ int) ([]bitbucket.DirEntry, bool, error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	key := commit + ":" + path
	f.DirReads = append(f.DirReads, key)
	if err := f.dirErr[key]; err != nil {
		return nil, false, err
	}
	entries, ok := f.dirs[key]
	if !ok {
		return nil, false, &bitbucket.StatusError{Method: "GET", Path: "/browse/" + path, Status: 404}
	}
	return entries, f.dirMore, nil
}

// FetchPRFileDiff answers the file's part of prDiff, the one diff the fake
// serves.
func (f *fakeBitbucket) FetchPRFileDiff(_ context.Context, _, _ string, _ int, path, _ string) (string, error) {
	if f.prDiffErr != nil {
		return "", f.prDiffErr
	}
	for _, part := range diff.SplitByFile(f.prDiff) {
		if diff.ExtractPath(part) == path {
			return part, nil
		}
	}
	return "", nil
}

func (f *fakeBitbucket) PostPRTask(_ context.Context, _, _ string, prID int, text string) (int, error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.nextCommentID++
	f.Tasks = append(f.Tasks, postedComment{PRID: prID, Text: text})
	c := &bitbucket.Comment{ID: f.nextCommentID, Text: text, Version: 1, Severity: "BLOCKER", State: "OPEN"}
	c.Author.Name = f.bot
	f.comments[f.nextCommentID] = c
	return f.nextCommentID, nil
}

// PostInlineTask is PostInlineComment as a task: kept in InlineTasks and
// as an open BLOCKER comment, so OpenTasks and FetchPRComment see it;
// inlineTaskErr fails it.
func (f *fakeBitbucket) PostInlineTask(_ context.Context, _, _ string, prID int, file string, line int, rng bitbucket.Range, body string) (int, error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	if f.inlineTaskErr != nil {
		return 0, f.inlineTaskErr
	}
	posted, rerr := f.rangeAnswer(line, rng)
	if !posted {
		return 0, rerr
	}
	f.nextCommentID++
	f.InlineTasks = append(f.InlineTasks, postedComment{PRID: prID, Text: body, File: file, Line: line, EndLine: rng.End, Range: rng})
	c := &bitbucket.Comment{ID: f.nextCommentID, Text: body, Version: 1, Severity: "BLOCKER", State: "OPEN",
		Anchor: &bitbucket.CommentAnchor{Path: file, Line: line, FileType: "TO"}}
	c.Author.Name = f.bot
	f.comments[f.nextCommentID] = c
	return f.nextCommentID, rerr
}

// OpenTasks is every BLOCKER comment in state OPEN, by id; openTasksErr
// fails it.
func (f *fakeBitbucket) OpenTasks(context.Context, string, string, int) ([]bitbucket.Comment, error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	if f.openTasksErr != nil {
		return nil, f.openTasksErr
	}
	var out []bitbucket.Comment
	for id := 1; id <= f.nextCommentID; id++ {
		if c, ok := f.comments[id]; ok && c.Severity == "BLOCKER" && c.State == "OPEN" {
			out = append(out, *c)
		}
	}
	return out, nil
}

func (f *fakeBitbucket) ResolveTask(_ context.Context, _, _ string, _, commentID int) error {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.ResolvedTasks = append(f.ResolvedTasks, commentID)
	if c, ok := f.comments[commentID]; ok {
		c.State = "RESOLVED"
	}
	return nil
}

func (f *fakeBitbucket) DefaultBranch(_ context.Context, _, _ string) (string, error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.DefaultBranchCalls++
	if f.defaultBranchErr != nil {
		return "", f.defaultBranchErr
	}
	if f.defaultBranch == "" {
		return "refs/heads/master", nil
	}
	return f.defaultBranch, nil
}

func (f *fakeBitbucket) SearchCode(_ context.Context, query string, _ int) ([]bitbucket.CodeHit, bool, error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	if strings.Contains(query, " ext:md ") {
		f.RulesSearches = append(f.RulesSearches, query)
		return f.rulesHits, f.rulesMore, f.rulesErr
	}
	f.Searches = append(f.Searches, query)
	return f.searchHits, false, f.searchErr
}

// rulesFiles makes the rules file search find these paths in PROJ/my-repo,
// the repository prPayload names.
func (f *fakeBitbucket) rulesFiles(paths ...string) {
	for _, p := range paths {
		f.rulesHits = append(f.rulesHits, bitbucket.CodeHit{Project: "PROJ", Repo: "my-repo", File: p})
	}
}

func newFakeBitbucket() *fakeBitbucket {
	return &fakeBitbucket{
		bot:           "noergler",
		files:         map[string]string{},
		blobs:         map[string][]byte{},
		fileErr:       map[string]error{},
		comments:      map[int]*bitbucket.Comment{},
		nextCommentID: 100,
		changeSet:     bitbucket.ChangeSet{ToHash: "src1"},
	}
}

func (f *fakeBitbucket) BotUsername() string { return f.bot }

func (f *fakeBitbucket) CommentURL(project, repo string, prID, commentID int) string {
	return fmt.Sprintf("https://bb.test/projects/%s/repos/%s/pull-requests/%d/overview?commentId=%d", project, repo, prID, commentID)
}

func (f *fakeBitbucket) CommitURL(project, repo, commit string) string {
	return fmt.Sprintf("https://bb.test/projects/%s/repos/%s/commits/%s", project, repo, commit)
}

func (f *fakeBitbucket) MergeStatus(context.Context, string, string, int) (bitbucket.MergeStatus, error) {
	return f.mergeStatus, f.mergeErr
}

func (f *fakeBitbucket) GitRemote(_ context.Context, _, _ string, maxBytes int64) (gitrepo.Remote, error) {
	r := f.remote
	r.MaxBytes = maxBytes
	return r, f.remoteErr
}

func (f *fakeBitbucket) BotIdentity(context.Context) (string, string, error) {
	if f.noBotEmail {
		return "noergler bot", "", nil
	}
	return "noergler bot", "noergler@example.invalid", nil
}

// editedFile is one EditFile call.
type editedFile struct {
	Project, Repo, Branch, Path, Source, Message string
	Content                                      string
}

func (f *fakeBitbucket) EditFile(_ context.Context, project, repo, branch, path, source, message string, content []byte) (string, error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.Edits = append(f.Edits, editedFile{project, repo, branch, path, source, message, string(content)})
	if f.editErr != nil {
		return "", f.editErr
	}
	return "c0ffee1234567890", nil
}

func (f *fakeBitbucket) FetchPRDiff(_ context.Context, _, _ string, _, _ int) (string, error) {
	if f.onPRDiff != nil {
		f.onPRDiff()
	}
	return f.prDiff, f.prDiffErr
}

func (f *fakeBitbucket) FetchCommitDiff(_ context.Context, _, _ string, _ int, _, _ string) (string, error) {
	return f.commitDiff, f.commitErr
}

func (f *fakeBitbucket) FetchPRChanges(_ context.Context, _, _ string, _ int) ([]string, error) {
	return f.changes, nil
}

func (f *fakeBitbucket) FetchFileContent(_ context.Context, _, _, commit, path string) (string, error) {
	key := commit + ":" + path
	f.mu.Lock()
	f.FileReads = append(f.FileReads, key)
	f.mu.Unlock()
	if err, ok := f.fileErr[key]; ok {
		return "", err
	}
	if content, ok := f.files[key]; ok {
		return content, nil
	}
	// A 404, as the real client reports a missing file.
	return "", &bitbucket.StatusError{Method: "GET", Path: "/raw/" + path, Status: 404}
}

func (f *fakeBitbucket) PostInlineComment(_ context.Context, _, _ string, prID int, file string, line int, rng bitbucket.Range, body string) (int, error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	if f.inlineErr != nil {
		return 0, f.inlineErr
	}
	posted, rerr := f.rangeAnswer(line, rng)
	if !posted {
		return 0, rerr
	}
	f.nextCommentID++
	f.Inline = append(f.Inline, postedComment{PRID: prID, Text: body, File: file, Line: line, EndLine: rng.End, Range: rng})
	return f.nextCommentID, rerr
}

func (f *fakeBitbucket) PostPRComment(_ context.Context, _, _ string, prID int, text string) (int, int, error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	if f.postErr != nil {
		if err := f.postErr(text); err != nil {
			return 0, 0, err
		}
	}
	f.nextCommentID++
	f.Posted = append(f.Posted, postedComment{PRID: prID, Text: text})
	f.comments[f.nextCommentID] = &bitbucket.Comment{ID: f.nextCommentID, Text: text, Version: 1}
	return f.nextCommentID, 1, nil
}

// ReplyToComment hands out the next comment id and keeps the reply as the
// bot's own comment, so a later parent fetch sees it as such.
func (f *fakeBitbucket) ReplyToComment(_ context.Context, _, _ string, prID, parent int, text string) (int, error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.Calls = append(f.Calls, fmt.Sprintf("reply:%d", parent))
	if f.replyErr != nil {
		return 0, f.replyErr
	}
	f.nextCommentID++
	f.Replies = append(f.Replies, postedComment{PRID: prID, Text: text, Line: parent})
	c := &bitbucket.Comment{ID: f.nextCommentID, Text: text, Version: 1}
	c.Author.Name = f.bot
	f.comments[f.nextCommentID] = c
	return f.nextCommentID, nil
}

func (f *fakeBitbucket) ResolveCommentThread(_ context.Context, _, _ string, _, commentID int) error {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.Calls = append(f.Calls, fmt.Sprintf("resolve:%d", commentID))
	return f.resolveErr
}

func (f *fakeBitbucket) FetchPRComment(_ context.Context, _, _ string, _, commentID int) (*bitbucket.Comment, error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.FetchedC = append(f.FetchedC, commentID)
	if err := f.fetchErr[commentID]; err != nil {
		return nil, err
	}
	if c, ok := f.comments[commentID]; ok {
		return c, nil
	}
	return nil, &bitbucket.StatusError{Method: "GET", Path: "/comments", Status: 404}
}

func (f *fakeBitbucket) UpdatePRComment(_ context.Context, _, _ string, prID, commentID, version int, text string) (int, error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	if f.updateErr != nil {
		return 0, f.updateErr
	}
	f.UpdateVersions = append(f.UpdateVersions, version)
	f.Updates = append(f.Updates, postedComment{PRID: prID, Text: text, Line: commentID})
	if c, ok := f.comments[commentID]; ok {
		c.Text = text
		c.Version++
		return c.Version, nil
	}
	f.comments[commentID] = &bitbucket.Comment{ID: commentID, Text: text, Version: 2}
	return 2, nil
}

// setComment seeds an existing comment body, as a prior summary would be.
func (f *fakeBitbucket) setComment(id int, text string, version int) {
	f.comments[id] = &bitbucket.Comment{ID: id, Text: text, Version: version}
}

// fakeStore records writes and serves canned reads.
type fakeStore struct {
	mu sync.Mutex

	prID      int64
	prToken   string
	skipState *store.SkipState
	// skipStateErr fails GetSkipState alone, the other reads untouched.
	skipStateErr error
	lastCommit   string
	hasLast      bool
	lastErr      error
	summary      *store.SummaryComment
	// conflictOffer is the open offer comment, conflictChoice the open
	// question.
	conflictOffer  int
	conflictChoice *store.ConflictChoice
	// snapshotTasks is the PR's SNAPSHOT tasks; SnapshotTaskSets counts
	// the writes.
	snapshotTasks    []store.SnapshotTask
	SnapshotTaskSets int
	existing         []store.Finding
	existingErr      error // fails ExistingFindings alone
	// lastSummary is the PR's stored summary prose; InsertRun carries a
	// run's onto it.
	lastSummary    *store.PRSummary
	lastSummaryErr error // fails LastSummary alone
	prCost         *int64
	rollup         *store.RollupSnapshot
	// languages is user_settings, keyed by lower-cased user name.
	languages map[string]lang.Lang
	status    *store.PRStatus
	// teamTotals and teamPRs serve team_cost, by team slug; CostSince is
	// every window start the store was asked for.
	teamTotals map[string]store.Totals
	teamPRs    map[string]int
	CostSince  []time.Time

	attemptErr error
	failAll    bool

	// visual is the stored screenshot lines; VisualInserts what was stored.
	visual        map[store.VisualPair]string
	VisualInserts []store.VisualPair

	// Details are the run detail records, by attempt id.
	Details map[int64][]byte
	// CommentCalls are the reply and question calls recorded.
	CommentCalls []commentCall

	Upserts   []store.PRUpsert
	Runs      []store.Run
	Attempts  []store.Attempt
	Findings  []store.Finding
	Ignored   int
	Reactived int
	// RateLimitFailures is the PR's counter, RateLimitResets the
	// ResetRateLimitFailures calls, RateLimited the MarkRateLimited calls;
	// markRateLimitedErr fails MarkRateLimited alone.
	RateLimitFailures  int
	RateLimitResets    int
	RateLimited        int
	markRateLimitedErr error
	// Stops is every MarkStopped call's commenter.
	Stops     []string
	Merged    int
	Declined  int
	Deleted   int
	Summaries []store.SummaryComment
	Claims    []store.RollupFinal
	Frozen    int
	// Fixed is every MarkFindingFixed call as [findingID, runID].
	Fixed [][2]int64
	// Applied is every MarkFindingApplied call as [findingID, runID].
	Applied [][2]int64
	// Closed is every MarkFindingClosed call, Reopened every MarkFindingOpen.
	Closed   []int64
	Reopened []int64
	// RuleRemoved is every MarkRuleRemoved call.
	RuleRemoved []int64
	// byComment serves FindingByComment; Replied records MarkFindingReplied.
	byComment map[int]*store.Finding
	Replied   []repliedCall
	// botReplies serves BotReplyByComment; BotReplies records InsertBotReply.
	botReplies map[int]*store.BotReply
	BotReplies []store.BotReply
	// SnapshotCounted records RecordSnapshotTasks, Engagements
	// RecordEngagement, each comment once as the table keeps it.
	SnapshotCounted []int
	Engagements     []engagement
	// noPRRow makes RecordEngagement see no PR row until an upsert.
	noPRRow bool
	// Fixes records RecordFindingFix; answerFixErr fails AnswerFixCommit.
	Fixes        []store.FindingFix
	answerFixErr error
	// signals serves OpenDisputeSignals, signalPRs DisputeSignalPRs by
	// signal id; SignalReads records the reads, Occurrences the records.
	signals     []store.DisputeSignal
	signalPRs   map[int64][]store.DisputePR
	signalErr   error
	SignalReads []signalRead
	Occurrences []occurrence
	// The Almanach feed: notes is the table by key, Notes every upsert that
	// was written, Finalized every merge stamp, EmittedRuns every 2xx mark,
	// AlmanachCalls the ledger, NoteDeletes the declines and deletes.
	notes map[store.PRKey]*fakeNote
	// noteErr fails the note upsert alone, the ledger still writes.
	noteErr       error
	Notes         []store.AlmanachNote
	Finalized     []store.AlmanachFinal
	EmittedRuns   []int64
	AlmanachCalls []store.AlmanachCall
	NoteDeletes   int

	// diffSHA is the stored PR diff fingerprint, kept by UpsertPullRequest
	// as the store keeps it; diffSHAErr fails its read.
	diffSHA    string
	diffSHAErr error
	// rewriteCount and rewriteNoticed are the PR row's counter and notice
	// slot; userNoticeAt the pushers' weekly slots. rewriteWeekTaken makes
	// every pusher's week taken; incErr, reserveErr and releaseErr fail
	// their calls. Reserves and Releases record the calls.
	rewriteCount     int
	rewriteNoticed   bool
	userNoticeAt     map[int]time.Time
	rewriteWeekTaken bool
	incErr           error
	reserveErr       error
	releaseErr       error
	Increments       int
	Reserves         []reserveCall
	Releases         []releaseCall
}

type reserveCall struct {
	PRID   int64
	UserID int
	Now    time.Time
	Res    store.RewriteReservation
}

type releaseCall struct {
	PRID   int64
	UserID int
	Res    store.RewriteReservation
}

func (f *fakeStore) ReviewedDiffSHA256(context.Context, store.PRKey) (string, error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	if err := f.err(); err != nil {
		return "", err
	}
	return f.diffSHA, f.diffSHAErr
}

func (f *fakeStore) IncrementRewriteFullReviews(context.Context, int64) (int, bool, error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	if err := cmp.Or(f.err(), f.incErr); err != nil {
		return 0, false, err
	}
	f.Increments++
	f.rewriteCount++
	return f.rewriteCount, f.rewriteNoticed, nil
}

// ReserveRewriteNotice takes the PR's slot and the pusher's week only
// when both are free, as the store does in one transaction.
func (f *fakeStore) ReserveRewriteNotice(_ context.Context, prID int64, userID int, now time.Time) (store.RewriteReservation, bool, error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	if err := cmp.Or(f.err(), f.reserveErr); err != nil {
		return store.RewriteReservation{}, false, err
	}
	prior, had := f.userNoticeAt[userID]
	if f.rewriteNoticed || f.rewriteWeekTaken || (had && prior.After(now.Add(-7*24*time.Hour))) {
		f.Reserves = append(f.Reserves, reserveCall{PRID: prID, UserID: userID, Now: now})
		return store.RewriteReservation{}, false, nil
	}
	var res store.RewriteReservation
	if had {
		res.PriorUserNoticeAt = &prior
	}
	if f.userNoticeAt == nil {
		f.userNoticeAt = map[int]time.Time{}
	}
	f.rewriteNoticed = true
	f.userNoticeAt[userID] = now
	f.Reserves = append(f.Reserves, reserveCall{PRID: prID, UserID: userID, Now: now, Res: res})
	return res, true, nil
}

func (f *fakeStore) ReleaseRewriteNotice(_ context.Context, prID int64, userID int, res store.RewriteReservation) error {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.Releases = append(f.Releases, releaseCall{PRID: prID, UserID: userID, Res: res})
	if err := cmp.Or(f.err(), f.releaseErr); err != nil {
		return err
	}
	f.rewriteNoticed = false
	if res.PriorUserNoticeAt == nil {
		delete(f.userNoticeAt, userID)
	} else {
		f.userNoticeAt[userID] = *res.PriorUserNoticeAt
	}
	return nil
}

type repliedCall struct {
	FindingID int64
	Dispute   *string
}

type signalRead struct {
	Team, Project, Repo string
	WindowDays, Limit   int
}

type occurrence struct {
	Team      string
	SignalID  int64
	FindingID int64
	Rule      string
}

func (f *fakeStore) OpenDisputeSignals(_ context.Context, team, project, repo string, windowDays, limit int) ([]store.DisputeSignal, error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.SignalReads = append(f.SignalReads, signalRead{team, project, repo, windowDays, limit})
	if err := f.err(); err != nil {
		return nil, err
	}
	if f.signalErr != nil {
		return nil, f.signalErr
	}
	return f.signals, nil
}

func (f *fakeStore) DisputeSignalPRs(_ context.Context, signalID int64, _ int, _ store.PRKey) ([]store.DisputePR, error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	if err := f.err(); err != nil {
		return nil, err
	}
	if f.signalErr != nil {
		return nil, f.signalErr
	}
	return f.signalPRs[signalID], nil
}

func (f *fakeStore) RecordDisputeOccurrence(_ context.Context, team string, _ store.PRKey, signalID, findingID int64, rule string) (int64, error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	if err := f.err(); err != nil {
		return 0, err
	}
	f.Occurrences = append(f.Occurrences, occurrence{team, signalID, findingID, rule})
	return signalID, nil
}

func newFakeStore() *fakeStore {
	return &fakeStore{prID: 7, prToken: store.NewLinkToken()}
}

func (f *fakeStore) err() error {
	if f.failAll {
		return fmt.Errorf("db is down")
	}
	return nil
}

func (f *fakeStore) UpsertPullRequest(_ context.Context, u store.PRUpsert) (int64, error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	if err := f.err(); err != nil {
		return 0, err
	}
	f.Upserts = append(f.Upserts, u)
	if !u.KeepPointer && !u.KeepFingerprint {
		f.diffSHA = ""
		if u.ReviewedDiffSHA256 != nil {
			f.diffSHA = *u.ReviewedDiffSHA256
		}
	}
	return f.prID, nil
}

func (f *fakeStore) PRLinkToken(_ context.Context, prID int64) (string, error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	if err := f.err(); err != nil {
		return "", err
	}
	if prID != f.prID {
		return "", fmt.Errorf("no PR row %d", prID)
	}
	return f.prToken, nil
}

func (f *fakeStore) GetLastReviewedCommit(context.Context, store.PRKey) (string, bool, error) {
	if err := f.err(); err != nil {
		return "", false, err
	}
	if f.lastErr != nil {
		return "", false, f.lastErr
	}
	return f.lastCommit, f.hasLast, nil
}

func (f *fakeStore) SetSummaryComment(_ context.Context, _ int64, commentID, version int) error {
	f.mu.Lock()
	defer f.mu.Unlock()
	if err := f.err(); err != nil {
		return err
	}
	f.Summaries = append(f.Summaries, store.SummaryComment{ID: commentID, Version: version})
	f.summary = &store.SummaryComment{ID: commentID, Version: version}
	return nil
}

func (f *fakeStore) ConflictOffer(context.Context, int64) (int, error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	if err := f.err(); err != nil {
		return 0, err
	}
	return f.conflictOffer, nil
}

func (f *fakeStore) SetConflictOffer(_ context.Context, _ int64, commentID int) error {
	f.mu.Lock()
	defer f.mu.Unlock()
	if err := f.err(); err != nil {
		return err
	}
	f.conflictOffer = commentID
	return nil
}

func (f *fakeStore) ConflictChoice(context.Context, store.PRKey) (*store.ConflictChoice, error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	if err := f.err(); err != nil {
		return nil, err
	}
	return f.conflictChoice, nil
}

func (f *fakeStore) SetConflictChoice(_ context.Context, _ store.PRKey, c *store.ConflictChoice) error {
	f.mu.Lock()
	defer f.mu.Unlock()
	if err := f.err(); err != nil {
		return err
	}
	f.conflictChoice = c
	return nil
}

// SnapshotTasks answers row 1 once a row was written (SnapshotTaskSets) or
// an upsert ran, else none.
func (f *fakeStore) SnapshotTasks(context.Context, store.PRKey) (int64, []store.SnapshotTask, error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	if err := f.err(); err != nil {
		return 0, nil, err
	}
	if len(f.Upserts) == 0 && f.SnapshotTaskSets == 0 {
		return 0, nil, nil
	}
	out := make([]store.SnapshotTask, 0, len(f.snapshotTasks))
	for _, t := range f.snapshotTasks {
		out = append(out, store.SnapshotTask{ID: t.ID, Keys: slices.Clone(t.Keys), Open: t.Open})
	}
	return 1, out, nil
}

func (f *fakeStore) SetSnapshotTasks(_ context.Context, _ int64, tasks []store.SnapshotTask) error {
	f.mu.Lock()
	defer f.mu.Unlock()
	if err := f.err(); err != nil {
		return err
	}
	f.snapshotTasks = tasks
	f.SnapshotTaskSets++
	return nil
}

// engagement is one RecordEngagement call.
type engagement struct {
	CommentID        int
	Trigger, Outcome string
}

func (f *fakeStore) RecordSnapshotTasks(_ context.Context, _ int64, ids []int) error {
	f.mu.Lock()
	defer f.mu.Unlock()
	if err := f.err(); err != nil {
		return err
	}
	for _, id := range ids {
		if !slices.Contains(f.SnapshotCounted, id) {
			f.SnapshotCounted = append(f.SnapshotCounted, id)
		}
	}
	return nil
}

func (f *fakeStore) RecordEngagement(_ context.Context, _ store.PRKey, commentID int, trigger, outcome string) (bool, error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	if err := f.err(); err != nil {
		return false, err
	}
	// noPRRow: the PR has no row until something upserts one.
	if f.noPRRow && len(f.Upserts) == 0 {
		return true, nil
	}
	for i, e := range f.Engagements {
		if e.CommentID == commentID {
			// As the table: a failure handled again takes the later outcome.
			if e.Outcome == store.EngagementFailed {
				f.Engagements[i].Outcome = outcome
			}
			return false, nil
		}
	}
	f.Engagements = append(f.Engagements, engagement{commentID, trigger, outcome})
	return false, nil
}

func (f *fakeStore) GetSummaryComment(context.Context, int64) (*store.SummaryComment, error) {
	if err := f.err(); err != nil {
		return nil, err
	}
	return f.summary, nil
}

func (f *fakeStore) GetSkipState(context.Context, store.PRKey) (*store.SkipState, error) {
	if err := f.err(); err != nil {
		return nil, err
	}
	if f.skipStateErr != nil {
		return nil, f.skipStateErr
	}
	return f.skipState, nil
}

func (f *fakeStore) MarkIgnored(context.Context, store.PRKey) error {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.Ignored++
	if err := f.err(); err != nil {
		return err
	}
	// A stopped PR becomes a deleted summary's, as the real UPDATE does.
	if f.skipState.Stopped() {
		f.skipState = &store.SkipState{ID: f.skipState.ID, Summary: f.skipState.Summary,
			IgnoredAt: f.skipState.IgnoredAt, IgnoreReason: store.IgnoreSummaryDeleted}
	}
	return nil
}

// Reactivate clears the skip state and the tracked summary, as the real
// store's UPDATE does. A fake that only counted the call would leave the PR
// ignored, so a review following a reactivating mention would still skip and
// the seam the mention exists for would be invisible.
//
// The failure check comes first: the real statement is a single UPDATE, so a
// refused write commits nothing and leaves ignored_at and the summary pointer
// standing. Mutating before the check would let a reviewer bug that ignores a
// failed Reactivate pass.
func (f *fakeStore) Reactivate(context.Context, store.PRKey) error {
	f.mu.Lock()
	defer f.mu.Unlock()
	if err := f.err(); err != nil {
		return err
	}
	f.Reactived++
	if f.skipState.RateLimitIgnored() {
		// Never lifted, as the real WHERE refuses it.
		return nil
	}
	if f.skipState.Stopped() {
		// A stopped PR keeps its summary, as the real store's CASE does.
		f.skipState = &store.SkipState{ID: f.skipState.ID, Summary: f.skipState.Summary}
		return nil
	}
	f.skipState = nil
	f.summary = nil
	return nil
}

// IncRateLimitFailures counts as the real UPDATE does: no row, no count.
func (f *fakeStore) IncRateLimitFailures(context.Context, store.PRKey) (int, error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	if err := f.err(); err != nil {
		return 0, err
	}
	if f.skipState == nil && len(f.Upserts) == 0 {
		return 0, nil
	}
	f.RateLimitFailures++
	return f.RateLimitFailures, nil
}

// ResetRateLimitFailures zeroes the counter, as the real UPDATE does.
func (f *fakeStore) ResetRateLimitFailures(context.Context, store.PRKey) error {
	f.mu.Lock()
	defer f.mu.Unlock()
	if err := f.err(); err != nil {
		return err
	}
	f.RateLimitResets++
	f.RateLimitFailures = 0
	return nil
}

// MarkRateLimited ignores the PR for good, its summary kept.
func (f *fakeStore) MarkRateLimited(context.Context, store.PRKey) error {
	f.mu.Lock()
	defer f.mu.Unlock()
	if err := f.err(); err != nil {
		return err
	}
	if f.markRateLimitedErr != nil {
		return f.markRateLimitedErr
	}
	f.RateLimited++
	now := time.Now()
	st := &store.SkipState{ID: 1, Summary: f.summary, IgnoredAt: &now, IgnoreReason: store.IgnoreRateLimited}
	if f.skipState != nil {
		st.ID, st.Summary = f.skipState.ID, f.skipState.Summary
	}
	f.skipState = st
	return nil
}

// MarkStopped stops a PR not ignored yet, as the real store's UPDATE does:
// a PR with no row gets none (the real WHERE matches nothing).
func (f *fakeStore) MarkStopped(_ context.Context, _ store.PRKey, by string) (int64, error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	if err := f.err(); err != nil {
		return 0, err
	}
	f.Stops = append(f.Stops, by)
	if f.skipState == nil {
		if len(f.Upserts) == 0 {
			return 0, nil
		}
		f.skipState = &store.SkipState{ID: 1, Summary: f.summary}
	}
	if f.skipState.Stopped() {
		return 0, nil
	}
	// A deleted summary is forgotten, as the real CASE does.
	summary := f.skipState.Summary
	if f.skipState.IgnoredAt != nil {
		summary, f.summary = nil, nil
	}
	now := time.Now()
	f.skipState = &store.SkipState{ID: f.skipState.ID, Summary: summary,
		IgnoredAt: &now, IgnoreReason: store.IgnoreStopped, StoppedBy: by}
	return f.skipState.ID, nil
}

func (f *fakeStore) MarkMerged(context.Context, store.PRKey) error {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.Merged++
	return f.err()
}

func (f *fakeStore) MarkDeclined(context.Context, store.PRKey) error {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.Declined++
	return f.err()
}

func (f *fakeStore) MarkDeleted(context.Context, store.PRKey) error {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.Deleted++
	return f.err()
}

func (f *fakeStore) InsertRun(_ context.Context, r store.Run) (int64, error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	if err := f.err(); err != nil {
		return 0, err
	}
	f.Runs = append(f.Runs, r)
	if r.Summary != nil {
		f.lastSummary = r.Summary
	}
	return int64(len(f.Runs)), nil
}

func (f *fakeStore) LastSummary(context.Context, store.PRKey) (*store.PRSummary, error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	if err := f.err(); err != nil {
		return nil, err
	}
	if f.lastSummaryErr != nil {
		return nil, f.lastSummaryErr
	}
	return f.lastSummary, nil
}

func (f *fakeStore) InsertAttempt(_ context.Context, a store.Attempt) (int64, error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	// attemptErr is separate from failAll: the point of the fail-open test
	// is a store where ONLY the attempt write is broken, so everything else
	// must still succeed around it.
	if f.attemptErr != nil {
		return 0, f.attemptErr
	}
	if err := f.err(); err != nil {
		return 0, err
	}
	f.Attempts = append(f.Attempts, a)
	return int64(len(f.Attempts)), nil
}

func (f *fakeStore) InsertRunDetail(_ context.Context, attemptID int64, p store.Pipeline) error {
	f.mu.Lock()
	defer f.mu.Unlock()
	if err := f.err(); err != nil {
		return err
	}
	// Kept as the JSON the real store writes, so a test can grep it.
	detail, err := json.Marshal(p)
	if err != nil {
		return err
	}
	if f.Details == nil {
		f.Details = map[int64][]byte{}
	}
	f.Details[attemptID] = detail
	return nil
}

func (f *fakeStore) InsertFinding(_ context.Context, fi store.Finding) error {
	f.mu.Lock()
	defer f.mu.Unlock()
	if err := f.err(); err != nil {
		return err
	}
	f.Findings = append(f.Findings, fi)
	return nil
}

func (f *fakeStore) MarkFindingFixed(_ context.Context, findingID, runID int64) error {
	f.mu.Lock()
	defer f.mu.Unlock()
	if err := f.err(); err != nil {
		return err
	}
	f.Fixed = append(f.Fixed, [2]int64{findingID, runID})
	return nil
}

func (f *fakeStore) MarkFindingApplied(_ context.Context, findingID, runID int64) error {
	f.mu.Lock()
	defer f.mu.Unlock()
	if err := f.err(); err != nil {
		return err
	}
	f.Applied = append(f.Applied, [2]int64{findingID, runID})
	return nil
}

func (f *fakeStore) MarkFindingClosed(_ context.Context, findingID int64) error {
	f.mu.Lock()
	defer f.mu.Unlock()
	if err := f.err(); err != nil {
		return err
	}
	f.Closed = append(f.Closed, findingID)
	return nil
}

// MarkRuleRemoved is recorded in RuleRemoved.
func (f *fakeStore) MarkRuleRemoved(_ context.Context, findingID int64) error {
	f.mu.Lock()
	defer f.mu.Unlock()
	if err := f.err(); err != nil {
		return err
	}
	f.RuleRemoved = append(f.RuleRemoved, findingID)
	return nil
}

func (f *fakeStore) MarkFindingOpen(_ context.Context, findingID int64) error {
	f.mu.Lock()
	defer f.mu.Unlock()
	if err := f.err(); err != nil {
		return err
	}
	f.Reopened = append(f.Reopened, findingID)
	return nil
}

func (f *fakeStore) FindingByComment(_ context.Context, _ store.PRKey, commentID int) (*store.Finding, error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	if err := f.err(); err != nil {
		return nil, err
	}
	return f.byComment[commentID], nil
}

func (f *fakeStore) TeamTotalsSince(_ context.Context, team string, since time.Time) (store.Totals, error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.CostSince = append(f.CostSince, since)
	if err := f.err(); err != nil {
		return store.Totals{}, err
	}
	return f.teamTotals[team], nil
}

func (f *fakeStore) TeamReviewedPRsSince(_ context.Context, team string, since time.Time) (int, error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.CostSince = append(f.CostSince, since)
	if err := f.err(); err != nil {
		return 0, err
	}
	return f.teamPRs[team], nil
}

func (f *fakeStore) PRStatus(context.Context, store.PRKey, string) (*store.PRStatus, error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	if err := f.err(); err != nil {
		return nil, err
	}
	if f.status == nil {
		return &store.PRStatus{}, nil
	}
	return f.status, nil
}

func (f *fakeStore) UserLanguage(_ context.Context, userName string) (lang.Lang, error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	if err := f.err(); err != nil {
		return "", err
	}
	return f.languages[strings.ToLower(userName)], nil
}

func (f *fakeStore) SetUserLanguage(_ context.Context, userName string, l lang.Lang) error {
	f.mu.Lock()
	defer f.mu.Unlock()
	if err := f.err(); err != nil {
		return err
	}
	if f.languages == nil {
		f.languages = map[string]lang.Lang{}
	}
	f.languages[strings.ToLower(userName)] = l
	return nil
}

func (f *fakeStore) InsertBotReply(ctx context.Context, k store.PRKey, commentID int, kind string) error {
	return f.InsertFindingBotReply(ctx, k, commentID, kind, 0)
}

func (f *fakeStore) FindingByID(_ context.Context, _ store.PRKey, id int64) (*store.Finding, error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	if err := f.err(); err != nil {
		return nil, err
	}
	for _, fd := range f.byComment {
		if fd.ID == id {
			return fd, nil
		}
	}
	return nil, nil
}

func (f *fakeStore) RecordFindingFix(_ context.Context, _ store.PRKey, x store.FindingFix) (bool, error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	if err := f.err(); err != nil {
		return false, err
	}
	f.Fixes = append(f.Fixes, x)
	return true, nil
}

func (f *fakeStore) AnswerFixCommit(_ context.Context, answerID int) (string, error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	if f.answerFixErr != nil {
		return "", f.answerFixErr
	}
	for _, x := range f.Fixes {
		if x.AnswerCommentID == answerID && x.Outcome == store.FixCommitted {
			return x.CommitSHA, nil
		}
	}
	return "", nil
}

func (f *fakeStore) InsertAnswerBotReply(_ context.Context, _ store.PRKey, commentID int, anchor *store.BotReplyAnchor, source int) error {
	f.mu.Lock()
	defer f.mu.Unlock()
	if err := f.err(); err != nil {
		return err
	}
	b := store.BotReply{CommentID: commentID, Kind: store.BotReplyAnswer, Anchor: anchor, Source: source}
	f.BotReplies = append(f.BotReplies, b)
	if f.botReplies == nil {
		f.botReplies = map[int]*store.BotReply{}
	}
	f.botReplies[commentID] = &b
	return nil
}

func (f *fakeStore) InsertFindingBotReply(_ context.Context, _ store.PRKey, commentID int, kind string, findingID int64) error {
	f.mu.Lock()
	defer f.mu.Unlock()
	if err := f.err(); err != nil {
		return err
	}
	b := store.BotReply{CommentID: commentID, Kind: kind, FindingID: findingID}
	f.BotReplies = append(f.BotReplies, b)
	if f.botReplies == nil {
		f.botReplies = map[int]*store.BotReply{}
	}
	f.botReplies[commentID] = &b
	return nil
}

func (f *fakeStore) BotReplyByComment(_ context.Context, _ store.PRKey, commentID int) (*store.BotReply, error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	if err := f.err(); err != nil {
		return nil, err
	}
	return f.botReplies[commentID], nil
}

func (f *fakeStore) MarkFindingReplied(_ context.Context, findingID int64, dispute *string) error {
	f.mu.Lock()
	defer f.mu.Unlock()
	if err := f.err(); err != nil {
		return err
	}
	f.Replied = append(f.Replied, repliedCall{findingID, dispute})
	return nil
}

func (f *fakeStore) ExistingFindings(context.Context, store.PRKey) ([]store.Finding, error) {
	if err := f.err(); err != nil {
		return nil, err
	}
	if f.existingErr != nil {
		return nil, f.existingErr
	}
	return f.existing, nil
}

// PRCost is the real store's aggregate, not a static value: it sums the runs
// recorded so far on top of whatever the test seeded. Returning a fixed
// number would hide the ordering the pipeline depends on, where the run row
// must be written before the PR total is read.
func (f *fakeStore) PRCost(context.Context, store.PRKey) (*int64, error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	if err := f.err(); err != nil {
		return nil, err
	}
	var total int64
	priced := false
	if f.prCost != nil {
		total, priced = *f.prCost, true
	}
	for _, r := range f.Runs {
		if r.CostNanoUSD != nil {
			total += *r.CostNanoUSD
			priced = true
		}
	}
	// Replies and questions count, as prCostSQL counts them.
	for _, c := range f.CommentCalls {
		if c.Call.CostNanoUSD != nil {
			total += *c.Call.CostNanoUSD
			priced = true
		}
	}
	if !priced {
		return nil, nil
	}
	return &total, nil
}

// PRCapState is PRCost plus the fake's one PR row: id 1 once anything wrote
// or seeded it, 0 before.
func (f *fakeStore) PRCapState(ctx context.Context, k store.PRKey) (int64, *int64, error) {
	cost, err := f.PRCost(ctx, k)
	f.mu.Lock()
	defer f.mu.Unlock()
	if len(f.Upserts) == 0 && f.prCost == nil && len(f.Runs) == 0 && f.summary == nil && f.skipState == nil {
		return 0, cost, err
	}
	return 1, cost, err
}

// commentCall is one InsertCommentCall.
type commentCall struct {
	Kind      string
	CommentID int64
	Call      store.LLMCall
}

func (f *fakeStore) InsertCommentCall(_ context.Context, _ string, _ store.PRKey, kind string, commentID int64, c store.LLMCall) error {
	f.mu.Lock()
	defer f.mu.Unlock()
	if err := f.err(); err != nil {
		return err
	}
	f.CommentCalls = append(f.CommentCalls, commentCall{Kind: kind, CommentID: commentID, Call: c})
	return nil
}

func (f *fakeStore) FreezeFinalCost(ctx context.Context, k store.PRKey) (*int64, error) {
	f.mu.Lock()
	f.Frozen++
	f.mu.Unlock()
	return f.PRCost(ctx, k)
}

func (f *fakeStore) ClaimRollup(_ context.Context, _ store.PRKey, final store.RollupFinal) (*store.RollupSnapshot, error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.Claims = append(f.Claims, final)
	if err := f.err(); err != nil {
		return nil, err
	}
	return f.rollup, nil
}

// fakeLLM returns canned review and mention results.
type fakeLLM struct {
	model  string
	effort string
	ready  bool
	vision bool
	window int
	budget int
	// threshold is TrustThreshold; 0 is the production default 256000.
	threshold int
	review    inference.ReviewResult
	mention   inference.MentionResult
	reply     inference.FindingReplyResult
	// fix answers the fix call a requests_fix reply makes.
	fix  inference.FindingFixResult
	note inference.AlmanachNoteResult
	// onReview runs during the gateway call, between prepare and post.
	onReview func()
	// onMention plays the model in a tool loop: it may run the offered
	// tools and returns the answer.
	onMention func(ctx context.Context, tools []string, run func(name, args string) string) string

	Reviews  []inference.ReviewRequest
	Mentions []inference.MentionRequest
	Replies  []inference.FindingReplyRequest
	Notes    []inference.AlmanachNoteRequest
	// conflict answers ResolveConflict; Conflicts is every request.
	conflict  inference.ConflictResult
	Conflicts []inference.ConflictRequest

	// tools is Tools; toolsOff the reason Start* gives for no loop.
	tools    bool
	toolsOff string
	// toolRounds scripts the loop Start* returns for a request with tools:
	// one entry per round, then the final answer. Nil: no loop.
	toolRounds [][]fakeToolCall
	// roundCost is what each gateway round of a loop costs.
	roundCost inference.CallCost
	// Steps counts the loops' Step calls; ToolResults is every tool's
	// result in the order they ran, Refusals every RefusePending text.
	Steps       int
	ToolResults []string
	Refusals    []string
}

// fakeToolCall is one scripted call of the model.
type fakeToolCall struct{ Name, Args string }

// fakeLoop plays fakeLLM.toolRounds, stopping where the real loop does.
type fakeLoop struct {
	f       *fakeLLM
	tools   []inference.MentionTool
	during  func() // runs in the final gateway round
	round   int
	noMore  bool
	done    bool
	pending []fakeToolCall
	costs   []inference.CallCost
}

var _ inference.Loop = (*fakeLoop)(nil)

func (l *fakeLoop) tool(name string) (inference.MentionTool, bool) {
	i := slices.IndexFunc(l.tools, func(t inference.MentionTool) bool { return t.Name == name })
	if i < 0 {
		return inference.MentionTool{}, false
	}
	return l.tools[i], true
}

func (l *fakeLoop) Step(ctx context.Context) bool {
	l.f.Steps++
	if l.done || len(l.pending) > 0 {
		return l.done
	}
	cost := l.f.roundCost
	cost.Answered = true
	l.costs = append(l.costs, cost)
	if l.noMore || l.round >= len(l.f.toolRounds) {
		l.done = true
		if l.during != nil {
			l.during()
		}
		return true
	}
	calls := l.f.toolRounds[l.round]
	l.round++
	needsWorker := slices.ContainsFunc(calls, func(call fakeToolCall) bool {
		tool, _ := l.tool(call.Name)
		return tool.Worker
	})
	for _, call := range calls {
		switch tool, known := l.tool(call.Name); {
		case !known:
			l.f.ToolResults = append(l.f.ToolResults, `{"error": "unknown tool"}`)
		case tool.Worker || !needsWorker:
			l.pending = append(l.pending, call)
		default:
			l.f.ToolResults = append(l.f.ToolResults, tool.Run(ctx, call.Args))
		}
	}
	return false
}

func (l *fakeLoop) NeedsWorker() bool {
	return slices.ContainsFunc(l.pending, func(call fakeToolCall) bool {
		tool, _ := l.tool(call.Name)
		return tool.Worker
	})
}

func (l *fakeLoop) Pending() []inference.PendingCall {
	out := make([]inference.PendingCall, len(l.pending))
	for i, call := range l.pending {
		out[i] = inference.PendingCall{Name: call.Name, Arguments: call.Args}
	}
	return out
}

func (l *fakeLoop) RunPending(ctx context.Context) {
	for _, call := range l.pending {
		tool, _ := l.tool(call.Name)
		l.f.ToolResults = append(l.f.ToolResults, tool.Run(ctx, call.Args))
	}
	l.pending = nil
}

func (l *fakeLoop) RefusePending(result string) {
	l.f.Refusals = append(l.f.Refusals, result)
	l.pending = nil
}

func (l *fakeLoop) NoMoreTools()                     { l.noMore = true }
func (l *fakeLoop) RoundCosts() []inference.CallCost { return l.costs }

func (l *fakeLoop) ReviewResult() inference.ReviewResult {
	out := l.f.review
	out.Rounds, out.Cost = l.costs, inference.SumCosts(l.costs)
	return out
}

func (l *fakeLoop) MentionResult() inference.MentionResult {
	out := l.f.mention
	out.Rounds, out.Cost = l.costs, inference.SumCosts(l.costs)
	return out
}

func (f *fakeLLM) Tools() bool { return f.tools }

// StartReview and StartMention record the request only with a loop: without
// one the caller goes on to Review or Mention, which records it.
func (f *fakeLLM) StartReview(req inference.ReviewRequest) (inference.Loop, string) {
	if len(req.Tools) == 0 || f.toolRounds == nil {
		return nil, f.toolsOff
	}
	f.Reviews = append(f.Reviews, req)
	return &fakeLoop{f: f, tools: req.Tools, during: f.onReview}, ""
}

func (f *fakeLLM) StartMention(req inference.MentionRequest) (inference.Loop, string) {
	if len(req.Tools) == 0 || f.toolRounds == nil {
		return nil, f.toolsOff
	}
	f.Mentions = append(f.Mentions, req)
	return &fakeLoop{f: f, tools: req.Tools}, ""
}

func (f *fakeLLM) FindingFix(context.Context, inference.FindingFixRequest) inference.FindingFixResult {
	return f.fix
}

func newFakeLLM() *fakeLLM {
	return &fakeLLM{
		model:  "gpt-5.5",
		effort: "high",
		ready:  true,
		window: 1_000_000,
		budget: 628_000,
		review: inference.ReviewResult{
			Outcome: inference.OutcomeOK,
			Review:  inference.ParsedReview{Summary: inference.NewReviewSummary()},
		},
	}
}

func (f *fakeLLM) Model() string { return f.model }

// Label mirrors the real client rather than returning a canned string: a fake
// that formats the label its own way would keep passing if the real one
// changed.
func (f *fakeLLM) Label() string         { return config.ModelLabel(f.model, f.effort) }
func (f *fakeLLM) Ready() bool           { return f.ready }
func (f *fakeLLM) ContextWindow() int    { return f.window }
func (f *fakeLLM) InputTokenBudget() int { return f.budget }

func (f *fakeLLM) TrustThreshold() int { return cmp.Or(f.threshold, 256_000) }

// TimeoutOf is the production client's rule: a stream bound when its
// sentinel is in err, else the call cap.
func (f *fakeLLM) TimeoutOf(err error) time.Duration {
	switch {
	case errors.Is(err, llmwire.ErrStreamIdle):
		return inference.IdleTimeout
	case errors.Is(err, llmwire.ErrNoResponseHeaders):
		return inference.HeaderTimeout
	}
	return config.DefaultCallTimeout
}

func (f *fakeLLM) Review(_ context.Context, req inference.ReviewRequest) inference.ReviewResult {
	f.Reviews = append(f.Reviews, req)
	if f.onReview != nil {
		f.onReview()
	}
	return f.review
}

func (f *fakeLLM) Mention(ctx context.Context, req inference.MentionRequest) inference.MentionResult {
	f.Mentions = append(f.Mentions, req)
	if f.onMention != nil {
		var names []string
		for _, t := range req.Tools {
			names = append(names, t.Name)
		}
		run := func(name, args string) string {
			for _, t := range req.Tools {
				if t.Name == name {
					return t.Run(ctx, args)
				}
			}
			return ""
		}
		answer := f.onMention(ctx, names, run)
		return inference.MentionResult{Outcome: inference.OutcomeOK, Answer: answer}
	}
	out := f.mention
	// As the client does: the fix call follows an `apply` that has one.
	if out.Outcome == inference.OutcomeOK && out.Apply && req.Fix != nil {
		fix := f.fix
		out.Fix = &fix
	}
	return out
}

func (f *fakeLLM) ResolveConflict(_ context.Context, req inference.ConflictRequest) inference.ConflictResult {
	f.Conflicts = append(f.Conflicts, req)
	return f.conflict
}

func (f *fakeLLM) FindingReply(_ context.Context, req inference.FindingReplyRequest) inference.FindingReplyResult {
	f.Replies = append(f.Replies, req)
	out := f.reply
	// As the client does: the fix call follows a fix request that has one.
	if out.Outcome == inference.OutcomeOK && out.Reply.Intent == inference.IntentRequestsFix && req.Fix != nil {
		fix := f.fix
		out.Fix = &fix
	}
	return out
}

// fakeJira serves one ticket and optionally its parent.
type fakeJira struct {
	ticket *jira.Ticket
	parent *jira.Ticket
	err    error
	Calls  []string
}

func (f *fakeJira) FetchTicketWithParent(_ context.Context, key string) (*jira.Ticket, *jira.Ticket, error) {
	f.Calls = append(f.Calls, key)
	return f.ticket, f.parent, f.err
}

// fakeRiptide records emitted rollups.
type fakeRiptide struct {
	enabled bool
	Emitted []riptide.Rollup
}

func (f *fakeRiptide) Enabled() bool { return f.enabled }
func (f *fakeRiptide) EmitPRCompleted(_ context.Context, r riptide.Rollup) {
	f.Emitted = append(f.Emitted, r)
}

// fakeTokens counts one token per four bytes, which is close enough to real
// text for budget arithmetic and is exact enough to assert on.
type fakeTokens struct {
	mu sync.Mutex

	// Counted records the byte length of every text handed to Count. The
	// byte pre-check in fetchCumulativeDiff is only observable as an
	// absence, so the sizes must be recorded to assert one.
	Counted []int
}

func (f *fakeTokens) Count(text string) int {
	f.mu.Lock()
	f.Counted = append(f.Counted, len(text))
	f.mu.Unlock()
	return (len(text) + 3) / 4
}

// counted reports whether a text of exactly n bytes was tokenized.
func (f *fakeTokens) counted(n int) bool {
	f.mu.Lock()
	defer f.mu.Unlock()
	for _, got := range f.Counted {
		if got == n {
			return true
		}
	}
	return false
}
