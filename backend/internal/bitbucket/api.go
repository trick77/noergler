package bitbucket

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"mime/multipart"
	"net/http"
	"net/url"
	pathpkg "path"
	"strconv"
	"strings"
)

// pageLimit is the page size for every paged collection.
const pageLimit = 100

// CheckConnectivity proves the token works and logs which server answered.
// Any non-2xx is an error: this runs at startup and a failure aborts boot.
func (c *Client) CheckConnectivity(ctx context.Context) error {
	var props struct {
		Version     string `json:"version"`
		DisplayName string `json:"displayName"`
	}
	if err := c.do(ctx, http.MethodGet, apiBase+"/application-properties", nil, nil, &props); err != nil {
		return err
	}
	name, version := props.DisplayName, props.Version
	if name == "" {
		name = "?"
	}
	if version == "" {
		version = "?"
	}
	c.log.Info("Bitbucket Server " + name + " v" + version)
	return nil
}

// Identity proves the token and returns the account Bitbucket says it belongs
// to: the X-AUSERNAME header, else the applinks whoami servlet (plain text),
// "" when neither names one (a proxy stripping the header, the servlet
// absent, blocked or redirected). A passing fault of the servlet is an
// error instead. Logs nothing; the caller decides what a failure means.
func (c *Client) Identity(ctx context.Context) (string, error) {
	path := apiBase + "/application-properties"
	who, err := c.identityGet(ctx, path, "application/json")
	if err != nil {
		return "", err
	}
	if who.header != "" {
		return who.header, nil
	}
	// Only a name, and the token is proven above, so the servlet's answer
	// says nothing about it. A passing fault (no answer, a 5xx, a 429) is an
	// error: "" would read as a mismatch, final for the account. Any other
	// refusal (absent, a WAF's 403, a redirect to an SSO login) is lasting:
	// nobody can say, "".
	w, err := c.identityGet(ctx, "/plugins/servlet/applinks/whoami", "text/plain")
	if err != nil {
		if passingFault(err) {
			return "", err
		}
		return "", nil //nolint:nilerr // a lasting refusal names no account; the token is proven above
	}
	return strings.TrimSpace(w.body), nil
}

// passingFault is a failure worth asking again: no answer, a 5xx, a 429.
func passingFault(err error) bool {
	st := Status(err)
	return st == 0 || st >= 500 || st == http.StatusTooManyRequests
}

type identityAnswer struct{ header, body string }

// identityGet GETs path for Identity: its X-AUSERNAME and its first 256 bytes.
func (c *Client) identityGet(ctx context.Context, path, accept string) (identityAnswer, error) {
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, c.url(path, nil), nil)
	if err != nil {
		return identityAnswer{}, err
	}
	req.Header.Set("Accept", accept)
	resp, err := c.send(req)
	if err != nil {
		return identityAnswer{}, err
	}
	defer func() { _ = resp.Body.Close() }()
	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		return identityAnswer{}, statusError(http.MethodGet, path, resp)
	}
	body, _ := io.ReadAll(io.LimitReader(resp.Body, 256))
	_, _ = io.Copy(io.Discard, resp.Body)
	return identityAnswer{header: resp.Header.Get("X-AUSERNAME"), body: string(body)}, nil
}

// prPath is the base path of one pull request.
func prPath(project, repo string, prID int) string {
	return fmt.Sprintf("%s/projects/%s/repos/%s/pull-requests/%d", apiBase, project, repo, prID)
}

// FetchPRDiff returns the PR's full diff as text. contextLines is omitted
// entirely when not positive, which is what Bitbucket wants for a bare diff.
func (c *Client) FetchPRDiff(ctx context.Context, project, repo string, prID, contextLines int) (string, error) {
	var query url.Values
	if contextLines > 0 {
		query = url.Values{"contextLines": {strconv.Itoa(contextLines)}}
	}
	what := fmt.Sprintf("%s/%s#%d diff", project, repo, prID)
	return c.getTextCapped(ctx, prPath(project, repo, prID)+"/diff", query, "text/plain", what, c.maxDiffBytes)
}

// FetchPRFileDiff returns the PR's diff of one file as text, the same
// endpoint as FetchPRDiff with the path appended; srcPath is a moved file's
// old path ("" otherwise), so the diff is against it rather than all added.
func (c *Client) FetchPRFileDiff(ctx context.Context, project, repo string, prID int, path, srcPath string) (string, error) {
	var query url.Values
	if srcPath != "" {
		query = url.Values{"srcPath": {srcPath}}
	}
	what := fmt.Sprintf("%s/%s#%d diff %s", project, repo, prID, path)
	return c.getTextCapped(ctx, prPath(project, repo, prID)+"/diff/"+path, query, "text/plain", what, c.maxDiffBytes)
}

// FetchCommitDiff returns what one push changed on a PR: the PR diff from
// fromCommit to toCommit, raw text like FetchPRDiff.
//
// The diff holds this push's lines only while fromCommit is still one of the
// PR's commits and no merge commit lies between the two. A rebase or force
// push drops fromCommit; a merge of the target branch brings its lines in.
// Either way a diff would pass upstream lines off as the push's, evidence
// for a wrong "fixed", so both come back as ErrIncrementalDiffUnavailable
// and the caller reviews the whole PR. Not compare/diff: it serves JSON only
// and answers text/plain with 406, every time.
func (c *Client) FetchCommitDiff(ctx context.Context, project, repo string, prID int, fromCommit, toCommit string) (string, error) {
	onPR, err := c.prHasCommit(ctx, project, repo, prID, fromCommit)
	if err != nil {
		return "", err
	}
	if !onPR {
		return "", fmt.Errorf("%s is no longer a commit of the PR (history rewritten): %w",
			shortSHA(fromCommit), ErrIncrementalDiffUnavailable)
	}
	merge, err := c.firstMerge(ctx, project, repo, fromCommit, toCommit)
	if err != nil {
		return "", err
	}
	if merge != "" {
		return "", fmt.Errorf("merge commit %s in %s..%s: %w",
			shortSHA(merge), shortSHA(fromCommit), shortSHA(toCommit), ErrIncrementalDiffUnavailable)
	}
	query := url.Values{"sinceId": {fromCommit}, "untilId": {toCommit}}
	what := fmt.Sprintf("%s/%s#%d diff %s..%s", project, repo, prID, shortSHA(fromCommit), shortSHA(toCommit))
	return c.getTextCapped(ctx, prPath(project, repo, prID)+"/diff", query, "text/plain", what, c.maxDiffBytes)
}

// prHasCommit reports whether commit is among the PR's commits, reading no
// page past the one that has it. Exact match: both sides are full SHAs, and
// a prefix could match an unrelated commit.
func (c *Client) prHasCommit(ctx context.Context, project, repo string, prID int, commit string) (bool, error) {
	onPR := false
	err := c.scan(ctx, prPath(project, repo, prID)+"/commits", func(v map[string]any) bool {
		id, _ := v["id"].(string)
		onPR = id == commit
		return onPR
	})
	return onPR && err == nil, err
}

// firstMerge returns the id of a merge commit reachable from until but not
// from since, or "" when there is none. One commit is enough, so one page of
// one.
func (c *Client) firstMerge(ctx context.Context, project, repo, since, until string) (string, error) {
	var p page
	query := url.Values{"since": {since}, "until": {until}, "merges": {"only"}, "limit": {"1"}}
	if err := c.do(ctx, http.MethodGet, targetPath(project, repo)+"/commits", query, nil, &p); err != nil {
		return "", err
	}
	if len(p.Values) == 0 {
		return "", nil
	}
	id, _ := p.Values[0]["id"].(string)
	if id == "" {
		id = "?"
	}
	return id, nil
}

// FetchPRChanges returns the paths of every file in a PR, in the order
// Bitbucket reports them.
//
// This is the file list only, no diff bodies, so it stays cheap on a PR whose
// diff is far too large to fetch. That is its one caller: the too-large log
// path, where the cap tripped at the socket and the truncated head covers only
// the files that fit inside it.
//
// Decoding is deliberately tolerant. Bitbucket nests the path under
// `path.toString`; an entry that does not carry one is skipped rather than
// failing the call, so an unexpected shape degrades to a short list instead of
// turning a failure path into a second failure.
func (c *Client) FetchPRChanges(ctx context.Context, project, repo string, prID int) ([]string, error) {
	cs, err := c.FetchPRChangeSet(ctx, project, repo, prID)
	if err != nil {
		return nil, err
	}
	paths := make([]string, 0, len(cs.Changes))
	for _, ch := range cs.Changes {
		paths = append(paths, ch.Path)
	}
	return paths, nil
}

// ChangeSet is a PR's changed files with the two commits its diff is taken
// between: FromHash is the PR's base (the merge base, not the target's tip),
// ToHash its head. Either is "" when Bitbucket leaves it out.
type ChangeSet struct {
	FromHash, ToHash string
	Changes          []Change
}

// Change is one changed file. Type is Bitbucket's (ADD, DELETE, MODIFY,
// MOVE, COPY); SrcPath the old path of a move or copy; ContentID and
// FromContentID the git blob ids of the two versions, "" when absent.
type Change struct {
	Path, SrcPath, Type, ContentID, FromContentID string
}

// FetchPRChangeSet is the PR's changed files with what a screenshot
// comparison needs: the commits on either side and each file's blob ids, so
// an unchanged pair is known without reading it. FetchPRChanges is its path
// list.
//
// Decoding is tolerant per entry, strict over the whole: an entry without
// `path.toString` is skipped, but entries that ALL fail mean the response
// shape is not what this assumes, and that is an error. An empty set with no
// error would read as "nothing changed" and hide the breakage.
func (c *Client) FetchPRChangeSet(ctx context.Context, project, repo string, prID int) (ChangeSet, error) {
	var cs ChangeSet
	entries := 0
	err := c.pages(ctx, prPath(project, repo, prID)+"/changes", func(p page) bool {
		if cs.FromHash == "" {
			cs.FromHash, cs.ToHash = p.FromHash, p.ToHash
		}
		for _, v := range p.Values {
			entries++
			// Directories carry nodeType DIRECTORY; only files have diffs.
			if nodeType, ok := v["nodeType"].(string); ok && !strings.EqualFold(nodeType, "FILE") {
				continue
			}
			ch := Change{Path: pathString(v["path"]), SrcPath: pathString(v["srcPath"])}
			ch.Type, _ = v["type"].(string)
			ch.ContentID, _ = v["contentId"].(string)
			ch.FromContentID, _ = v["fromContentId"].(string)
			if ch.Path != "" {
				cs.Changes = append(cs.Changes, ch)
			}
		}
		return false
	})
	if err != nil {
		return ChangeSet{}, err
	}
	if entries > 0 && len(cs.Changes) == 0 {
		return ChangeSet{}, fmt.Errorf("changes: %d entries, none carried path.toString", entries)
	}
	return cs, nil
}

// pathString is a change's path object as one string, "" when absent.
func pathString(v any) string {
	m, _ := v.(map[string]any)
	s, _ := m["toString"].(string)
	return s
}

func shortSHA(s string) string {
	if len(s) > 10 {
		return s[:10]
	}
	return s
}

// FetchFileContent returns one file at one commit. Unlike the diff endpoints
// this goes out with the default JSON Accept.
func (c *Client) FetchFileContent(ctx context.Context, project, repo, commit, path string) (string, error) {
	return c.getTextCapped(ctx, rawPath(project, repo, path), url.Values{"at": {commit}}, "", path, c.maxFileBytes)
}

// FetchFileBytes is FetchFileContent for a binary file: the bytes as served,
// under the same cap.
func (c *Client) FetchFileBytes(ctx context.Context, project, repo, commit, path string) ([]byte, error) {
	return c.getCapped(ctx, rawPath(project, repo, path), url.Values{"at": {commit}}, "", path, c.maxFileBytes)
}

// rawPath addresses one file's raw content in a repo.
func rawPath(project, repo, path string) string {
	return fmt.Sprintf("%s/projects/%s/repos/%s/raw/%s", apiBase, project, repo, path)
}

// PostInlineComment anchors a finished comment body to one line of one file.
//
// body is rendered by the caller: this client decides only where the comment
// goes. Bitbucket rejects an ADDED anchor on a line the diff shows as context,
// and there is no way to tell which from the diff alone, so a 400 is retried
// once as CONTEXT. Only a 400 retries; anything else fails on the first try.
//
// rng with End > line anchors the range line..End (a multi-line comment);
// the zero Range, or an End not past line, anchors line alone.
func (c *Client) PostInlineComment(ctx context.Context, project, repo string, prID int, file string, line int, rng Range, body string) (int, error) {
	return c.postAnchored(ctx, prPath(project, repo, prID)+"/comments", "comment", file, line, rng, body)
}

// PostInlineTask is PostInlineComment as a task: the same anchor posted to
// blocker-comments, the Bitbucket DC 7.6 reference's "Blocker file line
// comment". It blocks the merge only where the repo's "incomplete tasks"
// merge check is on.
func (c *Client) PostInlineTask(ctx context.Context, project, repo string, prID int, file string, line int, rng Range, body string) (int, error) {
	return c.postAnchored(ctx, prPath(project, repo, prID)+"/blocker-comments", "task", file, line, rng, body)
}

// Range is the rest of a multi-line anchor: its last line, and whether
// each end is an added line (else context). The zero value is one line.
type Range struct {
	End                  int
	StartAdded, EndAdded bool
}

// lineType is Bitbucket's anchor line type for an end.
func lineType(added bool) string {
	if added {
		return "ADDED"
	}
	return "CONTEXT"
}

// ErrRangeRejected means Bitbucket refused a range anchor with its ends'
// own line types and as CONTEXT on both (400 each). It wraps the last
// error; the caller decides whether to post on one line instead.
var ErrRangeRejected = errors.New("range anchor rejected")

// ErrRangeIgnored means a range comment was created (its id is returned) but
// the answer carries no multilineMarker: Bitbucket anchored one line only.
var ErrRangeIgnored = errors.New("range anchor ignored")

// postAnchored posts body on one line of file at path, ADDED then CONTEXT
// on a 400. what names it in the log. rng.End > line posts a range instead.
func (c *Client) postAnchored(ctx context.Context, path, what, file string, line int, rng Range, body string) (int, error) {
	if rng.End > line {
		return c.postRange(ctx, path, what, file, line, rng, body)
	}
	var lastErr error
	for _, lineType := range [...]string{"ADDED", "CONTEXT"} {
		payload := map[string]any{
			"text": body,
			"anchor": map[string]any{
				"path":     file,
				"line":     line,
				"fileType": "TO",
				"lineType": lineType,
			},
		}
		var created struct {
			ID int `json:"id"`
		}
		err := c.do(ctx, http.MethodPost, path, nil, payload, &created)
		if err == nil {
			c.log.InfoContext(ctx, fmt.Sprintf("Posted inline %s on %s:%d", what, file, line))
			return created.ID, nil
		}
		lastErr = err
		if Status(err) != http.StatusBadRequest {
			return 0, err
		}
	}
	// Both anchors rejected: log what Bitbucket objected to, then fail. The
	// caller counts the miss and carries on with the other findings.
	c.log.WarnContext(ctx, fmt.Sprintf("Inline %s rejected for %s:%d: %v", what, file, line, lastErr))
	return 0, lastErr
}

// postRange posts body on lines line..rng.End. Bitbucket DC 10.2 wants both
// multilineMarker and multilineSpan (400 with the marker alone), and
// anchor.line is the range's last line. Each end carries its own line type
// (a range may start on context and end on an added line); a 400 retries
// once as CONTEXT on both, unless that was the first try. Refused is
// ErrRangeRejected, never a silent single-line post: the body may hold a
// fence written for the range.
func (c *Client) postRange(ctx context.Context, path, what, file string, line int, rng Range, body string) (int, error) {
	endLine := rng.End
	tries := [][2]string{{lineType(rng.StartAdded), lineType(rng.EndAdded)}}
	if rng.StartAdded || rng.EndAdded {
		tries = append(tries, [2]string{"CONTEXT", "CONTEXT"})
	}
	var lastErr error
	for _, types := range tries {
		payload := map[string]any{
			"text": body,
			"anchor": map[string]any{
				"path":     file,
				"line":     endLine,
				"fileType": "TO",
				"lineType": types[1],
				"multilineMarker": map[string]any{
					"startLine":     line,
					"startLineType": types[0],
				},
				"multilineSpan": map[string]any{
					"dstSpanStart": line,
					"dstSpanEnd":   endLine,
				},
			},
		}
		var created struct {
			ID     int `json:"id"`
			Anchor *struct {
				MultilineMarker json.RawMessage `json:"multilineMarker"`
			} `json:"anchor"`
		}
		err := c.do(ctx, http.MethodPost, path, nil, payload, &created)
		if err == nil {
			if created.Anchor == nil || len(created.Anchor.MultilineMarker) == 0 || isNull(created.Anchor.MultilineMarker) {
				c.log.WarnContext(ctx, fmt.Sprintf("Inline %s on %s:%d-%d posted without its range", what, file, line, endLine))
				return created.ID, ErrRangeIgnored
			}
			c.log.InfoContext(ctx, fmt.Sprintf("Posted inline %s on %s:%d-%d", what, file, line, endLine))
			return created.ID, nil
		}
		lastErr = err
		if Status(err) != http.StatusBadRequest {
			return 0, err
		}
	}
	c.log.WarnContext(ctx, fmt.Sprintf("Inline %s range rejected for %s:%d-%d: %v", what, file, line, endLine, lastErr))
	return 0, fmt.Errorf("%w: %w", ErrRangeRejected, lastErr)
}

// isNull reports whether raw is the JSON literal null.
func isNull(raw json.RawMessage) bool {
	return string(bytes.TrimSpace(raw)) == "null"
}

// PostPRComment posts a top-level comment and returns its id and version. The
// version is needed to edit it later; Bitbucket omits it on a fresh comment,
// which means 0.
func (c *Client) PostPRComment(ctx context.Context, project, repo string, prID int, text string) (id, version int, err error) {
	var created struct {
		ID      int `json:"id"`
		Version int `json:"version"`
	}
	if err := c.do(ctx, http.MethodPost, prPath(project, repo, prID)+"/comments", nil,
		map[string]any{"text": text}, &created); err != nil {
		return 0, 0, err
	}
	c.log.InfoContext(ctx, fmt.Sprintf("Posted summary comment on PR %d", prID))
	return created.ID, created.Version, nil
}

// ReplyToComment answers one comment in its thread and returns the new
// comment's id, so a later reply under it can be told apart from any other.
func (c *Client) ReplyToComment(ctx context.Context, project, repo string, prID, parentCommentID int, text string) (int, error) {
	var created struct {
		ID int `json:"id"`
	}
	payload := map[string]any{"text": text, "parent": map[string]any{"id": parentCommentID}}
	if err := c.do(ctx, http.MethodPost, prPath(project, repo, prID)+"/comments", nil, payload, &created); err != nil {
		return 0, err
	}
	c.log.InfoContext(ctx, fmt.Sprintf("Replied to comment %d on PR %d", parentCommentID, prID))
	return created.ID, nil
}

// Comment is one PR comment as Bitbucket returns it.
type Comment struct {
	ID      int    `json:"id"`
	Version int    `json:"version"`
	Text    string `json:"text"`
	Author  struct {
		Name        string `json:"name"`
		DisplayName string `json:"displayName"`
	} `json:"author"`
	// Anchor is set on a file comment, nil on a general one. Bitbucket puts
	// it on the thread's root only, not on its replies.
	Anchor *CommentAnchor `json:"anchor"`
	// ThreadResolved is set on a thread's root once someone resolved it.
	ThreadResolved bool `json:"threadResolved"`
	// Severity is BLOCKER on a task, NORMAL on a comment; State is OPEN or
	// RESOLVED (a task done). Bitbucket DC 7.2+.
	Severity string `json:"severity"`
	State    string `json:"state"`
	// Properties.SuggestionState is UNAPPLIED on a comment with a
	// suggestion block, APPLIED once someone clicked Apply. Applying edits
	// nothing else of the comment (version and updatedDate stay), so this
	// is the one trace.
	Properties struct {
		SuggestionState string `json:"suggestionState"`
	} `json:"properties"`
}

// SuggestionApplied reports whether the comment's suggestion was applied in
// Bitbucket.
func (c *Comment) SuggestionApplied() bool {
	return c.Properties.SuggestionState == "APPLIED"
}

// CommentAnchor is where a file comment sits. Line is 0 on a comment on the
// whole file. FileType "FROM" puts Line in the old file (a removed line, or
// the left side of a side-by-side view), "TO" in the new one.
type CommentAnchor struct {
	Path     string `json:"path"`
	Line     int    `json:"line"`
	FileType string `json:"fileType"`
	// Orphaned: the anchored line is gone from the PR's current diff, so
	// Line points at code that has since changed.
	Orphaned bool `json:"orphaned"`
	// DiffType is the diff the line was commented on: EFFECTIVE (the PR's
	// diff, kept current by Bitbucket), COMMIT or RANGE (one commit's or a
	// range's, whose ToHash is the version Line belongs to). Empty on an
	// older server: read as EFFECTIVE.
	DiffType string `json:"diffType"`
	ToHash   string `json:"toHash"`
	// MultilineMarker is set on a range comment: Line is then the range's
	// last line, StartLine its first.
	MultilineMarker *MultilineMarker `json:"multilineMarker"`
}

// MultilineMarker is a range comment's first line.
type MultilineMarker struct {
	StartLine int `json:"startLine"`
}

// StartLine is the anchor's first line: the range's start on a range
// comment, else Line.
func (a CommentAnchor) StartLine() int {
	if a.MultilineMarker != nil && a.MultilineMarker.StartLine > 0 {
		return a.MultilineMarker.StartLine
	}
	return a.Line
}

// FetchPRComment reads one comment, for its current text and version.
func (c *Client) FetchPRComment(ctx context.Context, project, repo string, prID, commentID int) (*Comment, error) {
	var out Comment
	path := fmt.Sprintf("%s/comments/%d", prPath(project, repo, prID), commentID)
	if err := c.do(ctx, http.MethodGet, path, nil, nil, &out); err != nil {
		return nil, err
	}
	return &out, nil
}

// UpdatePRComment edits a comment, holding the version it was read at. A
// concurrent edit (409) returns ErrVersionConflict: the caller posts a new
// comment rather than clobbering whatever landed.
func (c *Client) UpdatePRComment(ctx context.Context, project, repo string, prID, commentID, version int, text string) (int, error) {
	path := fmt.Sprintf("%s/comments/%d", prPath(project, repo, prID), commentID)
	var updated struct {
		Version int `json:"version"`
	}
	err := c.do(ctx, http.MethodPut, path, nil, map[string]any{"text": text, "version": version}, &updated)
	if Status(err) == http.StatusConflict {
		c.log.WarnContext(ctx, fmt.Sprintf(
			"Version conflict updating comment %d on PR %d, falling back to a new comment", commentID, prID))
		return 0, ErrVersionConflict
	}
	if err != nil {
		return 0, err
	}
	c.log.InfoContext(ctx, fmt.Sprintf("Updated comment %d on PR %d", commentID, prID))
	return updated.Version, nil
}

// ResolveCommentThread resolves the thread a root comment starts, as the
// UI's Resolve does: PUT the comment with its version and threadResolved.
// A reply's id is refused (400), so it takes the root's.
//
// A resolved thread takes no replies: a caller with something to say posts
// it first. The version is read fresh, and a 409 (a reply or edit landed in
// between) is retried once with the version read again.
func (c *Client) ResolveCommentThread(ctx context.Context, project, repo string, prID, commentID int) error {
	if err := c.putWithFreshVersion(ctx, project, repo, prID, commentID, map[string]any{"threadResolved": true}); err != nil {
		return err
	}
	c.log.InfoContext(ctx, fmt.Sprintf("Resolved comment thread %d on PR %d", commentID, prID))
	return nil
}

// PostPRTask posts a task: a top-level comment with severity BLOCKER
// (Bitbucket DC 7.2+). It blocks the merge only where the repo's "incomplete
// tasks" merge check is on.
func (c *Client) PostPRTask(ctx context.Context, project, repo string, prID int, text string) (int, error) {
	var created struct {
		ID int `json:"id"`
	}
	if err := c.do(ctx, http.MethodPost, prPath(project, repo, prID)+"/comments", nil,
		map[string]any{"text": text, "severity": "BLOCKER"}, &created); err != nil {
		return 0, err
	}
	c.log.InfoContext(ctx, fmt.Sprintf("Posted task %d on PR %d", created.ID, prID))
	return created.ID, nil
}

// OpenTasks is every open task on the PR, one paged call
// (blocker-comments?state=OPEN, Bitbucket DC 7.2+): text, version and
// author included.
func (c *Client) OpenTasks(ctx context.Context, project, repo string, prID int) ([]Comment, error) {
	var out []Comment
	err := walkPages(ctx, c, prPath(project, repo, prID)+"/blocker-comments", url.Values{"state": {"OPEN"}}, func(p pageOf[Comment]) bool {
		out = append(out, p.Values...)
		return false
	})
	if err != nil {
		return nil, err
	}
	return out, nil
}

// ResolveTask marks a task done: PUT the comment with its version and state
// RESOLVED, which the comment's author (noergler) may do. The version is
// read fresh, a 409 retried once, as ResolveCommentThread does.
func (c *Client) ResolveTask(ctx context.Context, project, repo string, prID, commentID int) error {
	if err := c.putWithFreshVersion(ctx, project, repo, prID, commentID, map[string]any{"state": "RESOLVED"}); err != nil {
		return err
	}
	c.log.InfoContext(ctx, fmt.Sprintf("Resolved task %d on PR %d", commentID, prID))
	return nil
}

// putWithFreshVersion PUTs fields onto a comment with its version read
// fresh, retrying once with the version read again on a 409.
func (c *Client) putWithFreshVersion(ctx context.Context, project, repo string, prID, commentID int, fields map[string]any) error {
	path := fmt.Sprintf("%s/comments/%d", prPath(project, repo, prID), commentID)
	var err error
	for range 2 {
		var cur *Comment
		if cur, err = c.FetchPRComment(ctx, project, repo, prID, commentID); err != nil {
			return err
		}
		body := map[string]any{"version": cur.Version}
		for k, v := range fields {
			body[k] = v
		}
		err = c.do(ctx, http.MethodPut, path, nil, body, nil)
		if Status(err) != http.StatusConflict {
			break
		}
	}
	return err
}

// DefaultBranch is the repo's configured default branch as a ref id
// (refs/heads/main), set even before the branch exists.
func (c *Client) DefaultBranch(ctx context.Context, project, repo string) (string, error) {
	var ref struct {
		ID string `json:"id"`
	}
	if err := c.do(ctx, http.MethodGet, targetPath(project, repo)+"/default-branch", nil, nil, &ref); err != nil {
		return "", err
	}
	if ref.ID == "" {
		return "", fmt.Errorf("%s/%s: default branch without an id", project, repo)
	}
	return ref.ID, nil
}

// targetPath addresses a project (repo == "") or one repo inside it. Project
// webhooks (Bitbucket DC 8.8+) share body shape and paging with repo webhooks;
// only the path differs.
func targetPath(project, repo string) string {
	base := apiBase + "/projects/" + project
	if repo == "" {
		return base
	}
	return base + "/repos/" + repo
}

// pageOf is one page of a paged collection of V.
type pageOf[V any] struct {
	Values        []V   `json:"values"`
	IsLastPage    *bool `json:"isLastPage"`
	NextPageStart *int  `json:"nextPageStart"`
	// FromHash and ToHash: a PR changes page only.
	FromHash string `json:"fromHash"`
	ToHash   string `json:"toHash"`
}

// page is one page of an untyped collection.
type page = pageOf[map[string]any]

// paged walks every page of a collection.
func (c *Client) paged(ctx context.Context, path string) ([]map[string]any, error) {
	var out []map[string]any
	err := c.scan(ctx, path, func(v map[string]any) bool {
		out = append(out, v)
		return false
	})
	if err != nil {
		return nil, err
	}
	return out, nil
}

// scan walks a collection page by page until found returns true, fetching no
// page past that one. It stops on isLastPage (a response without the field
// counts as the last), and also when nextPageStart fails to advance, so a
// server echoing an offset cannot spin this forever.
func (c *Client) scan(ctx context.Context, path string, found func(map[string]any) bool) error {
	return c.pages(ctx, path, func(p page) bool {
		for _, v := range p.Values {
			if found(v) {
				return true
			}
		}
		return false
	})
}

// pages is scan a page at a time, for a caller that reads the page's own
// fields too (a PR's changes carry its base and head there). done stops it.
func (c *Client) pages(ctx context.Context, path string, done func(page) bool) error {
	return walkPages(ctx, c, path, nil, done)
}

// walkPages is pages for a typed collection; filter adds its own query
// parameters to every page's request.
func walkPages[V any](ctx context.Context, c *Client, path string, filter url.Values, done func(pageOf[V]) bool) error {
	start := 0
	for {
		var p pageOf[V]
		query := url.Values{"start": {strconv.Itoa(start)}, "limit": {strconv.Itoa(pageLimit)}}
		for k, v := range filter {
			query[k] = v
		}
		if err := c.do(ctx, http.MethodGet, path, query, nil, &p); err != nil {
			return err
		}
		if done(p) {
			return nil
		}
		if p.IsLastPage == nil || *p.IsLastPage {
			return nil
		}
		if p.NextPageStart == nil || *p.NextPageStart <= start {
			return nil
		}
		start = *p.NextPageStart
	}
}

// ListRepos returns every repository in a project.
func (c *Client) ListRepos(ctx context.Context, project string) ([]map[string]any, error) {
	return c.paged(ctx, apiBase+"/projects/"+project+"/repos")
}

// Webhook is a webhook as Bitbucket stores it.
type Webhook struct {
	ID            int      `json:"id,omitempty"`
	Name          string   `json:"name"`
	URL           string   `json:"url"`
	Active        bool     `json:"active"`
	Events        []string `json:"events"`
	Configuration struct {
		Secret string `json:"secret,omitempty"`
	} `json:"configuration"`
	SSLVerificationRequired bool `json:"sslVerificationRequired"`
}

// ListWebhooks returns the webhooks on a project or one repo.
func (c *Client) ListWebhooks(ctx context.Context, project, repo string) ([]map[string]any, error) {
	return c.paged(ctx, targetPath(project, repo)+"/webhooks")
}

// CreateWebhook registers a webhook and returns it with its assigned id.
func (c *Client) CreateWebhook(ctx context.Context, project, repo string, body Webhook) (*Webhook, error) {
	var out Webhook
	if err := c.do(ctx, http.MethodPost, targetPath(project, repo)+"/webhooks", nil, body, &out); err != nil {
		return nil, err
	}
	return &out, nil
}

// UpdateWebhook replaces a webhook's settings.
func (c *Client) UpdateWebhook(ctx context.Context, project, repo string, webhookID int, body Webhook) (*Webhook, error) {
	var out Webhook
	path := fmt.Sprintf("%s/webhooks/%d", targetPath(project, repo), webhookID)
	if err := c.do(ctx, http.MethodPut, path, nil, body, &out); err != nil {
		return nil, err
	}
	return &out, nil
}

// DeleteWebhook removes a webhook.
func (c *Client) DeleteWebhook(ctx context.Context, project, repo string, webhookID int) error {
	path := fmt.Sprintf("%s/webhooks/%d", targetPath(project, repo), webhookID)
	return c.do(ctx, http.MethodDelete, path, nil, nil, nil)
}

// GrantUserPermission gives username a permission (PROJECT_WRITE, REPO_WRITE)
// on the target. Needs admin rights there. Bitbucket takes this as query
// parameters, not a body.
func (c *Client) GrantUserPermission(ctx context.Context, project, repo, username, permission string) error {
	query := url.Values{"name": {username}, "permission": {permission}}
	return c.do(ctx, http.MethodPut, targetPath(project, repo)+"/permissions/users", query, nil, nil)
}

// UserPermission is a user's effective permission on a target, "" when the
// user has none there.
//
// The names are Bitbucket's: PROJECT_READ / PROJECT_WRITE / PROJECT_ADMIN on
// a project, REPO_READ / REPO_WRITE / REPO_ADMIN on a repository.
type UserPermission string

// CanWrite reports whether the permission allows posting a comment. ADMIN
// includes WRITE, so both pass; READ and "" do not.
func (p UserPermission) CanWrite() bool {
	return strings.HasSuffix(string(p), "_WRITE") || strings.HasSuffix(string(p), "_ADMIN")
}

// UserPermissionOn reads username's EFFECTIVE permission on the target: the
// one granted on the target itself, or inherited from the project when the
// target is a repository.
//
// noergler needs WRITE, not read: it posts review comments. Proving the bot
// can GET the repository proves nothing about that, which is why this exists
// beside GetRepo rather than instead of it.
//
// The project fallback is the part that is easy to get wrong. Bitbucket's
// per-repository permission listing returns only what was granted ON THAT
// REPOSITORY. A bot holding PROJECT_WRITE can comment on every repository
// under the project and appears in none of their listings, so checking the
// repository alone reports "cannot write" for a bot that can - and
// grant-bot grants PROJECT_WRITE for a whole-project target, which makes
// that the normal setup rather than a corner.
//
// A permission granted to a GROUP the bot belongs to is still not visible
// here; that needs /permissions/groups and the bot's group membership,
// which the caller's token may not be able to read. A false "cannot write"
// remains possible for a group-granted bot, and shows up as an unhealthy
// status rather than as a silent failure to post.
func (c *Client) UserPermissionOn(ctx context.Context, project, repo, username string) (UserPermission, error) {
	if repo != "" {
		perm, err := c.userPermissionAt(ctx, targetPath(project, repo), username)
		if err != nil || perm != "" {
			return perm, err
		}
		// Nothing on the repository itself: the project may still carry it.
	}
	return c.userPermissionAt(ctx, targetPath(project, ""), username)
}

// userPermissionAt reads one permission listing, following its pages.
//
// `filter` is a SUBSTRING match over users, so the wanted row need not be
// first and need not even be on the first page: a bot sharing a prefix with
// enough other accounts pushes its own row past the limit. Paging until the
// match is found, or until Bitbucket says the page is the last one, is what
// keeps that from reading as "no permission".
func (c *Client) userPermissionAt(ctx context.Context, path, username string) (UserPermission, error) {
	start := 0
	// Bounded: a listing that never sets isLastPage and never advances must
	// not spin the review worker.
	for page := 0; page < 20; page++ {
		var out struct {
			Values []struct {
				User struct {
					Name string `json:"name"`
				} `json:"user"`
				Permission string `json:"permission"`
			} `json:"values"`
			IsLastPage    bool `json:"isLastPage"`
			NextPageStart int  `json:"nextPageStart"`
		}
		query := url.Values{"filter": {username}, "limit": {strconv.Itoa(pageLimit)}}
		if start > 0 {
			query.Set("start", strconv.Itoa(start))
		}
		if err := c.do(ctx, http.MethodGet, path+"/permissions/users", query, nil, &out); err != nil {
			return "", err
		}
		for _, v := range out.Values {
			if strings.EqualFold(v.User.Name, username) {
				return UserPermission(v.Permission), nil
			}
		}
		if out.IsLastPage || out.NextPageStart <= start || len(out.Values) == 0 {
			break
		}
		start = out.NextPageStart
	}
	// No row for this user is not an error: it is the answer, and it means
	// the bot has no permission of its own here.
	return "", nil
}

// GetProject reads a project, to prove it exists and is readable. The body
// is not decoded: the answer is the status alone.
func (c *Client) GetProject(ctx context.Context, project string) error {
	return c.do(ctx, http.MethodGet, apiBase+"/projects/"+project, nil, nil, nil)
}

// GetRepo reads one repository, to prove the same.
func (c *Client) GetRepo(ctx context.Context, project, repo string) error {
	return c.do(ctx, http.MethodGet, apiBase+"/projects/"+project+"/repos/"+repo, nil, nil, nil)
}

// EditFile commits content as the whole new body of path on branch, the
// way Bitbucket's "Edit file" does, and returns the new commit's id.
// sourceCommitID is the commit content was derived from: Bitbucket refuses
// with 409 when the branch has moved past it, so nothing written meanwhile
// is overwritten. "" sends no sourceCommitId at all, which is how a new
// file is added. 401/403 is a token or account without write permission on
// that branch.
//
// The body is multipart, never JSON: the endpoint takes form fields only.
// content goes out byte for byte; review's outgoing wrapper, which rewrites
// comment text, leaves this method alone.
func (c *Client) EditFile(ctx context.Context, project, repo, branch, path, sourceCommitID, message string, content []byte) (string, error) {
	var body bytes.Buffer
	form := multipart.NewWriter(&body)
	fields := [][2]string{{"branch", branch}, {"message", message}}
	if sourceCommitID != "" {
		fields = append(fields, [2]string{"sourceCommitId", sourceCommitID})
	}
	for _, f := range fields {
		if err := form.WriteField(f[0], f[1]); err != nil {
			return "", err
		}
	}
	part, err := form.CreateFormFile("content", pathpkg.Base(path))
	if err != nil {
		return "", err
	}
	if _, err := part.Write(content); err != nil {
		return "", err
	}
	if err := form.Close(); err != nil {
		return "", err
	}
	apiPath := fmt.Sprintf("%s/projects/%s/repos/%s/browse/%s", apiBase, project, repo, path)
	req, err := http.NewRequestWithContext(ctx, http.MethodPut, c.url(apiPath, nil), &body)
	if err != nil {
		return "", err
	}
	req.Header.Set("Accept", "application/json")
	req.Header.Set("Content-Type", form.FormDataContentType())
	// Bitbucket's XSRF check refuses a multipart write without it.
	req.Header.Set("X-Atlassian-Token", "no-check")
	resp, err := c.send(req)
	if err != nil {
		return "", err
	}
	defer func() { _ = resp.Body.Close() }()
	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		return "", statusError(http.MethodPut, apiPath, resp)
	}
	var commit struct {
		ID string `json:"id"`
	}
	if err := json.NewDecoder(io.LimitReader(resp.Body, 1<<20)).Decode(&commit); err != nil {
		return "", fmt.Errorf("decode PUT %s: %w", apiPath, err)
	}
	if commit.ID == "" {
		return "", fmt.Errorf("PUT %s: no commit id in the answer", apiPath)
	}
	c.log.InfoContext(ctx, fmt.Sprintf("Committed %s on %s/%s branch %s", path, project, repo, branch))
	return commit.ID, nil
}

// --- security scan ---------------------------------------------------------
//
// Shapes below are from the DC REST docs, unverified against a 10.2
// instance: the archived=ALL filter and the archived field, paging of
// /files, a branch's startPoint as a bare commit SHA, a browse PUT without
// sourceCommitId adding a file, and the default-reviewers plugin's path,
// query and plain-array answer. The tests in scan_test.go pin these.

// Repo is a repository as the project listing and the repo endpoint return it.
type Repo struct {
	ID       int
	Slug     string
	Project  string
	Archived bool
}

// repoJSON is Repo on the wire.
type repoJSON struct {
	ID      int    `json:"id"`
	Slug    string `json:"slug"`
	Project struct {
		Key string `json:"key"`
	} `json:"project"`
	Archived bool `json:"archived"`
}

func (r repoJSON) repo() Repo {
	return Repo{ID: r.ID, Slug: r.Slug, Project: r.Project.Key, Archived: r.Archived}
}

// ListProjectRepos is every repository in the project, archived ones
// included and flagged.
func (c *Client) ListProjectRepos(ctx context.Context, project string) ([]Repo, error) {
	var out []Repo
	err := walkPages(ctx, c, targetPath(project, "")+"/repos", url.Values{"archived": {"ALL"}}, func(p pageOf[repoJSON]) bool {
		for _, r := range p.Values {
			out = append(out, r.repo())
		}
		return false
	})
	if err != nil {
		return nil, err
	}
	return out, nil
}

// RepoInfo reads one repository.
func (c *Client) RepoInfo(ctx context.Context, project, repo string) (Repo, error) {
	var r repoJSON
	if err := c.do(ctx, http.MethodGet, targetPath(project, repo), nil, nil, &r); err != nil {
		return Repo{}, err
	}
	return r.repo(), nil
}

// BranchHead is the commit branch points at. filterText is a substring
// match, so only a branch whose displayId equals branch counts; none is
// found=false with a nil error.
func (c *Client) BranchHead(ctx context.Context, project, repo, branch string) (commit string, found bool, err error) {
	type ref struct {
		DisplayID    string `json:"displayId"`
		LatestCommit string `json:"latestCommit"`
	}
	err = walkPages(ctx, c, targetPath(project, repo)+"/branches", url.Values{"filterText": {branch}}, func(p pageOf[ref]) bool {
		for _, r := range p.Values {
			if r.DisplayID == branch {
				commit, found = r.LatestCommit, true
				return true
			}
		}
		return false
	})
	if err != nil {
		return "", false, err
	}
	return commit, found, nil
}

// ListFiles is every file path in the repository at commit at, all pages.
func (c *Client) ListFiles(ctx context.Context, project, repo, at string) ([]string, error) {
	var out []string
	err := walkPages(ctx, c, targetPath(project, repo)+"/files", url.Values{"at": {at}}, func(p pageOf[string]) bool {
		out = append(out, p.Values...)
		return false
	})
	if err != nil {
		return nil, err
	}
	return out, nil
}

// CreateBranch creates branch name at startPoint, a commit SHA.
func (c *Client) CreateBranch(ctx context.Context, project, repo, name, startPoint string) error {
	body := map[string]any{"name": name, "startPoint": startPoint}
	if err := c.do(ctx, http.MethodPost, targetPath(project, repo)+"/branches", nil, body, nil); err != nil {
		return err
	}
	c.log.InfoContext(ctx, fmt.Sprintf("Created branch %s on %s/%s at %s", name, project, repo, shortSHA(startPoint)))
	return nil
}

// DeleteBranch deletes branch name (branch-utils, not the core API).
func (c *Client) DeleteBranch(ctx context.Context, project, repo, name string) error {
	path := "/rest/branch-utils/1.0/projects/" + project + "/repos/" + repo + "/branches"
	body := map[string]any{"name": "refs/heads/" + name, "dryRun": false}
	if err := c.do(ctx, http.MethodDelete, path, nil, body, nil); err != nil {
		return err
	}
	c.log.InfoContext(ctx, fmt.Sprintf("Deleted branch %s on %s/%s", name, project, repo))
	return nil
}

// DefaultReviewers is the user names the repo's default-reviewer conditions
// add to a PR from fromBranch to toBranch within the repo (repoID on both
// sides). Inactive users are left out: Bitbucket refuses them as reviewers.
func (c *Client) DefaultReviewers(ctx context.Context, project, repo string, repoID int, fromBranch, toBranch string) ([]string, error) {
	path := "/rest/default-reviewers/1.0/projects/" + project + "/repos/" + repo + "/reviewers"
	id := strconv.Itoa(repoID)
	query := url.Values{
		"sourceRepoId": {id},
		"targetRepoId": {id},
		"sourceRefId":  {"refs/heads/" + fromBranch},
		"targetRefId":  {"refs/heads/" + toBranch},
	}
	var users []struct {
		Name   string `json:"name"`
		Active *bool  `json:"active"`
	}
	if err := c.do(ctx, http.MethodGet, path, query, nil, &users); err != nil {
		return nil, err
	}
	var out []string
	for _, u := range users {
		if u.Name == "" || (u.Active != nil && !*u.Active) {
			continue
		}
		out = append(out, u.Name)
	}
	return out, nil
}

// NewPR is a pull request to open between two branches of one repository.
type NewPR struct {
	Title, Description, FromBranch, ToBranch string
	// Reviewers are user names; none sends no reviewers key.
	Reviewers []string
}

// CreatePR opens pr and returns its id.
func (c *Client) CreatePR(ctx context.Context, project, repo string, pr NewPR) (int, error) {
	type repoRef struct {
		Slug    string `json:"slug"`
		Project struct {
			Key string `json:"key"`
		} `json:"project"`
	}
	type ref struct {
		ID         string  `json:"id"`
		Repository repoRef `json:"repository"`
	}
	type reviewer struct {
		User struct {
			Name string `json:"name"`
		} `json:"user"`
	}
	var target repoRef
	target.Slug = repo
	target.Project.Key = project
	body := struct {
		Title       string     `json:"title"`
		Description string     `json:"description"`
		FromRef     ref        `json:"fromRef"`
		ToRef       ref        `json:"toRef"`
		Reviewers   []reviewer `json:"reviewers,omitempty"`
	}{
		Title:       pr.Title,
		Description: pr.Description,
		FromRef:     ref{ID: "refs/heads/" + pr.FromBranch, Repository: target},
		ToRef:       ref{ID: "refs/heads/" + pr.ToBranch, Repository: target},
	}
	for _, name := range pr.Reviewers {
		var r reviewer
		r.User.Name = name
		body.Reviewers = append(body.Reviewers, r)
	}
	var created struct {
		ID int `json:"id"`
	}
	if err := c.do(ctx, http.MethodPost, targetPath(project, repo)+"/pull-requests", nil, body, &created); err != nil {
		return 0, err
	}
	if created.ID == 0 {
		return 0, fmt.Errorf("POST %s/pull-requests: no PR id in the answer", targetPath(project, repo))
	}
	c.log.InfoContext(ctx, fmt.Sprintf("Opened PR %d on %s/%s from %s", created.ID, project, repo, pr.FromBranch))
	return created.ID, nil
}

// PRState is the PR's state: OPEN, DECLINED or MERGED.
func (c *Client) PRState(ctx context.Context, project, repo string, prID int) (string, error) {
	var pr struct {
		State string `json:"state"`
	}
	if err := c.do(ctx, http.MethodGet, prPath(project, repo, prID), nil, nil, &pr); err != nil {
		return "", err
	}
	return pr.State, nil
}

// PRByBranch is the newest PR, in any state, whose source is branch in this
// repo; none is found=false with a nil error.
func (c *Client) PRByBranch(ctx context.Context, project, repo, branch string) (prID int, state string, found bool, err error) {
	query := url.Values{
		"at":        {"refs/heads/" + branch},
		"direction": {"OUTGOING"},
		"state":     {"ALL"},
		"limit":     {"1"},
	}
	var p pageOf[struct {
		ID    int    `json:"id"`
		State string `json:"state"`
	}]
	if err := c.do(ctx, http.MethodGet, targetPath(project, repo)+"/pull-requests", query, nil, &p); err != nil {
		return 0, "", false, err
	}
	if len(p.Values) == 0 {
		return 0, "", false, nil
	}
	return p.Values[0].ID, p.Values[0].State, true, nil
}
