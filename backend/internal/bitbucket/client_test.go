package bitbucket

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"net/http"
	"net/http/httptest"
	"net/url"
	"reflect"
	"strconv"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/trick77/noergler/internal/config"
	"github.com/trick77/noergler/internal/httpstats"
)

// recorded is one request the fake server saw.
type recorded struct {
	Method string
	Path   string
	Query  url.Values
	Header http.Header
	Body   map[string]any
}

// fake is a Bitbucket stand-in: one handler, every request recorded.
type fake struct {
	t       *testing.T
	srv     *httptest.Server
	seen    []recorded
	handler func(w http.ResponseWriter, r *http.Request)
}

func newFake(t *testing.T, handler func(w http.ResponseWriter, r *http.Request)) (*fake, *Client) {
	t.Helper()
	f := &fake{t: t, handler: handler}
	f.srv = httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		rec := recorded{Method: r.Method, Path: r.URL.Path, Query: r.URL.Query(), Header: r.Header.Clone()}
		if raw, _ := io.ReadAll(r.Body); len(raw) > 0 {
			_ = json.Unmarshal(raw, &rec.Body)
		}
		f.seen = append(f.seen, rec)
		f.handler(w, r)
	}))
	t.Cleanup(f.srv.Close)

	c, err := New(config.Bitbucket{
		BaseURL:      f.srv.URL,
		Token:        "test-token",
		Username:     "bot-user",
		MaxDiffBytes: 10 * 1024 * 1024,
		MaxFileBytes: 1024 * 1024,
	}, slog.New(slog.DiscardHandler))
	if err != nil {
		t.Fatal(err)
	}
	return f, c
}

func (f *fake) calls() int { return len(f.seen) }

func (f *fake) last() recorded {
	f.t.Helper()
	if len(f.seen) == 0 {
		f.t.Fatal("no request recorded")
	}
	return f.seen[len(f.seen)-1]
}

// text replies 200 with a plain-text body.
func text(body string) func(http.ResponseWriter, *http.Request) {
	return func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Type", "text/plain")
		_, _ = io.WriteString(w, body)
	}
}

// jsonReply replies with status and a JSON body.
func jsonReply(status int, body string) func(http.ResponseWriter, *http.Request) {
	return func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(status)
		_, _ = io.WriteString(w, body)
	}
}

// replies serves one canned response per call, in order, and repeats the last
// one after that. For the endpoints this client reads more than once in a
// single operation.
func replies(bodies ...string) func(http.ResponseWriter, *http.Request) {
	var n int
	return func(w http.ResponseWriter, _ *http.Request) {
		body := bodies[len(bodies)-1]
		if n < len(bodies) {
			body = bodies[n]
		}
		n++
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusOK)
		_, _ = io.WriteString(w, body)
	}
}

// --- connectivity ------------------------------------------------------------

func TestCheckConnectivity(t *testing.T) {
	_, c := newFake(t, jsonReply(200, `{"version":"8.19.2","displayName":"Bitbucket"}`))
	if err := c.CheckConnectivity(context.Background()); err != nil {
		t.Fatalf("CheckConnectivity: %v", err)
	}
}

func TestCheckConnectivityFailurePropagates(t *testing.T) {
	_, c := newFake(t, jsonReply(401, `{"errors":[{"message":"unauthorized"}]}`))
	err := c.CheckConnectivity(context.Background())
	if Status(err) != 401 {
		t.Fatalf("err = %v, want a 401 StatusError", err)
	}
}

// --- diffs -------------------------------------------------------------------

func TestFetchPRDiff(t *testing.T) {
	const diff = "diff --git a/file.py b/file.py\n+hello\n"
	f, c := newFake(t, text(diff))

	got, err := c.FetchPRDiff(context.Background(), "PROJ", "my-repo", 1, 0)
	if err != nil {
		t.Fatal(err)
	}
	if got != diff {
		t.Errorf("diff = %q, want %q", got, diff)
	}
	if want := "/rest/api/1.0/projects/PROJ/repos/my-repo/pull-requests/1/diff"; f.last().Path != want {
		t.Errorf("path = %q, want %q", f.last().Path, want)
	}
	if got := f.last().Header.Get("Accept"); got != "text/plain" {
		t.Errorf("Accept = %q, want text/plain", got)
	}
	if got := f.last().Header.Get("Authorization"); got != "Bearer test-token" {
		t.Errorf("Authorization = %q", got)
	}
}

// contextLines is omitted at 0, not sent as "0": Bitbucket treats the presence
// of the parameter as a request for context.
func TestFetchPRDiffOmitsContextLinesByDefault(t *testing.T) {
	f, c := newFake(t, text("d"))
	if _, err := c.FetchPRDiff(context.Background(), "PROJ", "my-repo", 1, 0); err != nil {
		t.Fatal(err)
	}
	if _, ok := f.last().Query["contextLines"]; ok {
		t.Errorf("contextLines present: %v", f.last().Query)
	}
}

func TestFetchPRDiffWithContextLines(t *testing.T) {
	f, c := newFake(t, text("d"))
	if _, err := c.FetchPRDiff(context.Background(), "PROJ", "my-repo", 1, 20); err != nil {
		t.Fatal(err)
	}
	if got := f.last().Query.Get("contextLines"); got != "20" {
		t.Errorf("contextLines = %q, want 20", got)
	}
}

// Only Bitbucket's own refusal reads as a resolved thread; any other 400 or
// status stays a failure.
func TestThreadResolved(t *testing.T) {
	refused := `{"errors":[{"message":"Reply cannot be made to resolved thread."}]}`
	for name, tc := range map[string]struct {
		err  error
		want bool
	}{
		"refused":   {&StatusError{Status: 400, Body: refused}, true},
		"other 400": {&StatusError{Status: 400, Body: `{"errors":[{"message":"bad"}]}`}, false},
		"not 400":   {&StatusError{Status: 409, Body: refused}, false},
		"plain":     {errors.New("boom"), false},
	} {
		if got := ThreadResolved(tc.err); got != tc.want {
			t.Errorf("%s: ThreadResolved = %v, want %v", name, got, tc.want)
		}
	}
}

// incr is a Bitbucket for FetchCommitDiff: the PR's commit list, the repo's
// merge commits in the range, and the PR diff. A nil route answers 200 empty.
type incr struct {
	prCommits, merges, diff func(http.ResponseWriter, *http.Request)
}

func (i incr) handler() func(http.ResponseWriter, *http.Request) {
	empty := jsonReply(200, `{"values":[],"isLastPage":true}`)
	pick := func(h func(http.ResponseWriter, *http.Request)) func(http.ResponseWriter, *http.Request) {
		if h == nil {
			return empty
		}
		return h
	}
	return func(w http.ResponseWriter, r *http.Request) {
		switch {
		case strings.HasSuffix(r.URL.Path, "/pull-requests/7/commits"):
			pick(i.prCommits)(w, r)
		case strings.HasSuffix(r.URL.Path, "/repos/my-repo/commits"):
			pick(i.merges)(w, r)
		default:
			pick(i.diff)(w, r)
		}
	}
}

const (
	oldHead = "abc1234567890abc1234567890abc1234567890a"
	newHead = "def4567890abcdef4567890abcdef4567890abcd"
)

var prCommits = jsonReply(200, `{"values":[{"id":"`+newHead+`"},{"id":"`+oldHead+`"}],"isLastPage":true}`)

// The push's diff comes from the PR diff endpoint as raw text. compare/diff
// answers text/plain with 406 whatever the history, which made every push
// in production a full review.
func TestFetchCommitDiffAsksThePRDiffForTheRange(t *testing.T) {
	f, c := newFake(t, incr{prCommits: prCommits, diff: text("push-diff")}.handler())
	got, err := c.FetchCommitDiff(context.Background(), "PROJ", "my-repo", 7, oldHead, newHead)
	if err != nil {
		t.Fatal(err)
	}
	if got != "push-diff" {
		t.Errorf("diff = %q", got)
	}
	last := f.last()
	if last.Path != "/rest/api/1.0/projects/PROJ/repos/my-repo/pull-requests/7/diff" {
		t.Errorf("path = %q", last.Path)
	}
	if last.Query.Get("sinceId") != oldHead || last.Query.Get("untilId") != newHead {
		t.Errorf("query = %v", last.Query)
	}
	if last.Header.Get("Accept") != "text/plain" {
		t.Errorf("Accept = %q", last.Header.Get("Accept"))
	}
	merges := f.seen[1]
	if merges.Query.Get("since") != oldHead || merges.Query.Get("until") != newHead || merges.Query.Get("merges") != "only" {
		t.Errorf("merge query = %v", merges.Query)
	}
}

// A last reviewed commit the PR no longer has means a rebase or force push:
// typed, so the reviewer falls back to a full review, and no diff fetched.
// Exact match: a prefix of an unrelated commit is not the commit.
func TestFetchCommitDiffRewrittenHistoryIsTyped(t *testing.T) {
	for name, from := range map[string]string{
		"gone":   "0ld0ld0ld0ld0ld0ld0ld0ld0ld0ld0ld0ld0ld0",
		"prefix": oldHead[:7],
	} {
		t.Run(name, func(t *testing.T) {
			f, c := newFake(t, incr{prCommits: prCommits, diff: text("push-diff")}.handler())
			_, err := c.FetchCommitDiff(context.Background(), "PROJ", "my-repo", 7, from, newHead)
			if !errors.Is(err, ErrIncrementalDiffUnavailable) {
				t.Fatalf("err = %v, want ErrIncrementalDiffUnavailable", err)
			}
			// The message carries the shortened SHA the operator sees in the log.
			if !strings.Contains(err.Error(), shortSHA(from)) {
				t.Errorf("err = %v, want the short SHA", err)
			}
			if f.calls() != 1 {
				t.Errorf("calls = %d, want only the commit list", f.calls())
			}
		})
	}
}

// A merge commit in the range brings the target branch's lines in: typed,
// full review, no diff fetched.
func TestFetchCommitDiffMergeInRangeIsTyped(t *testing.T) {
	f, c := newFake(t, incr{
		prCommits: prCommits,
		merges:    jsonReply(200, `{"values":[{"id":"feedface00000000"}],"isLastPage":false,"nextPageStart":1}`),
		diff:      text("push-diff"),
	}.handler())
	_, err := c.FetchCommitDiff(context.Background(), "PROJ", "my-repo", 7, oldHead, newHead)
	if !errors.Is(err, ErrIncrementalDiffUnavailable) {
		t.Fatalf("err = %v, want ErrIncrementalDiffUnavailable", err)
	}
	if !strings.Contains(err.Error(), "feedface00") {
		t.Errorf("err = %v, want the merge's short SHA", err)
	}
	if f.calls() != 2 {
		t.Errorf("calls = %d, want the commit list and one merge page", f.calls())
	}
}

// The last reviewed commit on a later page is still on the PR, and the scan
// stops at the page that has it.
func TestFetchCommitDiffFindsTheCommitOnALaterPage(t *testing.T) {
	pages := 0
	commits := func(w http.ResponseWriter, r *http.Request) {
		pages++
		switch r.URL.Query().Get("start") {
		case "0":
			jsonReply(200, `{"values":[{"id":"`+newHead+`"}],"isLastPage":false,"nextPageStart":100}`)(w, r)
		case "100":
			jsonReply(200, `{"values":[{"id":"`+oldHead+`"}],"isLastPage":false,"nextPageStart":200}`)(w, r)
		default:
			t.Errorf("page past the match fetched: start=%s", r.URL.Query().Get("start"))
			jsonReply(200, `{"values":[],"isLastPage":true}`)(w, r)
		}
	}
	_, c := newFake(t, incr{prCommits: commits, diff: text("push-diff")}.handler())
	if _, err := c.FetchCommitDiff(context.Background(), "PROJ", "my-repo", 7, oldHead, newHead); err != nil {
		t.Fatal(err)
	}
	if pages != 2 {
		t.Errorf("commit pages = %d, want 2", pages)
	}
}

// Any failing status stays a plain status error, not the typed fallback
// signal: a fault is not a rebase.
func TestFetchCommitDiffErrorsAreNotTyped(t *testing.T) {
	gone := jsonReply(404, `{"errors":[{"message":"gone"}]}`)
	for name, routes := range map[string]incr{
		"commit list": {prCommits: gone},
		"merges":      {prCommits: prCommits, merges: gone},
		"diff":        {prCommits: prCommits, diff: gone},
	} {
		t.Run(name, func(t *testing.T) {
			_, c := newFake(t, routes.handler())
			_, err := c.FetchCommitDiff(context.Background(), "PROJ", "my-repo", 7, oldHead, newHead)
			if errors.Is(err, ErrIncrementalDiffUnavailable) {
				t.Fatalf("404 reported as an incremental-diff failure: %v", err)
			}
			if Status(err) != 404 {
				t.Fatalf("err = %v, want a 404 StatusError", err)
			}
		})
	}
}

func TestFetchFileContent(t *testing.T) {
	f, c := newFake(t, text("print('hi')\n"))
	got, err := c.FetchFileContent(context.Background(), "PROJ", "my-repo", "abc", "src/main.py")
	if err != nil {
		t.Fatal(err)
	}
	if got != "print('hi')\n" {
		t.Errorf("content = %q", got)
	}
	if want := "/rest/api/1.0/projects/PROJ/repos/my-repo/raw/src/main.py"; f.last().Path != want {
		t.Errorf("path = %q, want %q", f.last().Path, want)
	}
	if got := f.last().Query.Get("at"); got != "abc" {
		t.Errorf("at = %q", got)
	}
	// Unlike the diff endpoints this one keeps the default JSON Accept.
	if got := f.last().Header.Get("Accept"); got != "application/json" {
		t.Errorf("Accept = %q, want application/json", got)
	}
}

// The path is escaped: interpolating it raw makes a space or '#' produce a
// broken URL, with '#' swallowing the rest as a fragment.
func TestFetchFileContentEscapesPath(t *testing.T) {
	f, c := newFake(t, text("x"))
	if _, err := c.FetchFileContent(context.Background(), "PROJ", "r", "abc", "src/my file#1.py"); err != nil {
		t.Fatal(err)
	}
	if want := "/rest/api/1.0/projects/PROJ/repos/r/raw/src/my file#1.py"; f.last().Path != want {
		t.Errorf("decoded path = %q, want %q", f.last().Path, want)
	}
}

// A screenshot comes back byte for byte: the text path's UTF-8 repair would
// turn every invalid byte of a PNG into U+FFFD.
func TestFetchFileBytesKeepsBinary(t *testing.T) {
	body := "\x89PNG\r\n\x1a\n\xff\xfe\x00"
	f, c := newFake(t, text(body))
	got, err := c.FetchFileBytes(context.Background(), "PROJ", "r", "abc", "t/a-snapshots/x.png")
	if err != nil {
		t.Fatal(err)
	}
	if string(got) != body {
		t.Errorf("bytes = %q, want %q", got, body)
	}
	if want := "/rest/api/1.0/projects/PROJ/repos/r/raw/t/a-snapshots/x.png"; f.last().Path != want {
		t.Errorf("path = %q, want %q", f.last().Path, want)
	}
}

// --- byte caps ---------------------------------------------------------------

// The default: no cap, so a diff far past the old 10 MiB limit comes back
// whole. This is the case a real PR hits - its size is dominated by fixtures
// IsReviewable discards, so refusing it costs a review and saves nothing.
func TestDiffUnlimitedByDefault(t *testing.T) {
	big := strings.Repeat("x", 12*1024*1024)
	_, c := newFake(t, text(big))
	c.maxDiffBytes = 0

	got, err := c.FetchPRDiff(context.Background(), "PROJ", "my-repo", 1, 0)
	if err != nil {
		t.Fatalf("FetchPRDiff: %v", err)
	}
	if len(got) != len(big) {
		t.Errorf("got %d bytes, want the whole %d", len(got), len(big))
	}
}

// Unlimited must bypass the Content-Length check too, not just the read: that
// branch returns before a single byte is read and would refuse on the header
// alone.
func TestDiffUnlimitedIgnoresContentLength(t *testing.T) {
	_, c := newFake(t, text(strings.Repeat("x", 5000)))
	c.maxDiffBytes = 0

	got, err := c.FetchPRDiff(context.Background(), "PROJ", "my-repo", 1, 0)
	if err != nil {
		t.Fatalf("FetchPRDiff: %v", err)
	}
	if len(got) != 5000 {
		t.Errorf("got %d bytes, want 5000", len(got))
	}
}

// A negative cap cannot reach the config, but the bypass is <= 0 so the
// function is total: no panic, no overflow on max*drainCeilingFactor.
func TestDiffNegativeCapIsUnlimited(t *testing.T) {
	_, c := newFake(t, text(strings.Repeat("x", 1000)))
	c.maxDiffBytes = -1

	if _, err := c.FetchPRDiff(context.Background(), "PROJ", "my-repo", 1, 0); err != nil {
		t.Fatalf("FetchPRDiff: %v", err)
	}
}

// Unlimited still returns valid UTF-8: the capped path sanitises, and a body
// that skips it must not start leaking raw bytes into the prompt.
func TestDiffUnlimitedStillSanitisesUTF8(t *testing.T) {
	_, c := newFake(t, text("a\xffb"))
	c.maxDiffBytes = 0

	got, err := c.FetchPRDiff(context.Background(), "PROJ", "my-repo", 1, 0)
	if err != nil {
		t.Fatalf("FetchPRDiff: %v", err)
	}
	if got != "a�b" {
		t.Errorf("got %q, want the invalid byte replaced", got)
	}
}

// A non-2xx still wins when uncapped: the early return must not skip the
// status check above it and report an error page as a diff.
func TestDiffUnlimitedStillFailsOnNon2xx(t *testing.T) {
	_, c := newFake(t, func(w http.ResponseWriter, _ *http.Request) {
		w.WriteHeader(http.StatusInternalServerError)
		_, _ = io.WriteString(w, strings.Repeat("e", 5000))
	})
	c.maxDiffBytes = 0

	if _, err := c.FetchPRDiff(context.Background(), "PROJ", "my-repo", 1, 0); err == nil {
		t.Fatal("want an error for a 500")
	}
}

// A declared Content-Length over the cap fails before the body is read, and
// reports the size the server promised.
func TestDiffOverCapByContentLength(t *testing.T) {
	_, c := newFake(t, text(strings.Repeat("x", 100)))
	c.maxDiffBytes = 10

	_, err := c.FetchPRDiff(context.Background(), "PROJ", "my-repo", 1, 0)
	var tooLarge *ContentTooLarge
	if !errors.As(err, &tooLarge) {
		t.Fatalf("err = %v, want ContentTooLarge", err)
	}
	if tooLarge.Size == nil || *tooLarge.Size != 100 {
		t.Errorf("Size = %v, want 100", tooLarge.Size)
	}
	if tooLarge.What != "PROJ/my-repo#1 diff" {
		t.Errorf("What = %q", tooLarge.What)
	}
}

// Without a declared length the cap trips mid-stream, and the rest of the body
// is drained so the size is still reported.
func TestDiffOverCapWhileStreaming(t *testing.T) {
	_, c := newFake(t, func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Type", "text/plain")
		w.(http.Flusher).Flush() // chunked: no Content-Length
		for i := 0; i < 5; i++ {
			_, _ = io.WriteString(w, "xxxx")
			w.(http.Flusher).Flush()
		}
	})
	c.maxDiffBytes = 10

	_, err := c.FetchPRDiff(context.Background(), "PROJ", "my-repo", 1, 0)
	var tooLarge *ContentTooLarge
	if !errors.As(err, &tooLarge) {
		t.Fatalf("err = %v, want ContentTooLarge", err)
	}
	if tooLarge.Size == nil || *tooLarge.Size != 20 {
		t.Errorf("Size = %v, want the drained total 20", tooLarge.Size)
	}
	if tooLarge.Truncated {
		t.Error("Truncated = true, want false: the body ended well before the ceiling")
	}
	if len(tooLarge.Head) != 10 {
		t.Errorf("len(Head) = %d, want the first 10 bytes", len(tooLarge.Head))
	}
}

// Exactly at the cap is allowed: the comparison is strictly greater than.
func TestDiffExactlyAtCapPasses(t *testing.T) {
	_, c := newFake(t, text(strings.Repeat("x", 10)))
	c.maxDiffBytes = 10

	got, err := c.FetchPRDiff(context.Background(), "PROJ", "my-repo", 1, 0)
	if err != nil {
		t.Fatalf("a body of exactly the cap was rejected: %v", err)
	}
	if got != strings.Repeat("x", 10) {
		t.Errorf("body = %q", got)
	}
}

// The file cap is separate from the diff cap and names the bare path.
func TestFileOverCapNamesThePath(t *testing.T) {
	_, c := newFake(t, text(strings.Repeat("y", 11)))
	c.maxFileBytes = 10

	_, err := c.FetchFileContent(context.Background(), "PROJ", "my-repo", "abc", "big.bin")
	var tooLarge *ContentTooLarge
	if !errors.As(err, &tooLarge) {
		t.Fatalf("err = %v, want ContentTooLarge", err)
	}
	if tooLarge.What != "big.bin" {
		t.Errorf("What = %q, want big.bin", tooLarge.What)
	}
}

// An error status wins over the cap: a huge error page is a failed request,
// not an oversized diff.
func TestErrorStatusWinsOverCap(t *testing.T) {
	_, c := newFake(t, jsonReply(500, strings.Repeat("e", 100)))
	c.maxDiffBytes = 10

	_, err := c.FetchPRDiff(context.Background(), "PROJ", "my-repo", 1, 0)
	var tooLarge *ContentTooLarge
	if errors.As(err, &tooLarge) {
		t.Fatalf("reported as ContentTooLarge, want the status error: %v", err)
	}
	if Status(err) != 500 {
		t.Fatalf("err = %v, want a 500 StatusError", err)
	}
}

// Invalid UTF-8 is replaced, not passed through: the text goes into a prompt
// and a JSON payload later.
func TestInvalidUTF8IsReplaced(t *testing.T) {
	_, c := newFake(t, func(w http.ResponseWriter, _ *http.Request) {
		_, _ = w.Write([]byte{'o', 'k', 0xff, 0xfe})
	})
	got, err := c.FetchPRDiff(context.Background(), "PROJ", "r", 1, 0)
	if err != nil {
		t.Fatal(err)
	}
	if !strings.HasPrefix(got, "ok") || strings.ContainsRune(got, 0xff) {
		t.Errorf("body = %q, want the invalid bytes replaced", got)
	}
}

// --- comments ----------------------------------------------------------------

func TestPostInlineCommentAnchor(t *testing.T) {
	f, c := newFake(t, jsonReply(201, `{"id":7}`))
	id, err := c.PostInlineComment(context.Background(), "PROJ", "my-repo", 1, "src/main.py", 10, Range{}, "**Issue:** Bug here")
	if err != nil {
		t.Fatal(err)
	}
	if id != 7 {
		t.Errorf("id = %d, want 7", id)
	}
	anchor, _ := f.last().Body["anchor"].(map[string]any)
	if anchor["path"] != "src/main.py" || anchor["fileType"] != "TO" || anchor["lineType"] != "ADDED" {
		t.Errorf("anchor = %v", anchor)
	}
	if anchor["line"] != float64(10) {
		t.Errorf("line = %v, want 10", anchor["line"])
	}
	if f.last().Body["text"] != "**Issue:** Bug here" {
		t.Errorf("text = %v; the client must post the body verbatim", f.last().Body["text"])
	}
}

// A blocking rule's task: the same anchor and ADDED-then-CONTEXT retry,
// posted to blocker-comments (the 7.6 reference's "Blocker file line
// comment"), which makes it a task without a severity field.
func TestPostInlineTaskGoesToBlockerComments(t *testing.T) {
	var n int
	f, c := newFake(t, func(w http.ResponseWriter, _ *http.Request) {
		n++
		if n == 1 {
			jsonReply(400, `{"errors":[{"message":"invalid line"}]}`)(w, nil)
			return
		}
		jsonReply(201, `{"id":11}`)(w, nil)
	})
	id, err := c.PostInlineTask(context.Background(), "PROJ", "my-repo", 1, "src/main.py", 10, Range{}, "**Issue:** SQL")
	if err != nil || id != 11 {
		t.Fatalf("id = %d, err = %v", id, err)
	}
	if want := "/rest/api/1.0/projects/PROJ/repos/my-repo/pull-requests/1/blocker-comments"; f.last().Path != want {
		t.Errorf("path = %s, want %s", f.last().Path, want)
	}
	anchor, _ := f.last().Body["anchor"].(map[string]any)
	if anchor["path"] != "src/main.py" || anchor["line"] != float64(10) || anchor["fileType"] != "TO" || anchor["lineType"] != "CONTEXT" {
		t.Errorf("anchor = %v", anchor)
	}
	if f.last().Body["text"] != "**Issue:** SQL" {
		t.Errorf("text = %v", f.last().Body["text"])
	}
}

// The path arrives as the repo path (the diff parser and the validator have
// already resolved any a/ or b/ prefix). Stripping again moved a comment on a
// real top-level b/ directory onto a different file.
func TestPostInlineCommentSendsThePathVerbatim(t *testing.T) {
	f, c := newFake(t, jsonReply(201, `{"id":1}`))
	if _, err := c.PostInlineComment(context.Background(), "PROJ", "r", 1, "b/main.go", 3, Range{}, "x"); err != nil {
		t.Fatal(err)
	}
	anchor, _ := f.last().Body["anchor"].(map[string]any)
	if anchor["path"] != "b/main.go" {
		t.Errorf("path = %v, want b/main.go", anchor["path"])
	}
}

// Bitbucket rejects an ADDED anchor on a context line; retry once as CONTEXT.
func TestPostInlineCommentFallsBackToContext(t *testing.T) {
	var n int
	f, c := newFake(t, func(w http.ResponseWriter, _ *http.Request) {
		n++
		if n == 1 {
			jsonReply(400, `{"errors":[{"message":"invalid line"}]}`)(w, nil)
			return
		}
		jsonReply(201, `{"id":9}`)(w, nil)
	})

	id, err := c.PostInlineComment(context.Background(), "PROJ", "r", 1, "src/main.py", 10, Range{}, "x")
	if err != nil {
		t.Fatal(err)
	}
	if id != 9 {
		t.Errorf("id = %d, want 9", id)
	}
	if f.calls() != 2 {
		t.Fatalf("made %d requests, want 2", f.calls())
	}
	first, _ := f.seen[0].Body["anchor"].(map[string]any)
	second, _ := f.seen[1].Body["anchor"].(map[string]any)
	if first["lineType"] != "ADDED" || second["lineType"] != "CONTEXT" {
		t.Errorf("lineTypes = %v then %v", first["lineType"], second["lineType"])
	}
}

// Both anchors rejected: the error surfaces rather than being swallowed.
func TestPostInlineCommentBothAnchorsRejected(t *testing.T) {
	f, c := newFake(t, jsonReply(400, `{"errors":[{"message":"invalid line"}]}`))
	_, err := c.PostInlineComment(context.Background(), "PROJ", "r", 1, "src/main.py", 10, Range{}, "x")
	if Status(err) != 400 {
		t.Fatalf("err = %v, want a 400 StatusError", err)
	}
	if f.calls() != 2 {
		t.Errorf("made %d requests, want 2", f.calls())
	}
}

// Only a 400 retries: another status is a real failure and must not be retried.
func TestPostInlineCommentDoesNotRetryNon400(t *testing.T) {
	f, c := newFake(t, jsonReply(500, `boom`))
	_, err := c.PostInlineComment(context.Background(), "PROJ", "r", 1, "src/main.py", 10, Range{}, "x")
	if Status(err) != 500 {
		t.Fatalf("err = %v, want a 500 StatusError", err)
	}
	if f.calls() != 1 {
		t.Errorf("made %d requests, want 1: a 500 must not retry", f.calls())
	}
}

// rangeReply is a 201 echoing the range, as Bitbucket DC 10.2 answered it.
const rangeReply = `{"id":21,"anchor":{"path":"gradlew","line":18,"multilineMarker":{"startLine":12,"startLineType":"ADDED"},"multilineSpan":{"dstSpanStart":12,"dstSpanEnd":18}}}`

// The range body measured on 10.2: anchor.line is the last line, the first
// one sits in multilineMarker, and multilineSpan is required beside it.
func TestPostInlineCommentRangeAnchor(t *testing.T) {
	f, c := newFake(t, jsonReply(201, rangeReply))
	id, err := c.PostInlineComment(context.Background(), "PROJ", "r", 1, "gradlew", 12, Range{End: 18, StartAdded: true, EndAdded: true}, "x")
	if err != nil || id != 21 {
		t.Fatalf("id = %d, err = %v", id, err)
	}
	anchor, _ := f.last().Body["anchor"].(map[string]any)
	if anchor["path"] != "gradlew" || anchor["line"] != float64(18) || anchor["fileType"] != "TO" || anchor["lineType"] != "ADDED" {
		t.Errorf("anchor = %v", anchor)
	}
	marker, _ := anchor["multilineMarker"].(map[string]any)
	if marker["startLine"] != float64(12) || marker["startLineType"] != "ADDED" {
		t.Errorf("multilineMarker = %v", marker)
	}
	span, _ := anchor["multilineSpan"].(map[string]any)
	if span["dstSpanStart"] != float64(12) || span["dstSpanEnd"] != float64(18) {
		t.Errorf("multilineSpan = %v", span)
	}
}

// rangeTypes is the (startLineType, lineType) pair of one recorded post.
func rangeTypes(r recorded) [2]any {
	anchor, _ := r.Body["anchor"].(map[string]any)
	marker, _ := anchor["multilineMarker"].(map[string]any)
	return [2]any{marker["startLineType"], anchor["lineType"]}
}

// Each end carries its own line type: a range from a context line to an
// added one is CONTEXT then ADDED, never one type for both.
func TestPostInlineCommentRangeMixedLineTypes(t *testing.T) {
	f, c := newFake(t, jsonReply(201, rangeReply))
	if _, err := c.PostInlineComment(context.Background(), "PROJ", "r", 1, "gradlew", 12, Range{End: 18, EndAdded: true}, "x"); err != nil {
		t.Fatal(err)
	}
	if got, want := rangeTypes(f.last()), [2]any{"CONTEXT", "ADDED"}; got != want {
		t.Errorf("start, end types = %v, want %v", got, want)
	}
	f, c = newFake(t, jsonReply(201, rangeReply))
	if _, err := c.PostInlineComment(context.Background(), "PROJ", "r", 1, "gradlew", 12, Range{End: 18, StartAdded: true}, "x"); err != nil {
		t.Fatal(err)
	}
	if got, want := rangeTypes(f.last()), [2]any{"ADDED", "CONTEXT"}; got != want {
		t.Errorf("start, end types = %v, want %v", got, want)
	}
}

// Refused with its own types: one retry as CONTEXT on both ends.
func TestPostInlineTaskRangeFallsBackToContext(t *testing.T) {
	var n int
	f, c := newFake(t, func(w http.ResponseWriter, _ *http.Request) {
		n++
		if n == 1 {
			jsonReply(400, `{"errors":[{"message":"invalid line"}]}`)(w, nil)
			return
		}
		jsonReply(201, rangeReply)(w, nil)
	})
	id, err := c.PostInlineTask(context.Background(), "PROJ", "r", 1, "gradlew", 12, Range{End: 18, StartAdded: true, EndAdded: true}, "x")
	if err != nil || id != 21 {
		t.Fatalf("id = %d, err = %v", id, err)
	}
	if f.calls() != 2 {
		t.Fatalf("made %d requests, want 2", f.calls())
	}
	if first, second := rangeTypes(f.seen[0]), rangeTypes(f.seen[1]); first != [2]any{"ADDED", "ADDED"} || second != [2]any{"CONTEXT", "CONTEXT"} {
		t.Errorf("types = %v then %v", first, second)
	}
}

// Both range anchors refused: ErrRangeRejected, still carrying the 400, and
// no single-line post of its own.
func TestPostInlineCommentRangeRejected(t *testing.T) {
	f, c := newFake(t, jsonReply(400, `{"errors":[{"context":"multilineSpan","message":"A multiline comment requires a valid multilineSpan"}]}`))
	_, err := c.PostInlineComment(context.Background(), "PROJ", "r", 1, "gradlew", 12, Range{End: 18, EndAdded: true}, "x")
	if !errors.Is(err, ErrRangeRejected) || Status(err) != 400 {
		t.Fatalf("err = %v, want ErrRangeRejected wrapping a 400", err)
	}
	if f.calls() != 2 {
		t.Errorf("made %d requests, want 2", f.calls())
	}
}

// A range all on context lines is CONTEXT/CONTEXT already: a 400 has
// nothing left to retry.
func TestPostInlineCommentContextRangeDoesNotRetry(t *testing.T) {
	f, c := newFake(t, jsonReply(400, `{"errors":[{"message":"invalid line"}]}`))
	_, err := c.PostInlineComment(context.Background(), "PROJ", "r", 1, "gradlew", 12, Range{End: 18}, "x")
	if !errors.Is(err, ErrRangeRejected) {
		t.Fatalf("err = %v, want ErrRangeRejected", err)
	}
	if f.calls() != 1 {
		t.Errorf("made %d requests, want 1", f.calls())
	}
	if got := rangeTypes(f.last()); got != [2]any{"CONTEXT", "CONTEXT"} {
		t.Errorf("types = %v, want CONTEXT, CONTEXT", got)
	}
}

// A 201 without the marker: the comment exists on one line, the id comes
// back with ErrRangeIgnored.
func TestPostInlineCommentRangeIgnored(t *testing.T) {
	_, c := newFake(t, jsonReply(201, `{"id":22,"anchor":{"path":"gradlew","line":18}}`))
	id, err := c.PostInlineComment(context.Background(), "PROJ", "r", 1, "gradlew", 12, Range{End: 18, EndAdded: true}, "x")
	if !errors.Is(err, ErrRangeIgnored) || id != 22 {
		t.Fatalf("id = %d, err = %v, want 22 with ErrRangeIgnored", id, err)
	}
}

// A range comment read back: StartLine is multilineMarker.startLine, Line
// the last line; a single-line comment's StartLine is its Line.
func TestCommentAnchorStartLine(t *testing.T) {
	var c Comment
	if err := json.Unmarshal([]byte(rangeReply), &c); err != nil {
		t.Fatal(err)
	}
	if c.Anchor.Line != 18 || c.Anchor.StartLine() != 12 {
		t.Errorf("line %d, start %d, want 18 and 12", c.Anchor.Line, c.Anchor.StartLine())
	}
	one := CommentAnchor{Line: 7}
	if one.StartLine() != 7 {
		t.Errorf("single-line start = %d, want 7", one.StartLine())
	}
}

// End not past line is one line: today's payload, no range keys.
func TestPostInlineCommentSingleLinePayloadUnchanged(t *testing.T) {
	for _, end := range []int{0, 10, 9} {
		f, c := newFake(t, jsonReply(201, `{"id":7}`))
		if _, err := c.PostInlineComment(context.Background(), "PROJ", "r", 1, "src/main.py", 10, Range{End: end, StartAdded: true, EndAdded: true}, "x"); err != nil {
			t.Fatal(err)
		}
		anchor, _ := f.last().Body["anchor"].(map[string]any)
		want := map[string]any{"path": "src/main.py", "line": float64(10), "fileType": "TO", "lineType": "ADDED"}
		if !reflect.DeepEqual(anchor, want) {
			t.Errorf("end %d: anchor = %v, want %v", end, anchor, want)
		}
	}
}

func TestPostPRComment(t *testing.T) {
	f, c := newFake(t, jsonReply(201, `{"id":2,"version":3}`))
	id, version, err := c.PostPRComment(context.Background(), "PROJ", "r", 1, "Review summary")
	if err != nil {
		t.Fatal(err)
	}
	if id != 2 || version != 3 {
		t.Errorf("id, version = %d, %d, want 2, 3", id, version)
	}
	if f.last().Body["text"] != "Review summary" {
		t.Errorf("body = %v", f.last().Body)
	}
	if _, ok := f.last().Body["anchor"]; ok {
		t.Error("a summary comment must carry no anchor")
	}
}

// A fresh comment usually comes back without a version, which means 0.
func TestPostPRCommentVersionDefaultsToZero(t *testing.T) {
	_, c := newFake(t, jsonReply(201, `{"id":2}`))
	_, version, err := c.PostPRComment(context.Background(), "PROJ", "r", 1, "s")
	if err != nil {
		t.Fatal(err)
	}
	if version != 0 {
		t.Errorf("version = %d, want 0", version)
	}
}

func TestReplyToComment(t *testing.T) {
	f, c := newFake(t, jsonReply(201, `{"id":5}`))
	id, err := c.ReplyToComment(context.Background(), "PROJ", "r", 1, 42, "Feedback noted")
	if err != nil {
		t.Fatal(err)
	}
	if id != 5 {
		t.Errorf("id = %d, want 5: the reply's own id, for a reply under it", id)
	}
	parent, _ := f.last().Body["parent"].(map[string]any)
	if parent["id"] != float64(42) {
		t.Errorf("parent = %v, want id 42", parent)
	}
	if f.last().Body["text"] != "Feedback noted" {
		t.Errorf("text = %v", f.last().Body["text"])
	}
}

func TestFetchPRComment(t *testing.T) {
	_, c := newFake(t, jsonReply(200, `{"id":42,"version":7,"text":"### Review summary"}`))
	got, err := c.FetchPRComment(context.Background(), "PROJ", "r", 1, 42)
	if err != nil {
		t.Fatal(err)
	}
	if got.Version != 7 || got.Text != "### Review summary" || got.Anchor != nil {
		t.Errorf("comment = %+v", got)
	}
}

func TestFetchPRCommentReadsAuthorAndAnchor(t *testing.T) {
	_, c := newFake(t, jsonReply(200, `{"id":43,"version":0,"text":"why 3?",`+
		`"author":{"name":"pmuster","displayName":"Muster Peter (PMU)"},`+
		`"anchor":{"path":"src/a.go","line":12,"lineType":"ADDED","fileType":"TO"}}`))
	got, err := c.FetchPRComment(context.Background(), "PROJ", "r", 1, 43)
	if err != nil {
		t.Fatal(err)
	}
	if got.Author.Name != "pmuster" || got.Author.DisplayName != "Muster Peter (PMU)" {
		t.Errorf("author = %+v", got.Author)
	}
	if got.Anchor == nil || got.Anchor.Path != "src/a.go" || got.Anchor.Line != 12 || got.Anchor.FileType != "TO" {
		t.Errorf("anchor = %+v", got.Anchor)
	}
}

// The handoff counts a resolved thread as closed.
func TestFetchPRCommentReadsThreadResolved(t *testing.T) {
	_, c := newFake(t, jsonReply(200, `{"id":44,"version":2,"text":"x","threadResolved":true}`))
	got, err := c.FetchPRComment(context.Background(), "PROJ", "r", 1, 44)
	if err != nil {
		t.Fatal(err)
	}
	if !got.ThreadResolved {
		t.Errorf("threadResolved not read: %+v", got)
	}
}

// Apply on a suggestion leaves the comment's text and version alone; only
// properties.suggestionState says it happened.
func TestFetchPRCommentReadsSuggestionState(t *testing.T) {
	_, c := newFake(t, jsonReply(200, `{"id":45,"version":0,"text":"x",`+
		`"properties":{"repositoryId":1604,"suggestionState":"APPLIED","suggestionIndex":0}}`))
	got, err := c.FetchPRComment(context.Background(), "PROJ", "r", 1, 45)
	if err != nil {
		t.Fatal(err)
	}
	if !got.SuggestionApplied() {
		t.Errorf("suggestionState not read: %+v", got)
	}
	_, c = newFake(t, jsonReply(200, `{"id":46,"version":0,"text":"x",`+
		`"properties":{"repositoryId":1604,"suggestionState":"UNAPPLIED"}}`))
	if got, err = c.FetchPRComment(context.Background(), "PROJ", "r", 1, 46); err != nil {
		t.Fatal(err)
	}
	if got.SuggestionApplied() {
		t.Errorf("UNAPPLIED read as applied: %+v", got)
	}
}

func TestCommentURL(t *testing.T) {
	_, c := newFake(t, jsonReply(200, `{}`))
	got := c.CommentURL("PROJ", "my-repo", 7, 501)
	if !strings.HasSuffix(got, "/projects/PROJ/repos/my-repo/pull-requests/7/overview?commentId=501") ||
		strings.Contains(got, "/rest/") || strings.Contains(got, "//projects") {
		t.Errorf("CommentURL = %q", got)
	}
	if got := c.CommentURL("PROJ", "a b", 7, 501); !strings.Contains(got, "/repos/a%20b/pull-requests/") {
		t.Errorf("slug not escaped: %q", got)
	}
}

func TestUpdatePRComment(t *testing.T) {
	f, c := newFake(t, jsonReply(200, `{"id":42,"version":4}`))
	version, err := c.UpdatePRComment(context.Background(), "PROJ", "r", 1, 42, 3, "new text")
	if err != nil {
		t.Fatal(err)
	}
	if version != 4 {
		t.Errorf("version = %d, want the new version 4", version)
	}
	if f.last().Body["version"] != float64(3) {
		t.Errorf("sent version = %v, want the held version 3", f.last().Body["version"])
	}
	if f.last().Method != http.MethodPut {
		t.Errorf("method = %s, want PUT", f.last().Method)
	}
}

// A concurrent edit is not an error the caller should retry: it posts fresh.
func TestUpdatePRComment409IsTyped(t *testing.T) {
	_, c := newFake(t, jsonReply(409, `{"errors":[{"message":"version conflict"}]}`))
	_, err := c.UpdatePRComment(context.Background(), "PROJ", "r", 1, 42, 3, "t")
	if !errors.Is(err, ErrVersionConflict) {
		t.Fatalf("err = %v, want ErrVersionConflict", err)
	}
}

// sequence serves one status and body per call, in order.
func sequence(t *testing.T, steps ...[2]string) func(http.ResponseWriter, *http.Request) {
	var n int
	return func(w http.ResponseWriter, _ *http.Request) {
		if n >= len(steps) {
			t.Errorf("unexpected call %d", n+1)
			w.WriteHeader(http.StatusInternalServerError)
			return
		}
		status, _ := strconv.Atoi(steps[n][0])
		n++
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(status)
		_, _ = io.WriteString(w, steps[n-1][1])
	}
}

// The UI's Resolve: PUT the root comment with its fresh version and
// threadResolved, never the text.
func TestResolveCommentThread(t *testing.T) {
	f, c := newFake(t, sequence(t,
		[2]string{"200", `{"id":42,"version":3,"text":"**Issue:** x"}`},
		[2]string{"200", `{"id":42,"version":4}`},
	))
	if err := c.ResolveCommentThread(context.Background(), "PROJ", "r", 1, 42); err != nil {
		t.Fatal(err)
	}
	if f.calls() != 2 || f.seen[0].Method != http.MethodGet {
		t.Fatalf("calls = %+v, want GET then PUT", f.seen)
	}
	put := f.last()
	if put.Method != http.MethodPut || put.Path != "/rest/api/1.0/projects/PROJ/repos/r/pull-requests/1/comments/42" {
		t.Errorf("put = %s %s", put.Method, put.Path)
	}
	if put.Body["version"] != float64(3) || put.Body["threadResolved"] != true {
		t.Errorf("body = %v, want version 3 and threadResolved", put.Body)
	}
	if _, ok := put.Body["text"]; ok {
		t.Errorf("body = %v: resolving must not rewrite the text", put.Body)
	}
}

// A reply landing between the read and the PUT bumps the version: read it
// again and retry once.
func TestResolveCommentThreadRetriesOneConflict(t *testing.T) {
	f, c := newFake(t, sequence(t,
		[2]string{"200", `{"id":42,"version":3}`},
		[2]string{"409", `{"errors":[{"message":"version conflict"}]}`},
		[2]string{"200", `{"id":42,"version":5}`},
		[2]string{"200", `{"id":42,"version":6}`},
	))
	if err := c.ResolveCommentThread(context.Background(), "PROJ", "r", 1, 42); err != nil {
		t.Fatal(err)
	}
	if f.calls() != 4 || f.last().Body["version"] != float64(5) {
		t.Errorf("calls = %d, last body = %v, want the re-read version 5", f.calls(), f.last().Body)
	}
}

func TestResolveCommentThreadGivesUpAfterTwoConflicts(t *testing.T) {
	conflict := [2]string{"409", `{"errors":[{"message":"version conflict"}]}`}
	read := [2]string{"200", `{"id":42,"version":3}`}
	_, c := newFake(t, sequence(t, read, conflict, read, conflict))
	if err := c.ResolveCommentThread(context.Background(), "PROJ", "r", 1, 42); Status(err) != http.StatusConflict {
		t.Errorf("err = %v, want the second 409", err)
	}
}

func TestResolveCommentThreadReportsAMissingComment(t *testing.T) {
	f, c := newFake(t, sequence(t, [2]string{"404", `{"errors":[{"message":"no such comment"}]}`}))
	if err := c.ResolveCommentThread(context.Background(), "PROJ", "r", 1, 42); Status(err) != http.StatusNotFound {
		t.Errorf("err = %v, want 404", err)
	}
	if f.calls() != 1 {
		t.Errorf("calls = %d, want no PUT after a failed read", f.calls())
	}
}

// A task is a comment with severity BLOCKER (Bitbucket DC 7.2+ REST docs).
func TestPostPRTask(t *testing.T) {
	f, c := newFake(t, sequence(t, [2]string{"201", `{"id":7,"version":0,"severity":"BLOCKER","state":"OPEN"}`}))
	id, err := c.PostPRTask(context.Background(), "PROJ", "r", 1, "fix it")
	if err != nil || id != 7 {
		t.Fatalf("id = %d, err = %v", id, err)
	}
	post := f.last()
	if post.Method != http.MethodPost || post.Path != "/rest/api/1.0/projects/PROJ/repos/r/pull-requests/1/comments" ||
		post.Body["severity"] != "BLOCKER" || post.Body["text"] != "fix it" {
		t.Errorf("post = %s %s %v", post.Method, post.Path, post.Body)
	}
}

// Resolving a task sets state RESOLVED at the version just read, text left
// alone; one 409 is retried.
func TestResolveTask(t *testing.T) {
	f, c := newFake(t, sequence(t,
		[2]string{"200", `{"id":7,"version":2,"state":"OPEN"}`},
		[2]string{"409", `{"errors":[{"message":"version conflict"}]}`},
		[2]string{"200", `{"id":7,"version":3,"state":"OPEN"}`},
		[2]string{"200", `{"id":7,"version":4,"state":"RESOLVED"}`},
	))
	if err := c.ResolveTask(context.Background(), "PROJ", "r", 1, 7); err != nil {
		t.Fatal(err)
	}
	put := f.last()
	if put.Method != http.MethodPut || put.Body["state"] != "RESOLVED" || put.Body["version"] != float64(3) {
		t.Errorf("put = %s %v", put.Method, put.Body)
	}
	if _, ok := put.Body["text"]; ok {
		t.Errorf("body = %v: resolving must not rewrite the text", put.Body)
	}
}

func TestOpenTasks(t *testing.T) {
	f, c := newFake(t, sequence(t,
		[2]string{"200", `{"values":[{"id":7,"version":1,"text":"a","state":"OPEN","author":{"name":"noergler"}}],"isLastPage":false,"nextPageStart":1}`},
		[2]string{"200", `{"values":[{"id":9,"version":2,"text":"b","state":"OPEN"}],"isLastPage":true}`},
	))
	got, err := c.OpenTasks(context.Background(), "PROJ", "r", 1)
	if err != nil || len(got) != 2 || got[0].ID != 7 || got[0].Author.Name != "noergler" || got[1].Version != 2 {
		t.Fatalf("tasks = %+v, err = %v", got, err)
	}
	last := f.last()
	if last.Path != "/rest/api/1.0/projects/PROJ/repos/r/pull-requests/1/blocker-comments" ||
		last.Query.Get("state") != "OPEN" || last.Query.Get("start") != "1" {
		t.Errorf("request = %s ?%v", last.Path, last.Query)
	}
}

func TestFetchPRFileDiff(t *testing.T) {
	f, c := newFake(t, sequence(t, [2]string{"200", "diff --git src://lib/pom.xml dst://lib/pom.xml\n"}))
	if _, err := c.FetchPRFileDiff(context.Background(), "PROJ", "r", 1, "lib/pom.xml", "old/pom.xml"); err != nil {
		t.Fatal(err)
	}
	got := f.last()
	if got.Path != "/rest/api/1.0/projects/PROJ/repos/r/pull-requests/1/diff/lib/pom.xml" || got.Query.Get("srcPath") != "old/pom.xml" {
		t.Errorf("request = %s ?%v", got.Path, got.Query)
	}
}

func TestDefaultBranch(t *testing.T) {
	f, c := newFake(t, sequence(t, [2]string{"200", `{"id":"refs/heads/main","displayId":"main","type":"BRANCH"}`}))
	ref, err := c.DefaultBranch(context.Background(), "PROJ", "r")
	if err != nil || ref != "refs/heads/main" {
		t.Fatalf("ref = %q, err = %v", ref, err)
	}
	if got := f.last().Path; got != "/rest/api/1.0/projects/PROJ/repos/r/default-branch" {
		t.Errorf("path = %s", got)
	}
	_, c = newFake(t, sequence(t, [2]string{"200", `{}`}))
	if _, err := c.DefaultBranch(context.Background(), "PROJ", "r"); err == nil {
		t.Error("an answer without an id was taken")
	}
}

// --- paging ------------------------------------------------------------------

func TestPagedWalksEveryPage(t *testing.T) {
	f, c := newFake(t, func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Query().Get("start") {
		case "0":
			jsonReply(200, `{"values":[{"slug":"a"}],"isLastPage":false,"nextPageStart":100}`)(w, nil)
		default:
			jsonReply(200, `{"values":[{"slug":"b"}],"isLastPage":true}`)(w, nil)
		}
	})

	got, err := c.ListRepos(context.Background(), "PROJ")
	if err != nil {
		t.Fatal(err)
	}
	if len(got) != 2 || got[0]["slug"] != "a" || got[1]["slug"] != "b" {
		t.Fatalf("values = %v", got)
	}
	if f.calls() != 2 {
		t.Errorf("made %d requests, want 2", f.calls())
	}
	if got := f.seen[0].Query.Get("limit"); got != "100" {
		t.Errorf("limit = %q, want 100", got)
	}
	if got := f.seen[1].Query.Get("start"); got != "100" {
		t.Errorf("second start = %q, want 100", got)
	}
}

// A response without isLastPage is the last page: never loop on a silent server.
func TestPagedStopsWhenIsLastPageAbsent(t *testing.T) {
	f, c := newFake(t, jsonReply(200, `{"values":[{"slug":"a"}]}`))
	got, err := c.ListRepos(context.Background(), "PROJ")
	if err != nil {
		t.Fatal(err)
	}
	if len(got) != 1 || f.calls() != 1 {
		t.Errorf("got %d values in %d calls, want 1 in 1", len(got), f.calls())
	}
}

// A server echoing its offset must not spin the loop forever.
func TestPagedStopsWhenNextPageStartDoesNotAdvance(t *testing.T) {
	f, c := newFake(t, jsonReply(200, `{"values":[{"slug":"a"}],"isLastPage":false,"nextPageStart":0}`))
	got, err := c.ListRepos(context.Background(), "PROJ")
	if err != nil {
		t.Fatal(err)
	}
	if f.calls() != 1 {
		t.Errorf("made %d requests, want 1: a non-advancing offset must stop the walk", f.calls())
	}
	if len(got) != 1 {
		t.Errorf("values = %v", got)
	}
}

// Same guard for a missing nextPageStart with isLastPage false.
func TestPagedStopsWhenNextPageStartMissing(t *testing.T) {
	f, c := newFake(t, jsonReply(200, `{"values":[{"slug":"a"}],"isLastPage":false}`))
	if _, err := c.ListRepos(context.Background(), "PROJ"); err != nil {
		t.Fatal(err)
	}
	if f.calls() != 1 {
		t.Errorf("made %d requests, want 1", f.calls())
	}
}

// --- webhooks and permissions ------------------------------------------------

func TestListWebhooksProjectAndRepoPaths(t *testing.T) {
	f, c := newFake(t, jsonReply(200, `{"values":[],"isLastPage":true}`))

	if _, err := c.ListWebhooks(context.Background(), "PROJ", ""); err != nil {
		t.Fatal(err)
	}
	if want := "/rest/api/1.0/projects/PROJ/webhooks"; f.last().Path != want {
		t.Errorf("project path = %q, want %q", f.last().Path, want)
	}

	if _, err := c.ListWebhooks(context.Background(), "PROJ", "my-repo"); err != nil {
		t.Fatal(err)
	}
	if want := "/rest/api/1.0/projects/PROJ/repos/my-repo/webhooks"; f.last().Path != want {
		t.Errorf("repo path = %q, want %q", f.last().Path, want)
	}
}

func TestCreateWebhookBody(t *testing.T) {
	f, c := newFake(t, jsonReply(201, `{"id":11,"name":"noergler"}`))
	body := Webhook{
		Name:                    "noergler",
		URL:                     "https://noergler.example.com/webhook/platform",
		Active:                  true,
		Events:                  []string{"pr:opened", "pr:merged"},
		SSLVerificationRequired: true,
	}
	body.Configuration.Secret = "s3cret"

	got, err := c.CreateWebhook(context.Background(), "PROJ", "", body)
	if err != nil {
		t.Fatal(err)
	}
	if got.ID != 11 {
		t.Errorf("id = %d, want 11", got.ID)
	}
	sent := f.last().Body
	if sent["name"] != "noergler" || sent["active"] != true || sent["sslVerificationRequired"] != true {
		t.Errorf("body = %v", sent)
	}
	cfg, _ := sent["configuration"].(map[string]any)
	if cfg["secret"] != "s3cret" {
		t.Errorf("configuration = %v", cfg)
	}
	if events, _ := sent["events"].([]any); len(events) != 2 {
		t.Errorf("events = %v", sent["events"])
	}
}

func TestUpdateAndDeleteWebhook(t *testing.T) {
	f, c := newFake(t, jsonReply(200, `{"id":11}`))
	if _, err := c.UpdateWebhook(context.Background(), "PROJ", "r", 11, Webhook{Name: "noergler"}); err != nil {
		t.Fatal(err)
	}
	if f.last().Method != http.MethodPut || !strings.HasSuffix(f.last().Path, "/webhooks/11") {
		t.Errorf("%s %s", f.last().Method, f.last().Path)
	}

	if err := c.DeleteWebhook(context.Background(), "PROJ", "r", 11); err != nil {
		t.Fatal(err)
	}
	if f.last().Method != http.MethodDelete || !strings.HasSuffix(f.last().Path, "/webhooks/11") {
		t.Errorf("%s %s", f.last().Method, f.last().Path)
	}
}

// Bitbucket takes the grant as query parameters, not a JSON body.
func TestGrantUserPermissionUsesQueryParams(t *testing.T) {
	f, c := newFake(t, jsonReply(204, ``))
	if err := c.GrantUserPermission(context.Background(), "PROJ", "", "bot-user", "PROJECT_WRITE"); err != nil {
		t.Fatal(err)
	}
	if f.last().Method != http.MethodPut {
		t.Errorf("method = %s, want PUT", f.last().Method)
	}
	if want := "/rest/api/1.0/projects/PROJ/permissions/users"; f.last().Path != want {
		t.Errorf("path = %q, want %q", f.last().Path, want)
	}
	if f.last().Query.Get("name") != "bot-user" || f.last().Query.Get("permission") != "PROJECT_WRITE" {
		t.Errorf("query = %v", f.last().Query)
	}
	if f.last().Body != nil {
		t.Errorf("body = %v, want none", f.last().Body)
	}
}

// Bitbucket's `filter` is a substring match over users, so the response can
// carry several rows and the wanted one need not be first. Taking values[0]
// would read another user's permission as the bot's.
func TestUserPermissionOnMatchesTheUserExactly(t *testing.T) {
	body := `{"values":[
		{"user":{"name":"noergler-ci"},"permission":"REPO_ADMIN"},
		{"user":{"name":"NOERGLER"},"permission":"REPO_WRITE"}
	]}`
	f, c := newFake(t, jsonReply(200, body))

	got, err := c.UserPermissionOn(context.Background(), "PROJ", "r", "noergler")
	if err != nil {
		t.Fatal(err)
	}
	if got != "REPO_WRITE" {
		t.Errorf("permission = %q, want REPO_WRITE", got)
	}
	if want := "/rest/api/1.0/projects/PROJ/repos/r/permissions/users"; f.last().Path != want {
		t.Errorf("path = %q, want %q", f.last().Path, want)
	}
	if f.last().Query.Get("filter") != "noergler" {
		t.Errorf("query = %v", f.last().Query)
	}
}

// No row for the user is the answer, not a failure: the bot simply has no
// permission of its own there.
func TestUserPermissionOnAbsentUserIsEmpty(t *testing.T) {
	_, c := newFake(t, jsonReply(200, `{"values":[],"isLastPage":true}`))
	got, err := c.UserPermissionOn(context.Background(), "PROJ", "", "noergler")
	if err != nil {
		t.Fatal(err)
	}
	if got != "" {
		t.Errorf("permission = %q, want empty", got)
	}
}

// A repository's own listing carries only what was granted ON it. A bot with
// PROJECT_WRITE can comment on every repo under the project and appears in
// none of their listings, so checking the repo alone reports "cannot write"
// for a bot that can - and grant-bot grants PROJECT_WRITE for a whole-project
// target, which makes that the normal setup rather than a corner.
func TestUserPermissionOnFallsBackToTheProject(t *testing.T) {
	f, c := newFake(t, replies(
		`{"values":[],"isLastPage":true}`,
		`{"values":[{"user":{"name":"noergler"},"permission":"PROJECT_WRITE"}],"isLastPage":true}`,
	))

	got, err := c.UserPermissionOn(context.Background(), "PROJ", "my-repo", "noergler")
	if err != nil {
		t.Fatal(err)
	}
	if got != "PROJECT_WRITE" {
		t.Errorf("permission = %q, want PROJECT_WRITE inherited from the project", got)
	}
	if len(f.seen) != 2 {
		t.Fatalf("made %d calls, want the repo then the project", len(f.seen))
	}
	if want := "/rest/api/1.0/projects/PROJ/repos/my-repo/permissions/users"; f.seen[0].Path != want {
		t.Errorf("first call = %q, want %q", f.seen[0].Path, want)
	}
	if want := "/rest/api/1.0/projects/PROJ/permissions/users"; f.seen[1].Path != want {
		t.Errorf("second call = %q, want %q", f.seen[1].Path, want)
	}
}

// A permission on the repository itself wins and costs one call: the project
// is only consulted when the repository has nothing.
func TestUserPermissionOnPrefersTheRepo(t *testing.T) {
	f, c := newFake(t, replies(
		`{"values":[{"user":{"name":"noergler"},"permission":"REPO_READ"}],"isLastPage":true}`,
	))

	got, err := c.UserPermissionOn(context.Background(), "PROJ", "my-repo", "noergler")
	if err != nil {
		t.Fatal(err)
	}
	if got != "REPO_READ" {
		t.Errorf("permission = %q, want the repo's own REPO_READ", got)
	}
	if len(f.seen) != 1 {
		t.Errorf("made %d calls, want only the repo's", len(f.seen))
	}
}

// filter is a substring match, so the wanted row can sit past the first page.
// Stopping at page one would report "no permission" for a bot that has one.
func TestUserPermissionOnFollowsPages(t *testing.T) {
	f, c := newFake(t, replies(
		`{"values":[{"user":{"name":"noergler-ci"},"permission":"REPO_READ"}],"isLastPage":false,"nextPageStart":100}`,
		`{"values":[{"user":{"name":"noergler"},"permission":"REPO_WRITE"}],"isLastPage":true}`,
	))

	got, err := c.UserPermissionOn(context.Background(), "PROJ", "my-repo", "noergler")
	if err != nil {
		t.Fatal(err)
	}
	if got != "REPO_WRITE" {
		t.Errorf("permission = %q, want the match on page two", got)
	}
	if len(f.seen) != 2 || f.seen[1].Query.Get("start") != "100" {
		t.Errorf("second call query = %v", f.seen[1].Query)
	}
}

func TestUserPermissionCanWrite(t *testing.T) {
	for _, c := range []struct {
		perm UserPermission
		want bool
	}{
		{"REPO_WRITE", true},
		{"PROJECT_WRITE", true},
		// ADMIN includes WRITE.
		{"REPO_ADMIN", true},
		{"PROJECT_ADMIN", true},
		{"REPO_READ", false},
		{"PROJECT_READ", false},
		{"", false},
	} {
		if got := c.perm.CanWrite(); got != c.want {
			t.Errorf("%q.CanWrite() = %v, want %v", c.perm, got, c.want)
		}
	}
}

func TestGetProjectGetRepo(t *testing.T) {
	f, c := newFake(t, jsonReply(200, `{"key":"PROJ","values":[]}`))

	if err := c.GetProject(context.Background(), "PROJ"); err != nil {
		t.Fatal(err)
	}
	if want := "/rest/api/1.0/projects/PROJ"; f.last().Path != want {
		t.Errorf("path = %q, want %q", f.last().Path, want)
	}

	if err := c.GetRepo(context.Background(), "PROJ", "r"); err != nil {
		t.Fatal(err)
	}
	if want := "/rest/api/1.0/projects/PROJ/repos/r"; f.last().Path != want {
		t.Errorf("path = %q, want %q", f.last().Path, want)
	}
}

// --- transport behaviour -----------------------------------------------------

// Redirects are not followed: a 3xx would replay the bearer token at the new
// host. It is reported as a StatusError, so it cannot read as success.
func TestRedirectsAreNotFollowed(t *testing.T) {
	var hits int
	_, c := newFake(t, func(w http.ResponseWriter, r *http.Request) {
		hits++
		http.Redirect(w, r, "http://example.invalid/elsewhere", http.StatusMovedPermanently)
	})
	err := c.CheckConnectivity(context.Background())
	if Status(err) != http.StatusMovedPermanently {
		t.Fatalf("err = %v, want a 301 StatusError", err)
	}
	if hits != 1 {
		t.Errorf("server saw %d requests, want 1", hits)
	}
}

// WithToken swaps the identity for onboarding writes without a new transport.
func TestWithTokenSwapsAuthorization(t *testing.T) {
	f, c := newFake(t, jsonReply(200, `{}`))
	admin := c.WithToken("admin-token")

	if err := admin.GetProject(context.Background(), "PROJ"); err != nil {
		t.Fatal(err)
	}
	if got := f.last().Header.Get("Authorization"); got != "Bearer admin-token" {
		t.Errorf("Authorization = %q, want the admin token", got)
	}
	if err := c.GetProject(context.Background(), "PROJ"); err != nil {
		t.Fatal(err)
	}
	if got := f.last().Header.Get("Authorization"); got != "Bearer test-token" {
		t.Errorf("Authorization = %q, want the original token unchanged", got)
	}
	if c.BotUsername() != "bot-user" {
		t.Errorf("BotUsername = %q", c.BotUsername())
	}
}

// Every request that goes out is counted, including a retry and each page.
func TestRequestsAreCounted(t *testing.T) {
	var n int
	_, c := newFake(t, func(w http.ResponseWriter, _ *http.Request) {
		n++
		if n == 1 {
			jsonReply(400, `{}`)(w, nil)
			return
		}
		jsonReply(201, `{"id":1}`)(w, nil)
	})

	ctx, counter := httpstats.WithScope(context.Background())
	if _, err := c.PostInlineComment(ctx, "PROJ", "r", 1, "a.py", 1, Range{}, "x"); err != nil {
		t.Fatal(err)
	}
	if got := counter.Methods()["bitbucket:POST"]; got != 2 {
		t.Errorf("counted %d POSTs, want 2 (the retry counts)", got)
	}
}

func TestNewRejectsARelativeBaseURL(t *testing.T) {
	_, err := New(config.Bitbucket{BaseURL: "bitbucket.example.com"}, slog.New(slog.DiscardHandler))
	if err == nil {
		t.Fatal("a base URL without a scheme must be refused")
	}
}

func TestContentTooLargeMessage(t *testing.T) {
	size := 100
	withSize := &ContentTooLarge{What: "PROJ/r#1 diff", Limit: 10, Size: &size}
	if got, want := withSize.Error(), "PROJ/r#1 diff: 100 bytes exceeds cap of 10 bytes"; got != want {
		t.Errorf("Error() = %q, want %q", got, want)
	}
	unknown := &ContentTooLarge{What: "big.bin", Limit: 10}
	if got, want := unknown.Error(), "big.bin: > 10 bytes exceeds cap of 10 bytes"; got != want {
		t.Errorf("Error() = %q, want %q", got, want)
	}
	// A truncated drain knows a lower bound, not the total.
	bound := 100
	partial := &ContentTooLarge{What: "big.bin", Limit: 10, Size: &bound, Truncated: true}
	if got, want := partial.Error(), "big.bin: > 100 bytes exceeds cap of 10 bytes"; got != want {
		t.Errorf("Error() = %q, want %q", got, want)
	}
}

// Past the ceiling the drain stops counting and says so, so a runaway body
// cannot hold the single review worker while bytes are read and discarded.
func TestDrainStopsAtCeiling(t *testing.T) {
	total, truncated := drainSize(bytes.NewReader(make([]byte, 1<<20)), 11, 100)
	if !truncated {
		t.Error("truncated = false, want true at the ceiling")
	}
	if total < 100 {
		t.Errorf("total = %d, want at least the ceiling 100", total)
	}
}

// A drain that fails part way still reports what it counted, flagged as a
// lower bound. It must never turn the ContentTooLarge into a generic error:
// that path posts no notice and writes no row.
func TestDrainFailureKeepsTheCount(t *testing.T) {
	r := io.MultiReader(bytes.NewReader(make([]byte, 40)), errReader{})
	total, truncated := drainSize(r, 11, 1<<20)
	if !truncated {
		t.Error("truncated = false, want true after a read error")
	}
	if total != 51 {
		t.Errorf("total = %d, want 51 (11 seen + 40 drained)", total)
	}
}

type errReader struct{}

func (errReader) Read([]byte) (int, error) { return 0, fmt.Errorf("connection reset") }

// Exactly at the ceiling the count is exact, so the error must not claim ">".
// Only a byte BEYOND the ceiling makes it a lower bound.
func TestDrainExactlyAtCeilingIsNotTruncated(t *testing.T) {
	total, truncated := drainSize(bytes.NewReader(make([]byte, 89)), 11, 100)
	if truncated {
		t.Error("truncated = true, want false for a body ending exactly at the ceiling")
	}
	if total != 100 {
		t.Errorf("total = %d, want 100", total)
	}
}

// The byte ceiling is not a bound on its own: a connection that stalls after
// the cap sends nothing more, so the drain must give up on time instead of
// holding the single review worker forever.
func TestDrainStopsOnAStalledBody(t *testing.T) {
	blocked := make(chan struct{})
	defer close(blocked)

	restore := drainTimeout
	drainTimeout = 50 * time.Millisecond
	defer func() { drainTimeout = restore }()
	// Far past the deadline below: only the drain's own bound can end it.
	restoreIdle := bodyIdleTimeout
	bodyIdleTimeout = time.Hour
	defer func() { bodyIdleTimeout = restoreIdle }()

	_, c := newFake(t, func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Type", "text/plain")
		w.(http.Flusher).Flush() // chunked: no Content-Length
		_, _ = io.WriteString(w, strings.Repeat("x", 64))
		w.(http.Flusher).Flush()
		<-blocked // never send the rest, never close
	})
	c.maxDiffBytes = 10

	done := make(chan error, 1)
	go func() {
		_, err := c.FetchPRDiff(context.Background(), "PROJ", "my-repo", 1, 0)
		done <- err
	}()

	select {
	case err := <-done:
		var tooLarge *ContentTooLarge
		if !errors.As(err, &tooLarge) {
			t.Fatalf("err = %v, want ContentTooLarge even when the drain is cut short", err)
		}
		if !tooLarge.Truncated {
			t.Error("Truncated = false, want true when the drain was cut short")
		}
	case <-time.After(10 * time.Second):
		t.Fatal("drain did not give up: the review worker would be held indefinitely")
	}
}

// A body that stops mid-way without closing must not hold the single review
// worker: the read gives up after bodyIdleTimeout without a byte, for the
// uncapped diff read and for a JSON answer alike. The bound is on silence,
// not on the whole download (no Client.Timeout).
func TestStalledBodyGivesUp(t *testing.T) {
	restore := bodyIdleTimeout
	bodyIdleTimeout = 100 * time.Millisecond
	defer func() { bodyIdleTimeout = restore }()

	for name, call := range map[string]func(*Client) error{
		"uncapped diff": func(c *Client) error {
			c.maxDiffBytes = 0
			_, err := c.FetchPRDiff(context.Background(), "PROJ", "my-repo", 1, 0)
			return err
		},
		"json": func(c *Client) error {
			_, err := c.DefaultBranch(context.Background(), "PROJ", "my-repo")
			return err
		},
	} {
		t.Run(name, func(t *testing.T) {
			blocked := make(chan struct{})
			defer close(blocked)
			_, c := newFake(t, func(w http.ResponseWriter, _ *http.Request) {
				w.(http.Flusher).Flush() // chunked: no Content-Length
				_, _ = io.WriteString(w, `{"displayId": "mas`)
				w.(http.Flusher).Flush()
				<-blocked // never send the rest, never close
			})

			done := make(chan error, 1)
			go func() { done <- call(c) }()
			select {
			case err := <-done:
				if !errors.Is(err, ErrBodyIdle) {
					t.Fatalf("err = %v, want ErrBodyIdle", err)
				}
			case <-time.After(10 * time.Second):
				t.Fatal("read did not give up: the review worker would be held indefinitely")
			}
		})
	}
}

// A team's own account hears of a stalled body like a refused dial: its
// health is not "ok" while every body times out.
func TestStalledBodyReachesTheObserver(t *testing.T) {
	restore := bodyIdleTimeout
	bodyIdleTimeout = 100 * time.Millisecond
	defer func() { bodyIdleTimeout = restore }()

	blocked := make(chan struct{})
	defer close(blocked)
	_, c := newFake(t, func(w http.ResponseWriter, _ *http.Request) {
		w.(http.Flusher).Flush()
		<-blocked
	})
	var mu sync.Mutex
	var seen []error
	own := c.WithAccount("own-token", "plat-bot", slog.New(slog.DiscardHandler), func(_ int, err error) {
		mu.Lock()
		seen = append(seen, err)
		mu.Unlock()
	})
	if _, err := own.DefaultBranch(context.Background(), "PROJ", "my-repo"); !errors.Is(err, ErrBodyIdle) {
		t.Fatalf("err = %v, want ErrBodyIdle", err)
	}
	mu.Lock()
	defer mu.Unlock()
	if len(seen) != 2 || seen[0] != nil || !errors.Is(seen[1], ErrBodyIdle) {
		t.Errorf("observer saw %v, want the 200 then ErrBodyIdle", seen)
	}
}

// A body that trickles, a byte now and then, is alive: the bound re-arms on
// every read and the download completes.
func TestTricklingBodyCompletes(t *testing.T) {
	restore := bodyIdleTimeout
	bodyIdleTimeout = time.Second
	defer func() { bodyIdleTimeout = restore }()

	_, c := newFake(t, func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Type", "text/plain")
		for range 6 {
			_, _ = io.WriteString(w, "x")
			w.(http.Flusher).Flush()
			// 1.2 s in all, past the bound, never 1 s silent: a loaded
			// runner keeps ten times the gap in hand.
			time.Sleep(200 * time.Millisecond)
		}
	})
	got, err := c.FetchPRDiff(context.Background(), "PROJ", "my-repo", 1, 0)
	if err != nil || got != "xxxxxx" {
		t.Fatalf("got %q, %v; want the whole body", got, err)
	}
}

func TestStatusOfANonStatusError(t *testing.T) {
	if got := Status(fmt.Errorf("dial tcp: refused")); got != 0 {
		t.Errorf("Status(non-status error) = %d, want 0", got)
	}
}
