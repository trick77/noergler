package bitbucket

import (
	"context"
	"encoding/json"
	"net/http"
	"reflect"
	"testing"
)

// These pin the endpoint shapes the security scan assumes of Bitbucket DC
// (see the note above Repo in api.go): method, path, query, body, decoding.

func wantCall(t *testing.T, got recorded, method, path string) {
	t.Helper()
	if got.Method != method || got.Path != path {
		t.Errorf("request = %s %s, want %s %s", got.Method, got.Path, method, path)
	}
}

func wantQuery(t *testing.T, got recorded, key, value string) {
	t.Helper()
	if v := got.Query.Get(key); v != value {
		t.Errorf("query %s = %q, want %q (all: %v)", key, v, value, got.Query)
	}
}

func TestListProjectReposPagesAndFlagsArchived(t *testing.T) {
	f, c := newFake(t, replies(
		`{"values":[{"id":1,"slug":"api","project":{"key":"PROJ"},"archived":false}],"isLastPage":false,"nextPageStart":1}`,
		`{"values":[{"id":2,"slug":"old","project":{"key":"PROJ"},"archived":true}],"isLastPage":true}`,
	))
	got, err := c.ListProjectRepos(context.Background(), "PROJ")
	if err != nil {
		t.Fatal(err)
	}
	want := []Repo{{ID: 1, Slug: "api", Project: "PROJ"}, {ID: 2, Slug: "old", Project: "PROJ", Archived: true}}
	if !reflect.DeepEqual(got, want) {
		t.Errorf("repos = %+v, want %+v", got, want)
	}
	if f.calls() != 2 {
		t.Fatalf("calls = %d, want 2 pages", f.calls())
	}
	for i, start := range []string{"0", "1"} {
		wantCall(t, f.seen[i], http.MethodGet, "/rest/api/1.0/projects/PROJ/repos")
		wantQuery(t, f.seen[i], "archived", "ALL")
		wantQuery(t, f.seen[i], "start", start)
	}
}

func TestRepoInfo(t *testing.T) {
	f, c := newFake(t, jsonReply(200, `{"id":7,"slug":"api","project":{"key":"PROJ"},"archived":true}`))
	got, err := c.RepoInfo(context.Background(), "PROJ", "api")
	if err != nil {
		t.Fatal(err)
	}
	if got != (Repo{ID: 7, Slug: "api", Project: "PROJ", Archived: true}) {
		t.Errorf("repo = %+v", got)
	}
	wantCall(t, f.last(), http.MethodGet, "/rest/api/1.0/projects/PROJ/repos/api")
}

// filterText is a substring match: a sibling whose name starts the same is
// listed first and must not count.
func TestBranchHeadExactMatch(t *testing.T) {
	f, c := newFake(t, jsonReply(200, `{"values":[
		{"id":"refs/heads/scan-2","displayId":"scan-2","latestCommit":"bbb"},
		{"id":"refs/heads/scan","displayId":"scan","latestCommit":"aaa"}],"isLastPage":true}`))
	commit, found, err := c.BranchHead(context.Background(), "PROJ", "api", "scan")
	if err != nil || !found || commit != "aaa" {
		t.Errorf("head = %q found=%v err=%v, want aaa", commit, found, err)
	}
	wantCall(t, f.last(), http.MethodGet, "/rest/api/1.0/projects/PROJ/repos/api/branches")
	wantQuery(t, f.last(), "filterText", "scan")
}

func TestBranchHeadNotFound(t *testing.T) {
	_, c := newFake(t, jsonReply(200, `{"values":[{"displayId":"scan-2","latestCommit":"bbb"}],"isLastPage":true}`))
	commit, found, err := c.BranchHead(context.Background(), "PROJ", "api", "scan")
	if err != nil || found || commit != "" {
		t.Errorf("head = %q found=%v err=%v, want not found and no error", commit, found, err)
	}
}

func TestListFilesPages(t *testing.T) {
	f, c := newFake(t, replies(
		`{"values":["a.go","dir/b c.go"],"isLastPage":false,"nextPageStart":2}`,
		`{"values":["z.md"],"isLastPage":true}`,
	))
	got, err := c.ListFiles(context.Background(), "PROJ", "api", "abc123")
	if err != nil {
		t.Fatal(err)
	}
	if want := []string{"a.go", "dir/b c.go", "z.md"}; !reflect.DeepEqual(got, want) {
		t.Errorf("files = %v, want %v", got, want)
	}
	if f.calls() != 2 {
		t.Fatalf("calls = %d, want 2 pages", f.calls())
	}
	for i, start := range []string{"0", "2"} {
		wantCall(t, f.seen[i], http.MethodGet, "/rest/api/1.0/projects/PROJ/repos/api/files")
		wantQuery(t, f.seen[i], "at", "abc123")
		wantQuery(t, f.seen[i], "start", start)
	}
}

func TestCreateBranch(t *testing.T) {
	f, c := newFake(t, jsonReply(200, `{"id":"refs/heads/scan","displayId":"scan"}`))
	if err := c.CreateBranch(context.Background(), "PROJ", "api", "scan", "abc123"); err != nil {
		t.Fatal(err)
	}
	wantCall(t, f.last(), http.MethodPost, "/rest/api/1.0/projects/PROJ/repos/api/branches")
	if want := map[string]any{"name": "scan", "startPoint": "abc123"}; !reflect.DeepEqual(f.last().Body, want) {
		t.Errorf("body = %v, want %v", f.last().Body, want)
	}
}

func TestDeleteBranch(t *testing.T) {
	f, c := newFake(t, func(w http.ResponseWriter, _ *http.Request) { w.WriteHeader(http.StatusNoContent) })
	if err := c.DeleteBranch(context.Background(), "PROJ", "api", "scan"); err != nil {
		t.Fatal(err)
	}
	wantCall(t, f.last(), http.MethodDelete, "/rest/branch-utils/1.0/projects/PROJ/repos/api/branches")
	if want := map[string]any{"name": "refs/heads/scan", "dryRun": false}; !reflect.DeepEqual(f.last().Body, want) {
		t.Errorf("body = %v, want %v", f.last().Body, want)
	}
	if ct := f.last().Header.Get("Content-Type"); ct != "application/json" {
		t.Errorf("Content-Type = %q", ct)
	}
}

func TestDefaultReviewersDropsInactive(t *testing.T) {
	f, c := newFake(t, jsonReply(200, `[
		{"name":"alice","active":true},
		{"name":"bob","active":false},
		{"name":"carol"}]`))
	got, err := c.DefaultReviewers(context.Background(), "PROJ", "api", 42, "scan", "main")
	if err != nil {
		t.Fatal(err)
	}
	if want := []string{"alice", "carol"}; !reflect.DeepEqual(got, want) {
		t.Errorf("reviewers = %v, want %v", got, want)
	}
	wantCall(t, f.last(), http.MethodGet, "/rest/default-reviewers/1.0/projects/PROJ/repos/api/reviewers")
	for k, v := range map[string]string{
		"sourceRepoId": "42", "targetRepoId": "42",
		"sourceRefId": "refs/heads/scan", "targetRefId": "refs/heads/main",
	} {
		wantQuery(t, f.last(), k, v)
	}
}

func TestCreatePR(t *testing.T) {
	ref := func(branch string) map[string]any {
		return map[string]any{
			"id":         "refs/heads/" + branch,
			"repository": map[string]any{"slug": "api", "project": map[string]any{"key": "PROJ"}},
		}
	}
	t.Run("with reviewers", func(t *testing.T) {
		f, c := newFake(t, jsonReply(201, `{"id":12,"state":"OPEN"}`))
		id, err := c.CreatePR(context.Background(), "PROJ", "api", NewPR{
			Title: "t", Description: "d", FromBranch: "scan", ToBranch: "main", Reviewers: []string{"alice", "carol"},
		})
		if err != nil || id != 12 {
			t.Fatalf("id = %d, err %v", id, err)
		}
		wantCall(t, f.last(), http.MethodPost, "/rest/api/1.0/projects/PROJ/repos/api/pull-requests")
		want := map[string]any{
			"title": "t", "description": "d", "fromRef": ref("scan"), "toRef": ref("main"),
			"reviewers": []any{
				map[string]any{"user": map[string]any{"name": "alice"}},
				map[string]any{"user": map[string]any{"name": "carol"}},
			},
		}
		if !reflect.DeepEqual(f.last().Body, want) {
			got, _ := json.Marshal(f.last().Body)
			t.Errorf("body = %s", got)
		}
	})
	t.Run("without reviewers", func(t *testing.T) {
		f, c := newFake(t, jsonReply(201, `{"id":13}`))
		if _, err := c.CreatePR(context.Background(), "PROJ", "api", NewPR{Title: "t", FromBranch: "scan", ToBranch: "main"}); err != nil {
			t.Fatal(err)
		}
		if r, ok := f.last().Body["reviewers"]; ok {
			t.Errorf("reviewers = %v, want no key", r)
		}
	})
	t.Run("no id", func(t *testing.T) {
		_, c := newFake(t, jsonReply(201, `{}`))
		if _, err := c.CreatePR(context.Background(), "PROJ", "api", NewPR{Title: "t", FromBranch: "scan", ToBranch: "main"}); err == nil {
			t.Error("an answer without a PR id must fail")
		}
	})
}

func TestPRState(t *testing.T) {
	f, c := newFake(t, jsonReply(200, `{"id":12,"state":"MERGED"}`))
	state, err := c.PRState(context.Background(), "PROJ", "api", 12)
	if err != nil || state != "MERGED" {
		t.Errorf("state = %q, err %v", state, err)
	}
	wantCall(t, f.last(), http.MethodGet, "/rest/api/1.0/projects/PROJ/repos/api/pull-requests/12")
}

func TestPRByBranch(t *testing.T) {
	t.Run("found", func(t *testing.T) {
		f, c := newFake(t, jsonReply(200, `{"values":[{"id":9,"state":"DECLINED"},{"id":3,"state":"MERGED"}],"isLastPage":false}`))
		id, state, found, err := c.PRByBranch(context.Background(), "PROJ", "api", "scan")
		if err != nil || !found || id != 9 || state != "DECLINED" {
			t.Errorf("= %d %q found=%v err=%v, want the first (newest)", id, state, found, err)
		}
		wantCall(t, f.last(), http.MethodGet, "/rest/api/1.0/projects/PROJ/repos/api/pull-requests")
		for k, v := range map[string]string{"at": "refs/heads/scan", "direction": "OUTGOING", "state": "ALL"} {
			wantQuery(t, f.last(), k, v)
		}
	})
	t.Run("none", func(t *testing.T) {
		_, c := newFake(t, jsonReply(200, `{"values":[],"isLastPage":true}`))
		id, state, found, err := c.PRByBranch(context.Background(), "PROJ", "api", "scan")
		if err != nil || found || id != 0 || state != "" {
			t.Errorf("= %d %q found=%v err=%v, want none", id, state, found, err)
		}
	})
}

func TestBrowseURL(t *testing.T) {
	_, c := newFake(t, jsonReply(200, `{}`))
	base := c.base.String()
	for _, tc := range []struct {
		path string
		line int
		want string
	}{
		{"src/a b#c.go", 12, "/projects/PROJ/repos/api/browse/src/a%20b%23c.go?at=abc123#12"},
		{"src/main.go", 0, "/projects/PROJ/repos/api/browse/src/main.go?at=abc123"},
		{"src/main.go", -1, "/projects/PROJ/repos/api/browse/src/main.go?at=abc123"},
	} {
		if got := c.BrowseURL("PROJ", "api", tc.path, "abc123", tc.line); got != base+tc.want {
			t.Errorf("BrowseURL(%q, %d) = %q, want %q", tc.path, tc.line, got, base+tc.want)
		}
	}
}

// Every refusal reaches the caller as a StatusError, for bitbucket.Status.
func TestScanCallsSurfaceStatus(t *testing.T) {
	calls := map[string]func(*Client) error{
		"ListProjectRepos": func(c *Client) error { _, err := c.ListProjectRepos(context.Background(), "P"); return err },
		"RepoInfo":         func(c *Client) error { _, err := c.RepoInfo(context.Background(), "P", "r"); return err },
		"BranchHead":       func(c *Client) error { _, _, err := c.BranchHead(context.Background(), "P", "r", "b"); return err },
		"ListFiles":        func(c *Client) error { _, err := c.ListFiles(context.Background(), "P", "r", "s"); return err },
		"CreateBranch":     func(c *Client) error { return c.CreateBranch(context.Background(), "P", "r", "b", "s") },
		"DeleteBranch":     func(c *Client) error { return c.DeleteBranch(context.Background(), "P", "r", "b") },
		"DefaultReviewers": func(c *Client) error {
			_, err := c.DefaultReviewers(context.Background(), "P", "r", 1, "b", "main")
			return err
		},
		"CreatePR": func(c *Client) error {
			_, err := c.CreatePR(context.Background(), "P", "r", NewPR{FromBranch: "b", ToBranch: "main"})
			return err
		},
		"PRState":    func(c *Client) error { _, err := c.PRState(context.Background(), "P", "r", 1); return err },
		"PRByBranch": func(c *Client) error { _, _, _, err := c.PRByBranch(context.Background(), "P", "r", "b"); return err },
	}
	for _, status := range []int{http.StatusForbidden, http.StatusNotFound, http.StatusConflict} {
		_, c := newFake(t, jsonReply(status, `{"errors":[{"message":"no"}]}`))
		for name, call := range calls {
			if err := call(c); Status(err) != status {
				t.Errorf("%s on %d: err = %v", name, status, err)
			}
		}
	}
}
