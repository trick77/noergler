package bitbucket

import (
	"context"
	"errors"
	"net/http"
	"slices"
	"testing"
)

// The root has no path and no trailing slash. A collapsed chain of
// single-child directories keeps its whole path, a submodule reads as a
// directory, an entry without a name is skipped.
func TestListDir(t *testing.T) {
	f, c := newFake(t, jsonReply(http.StatusOK, `{"path":{"components":[],"name":"","toString":""},
		"revision":"abc123","children":{"size":5,"limit":50,"isLastPage":true,"start":0,"values":[
		{"path":{"components":["README.md"],"name":"README.md","toString":"README.md"},"type":"FILE","size":12},
		{"path":{"components":["src"],"name":"src","toString":"src"},"type":"DIRECTORY"},
		{"path":{"components":["a","b","c"],"name":"c","toString":"a/b/c"},"type":"DIRECTORY"},
		{"path":{"components":["vendored"],"toString":"vendored"},"type":"SUBMODULE"},
		{"path":{},"type":"FILE"}]}}`))

	entries, more, err := c.ListDir(context.Background(), "P", "r", "abc123", "", 50)
	if err != nil {
		t.Fatal(err)
	}
	if more {
		t.Error("more on the last page")
	}
	if f.calls() != 1 || f.last().Method != http.MethodGet || f.last().Path != "/rest/api/1.0/projects/P/repos/r/browse" {
		t.Fatalf("request = %+v", f.last())
	}
	if q := f.last().Query; len(q) != 2 || q.Get("at") != "abc123" || q.Get("limit") != "50" {
		t.Errorf("query = %v, want at and limit", q)
	}
	want := []DirEntry{{"README.md", false}, {"src", true}, {"a/b/c", true}, {"vendored", true}}
	if !slices.Equal(entries, want) {
		t.Errorf("entries = %+v, want %+v", entries, want)
	}
}

// A path with a space survives the URL, and a directory holding more than
// limit says so without a second request.
func TestListDir_nestedPathWithMore(t *testing.T) {
	f, c := newFake(t, jsonReply(http.StatusOK, `{"children":{"size":1,"limit":1,"isLastPage":false,"start":0,
		"nextPageStart":1,"values":[{"path":{"name":"x.go","toString":"x.go"},"type":"FILE"}]}}`))

	entries, more, err := c.ListDir(context.Background(), "P", "r", "abc123", "src/my dir", 1)
	if err != nil {
		t.Fatal(err)
	}
	if want := "/rest/api/1.0/projects/P/repos/r/browse/src/my dir"; f.last().Path != want {
		t.Errorf("path = %q, want %q", f.last().Path, want)
	}
	if !more {
		t.Error("more = false, want true")
	}
	if f.calls() != 1 {
		t.Errorf("%d requests, want 1", f.calls())
	}
	if want := []DirEntry{{"x.go", false}}; !slices.Equal(entries, want) {
		t.Errorf("entries = %+v, want %+v", entries, want)
	}
}

func TestListDir_file(t *testing.T) {
	_, c := newFake(t, jsonReply(http.StatusOK, `{"lines":[{"text":"package a"}],"start":0,"size":1,"isLastPage":true}`))

	if _, _, err := c.ListDir(context.Background(), "P", "r", "abc123", "a.go", 50); !errors.Is(err, ErrNotDirectory) {
		t.Errorf("err = %v, want ErrNotDirectory", err)
	}
}

func TestListDir_notFound(t *testing.T) {
	_, c := newFake(t, jsonReply(http.StatusNotFound, `{"errors":[{"message":"no such path"}]}`))

	_, _, err := c.ListDir(context.Background(), "P", "r", "abc123", "gone", 50)
	if got := Status(err); got != http.StatusNotFound {
		t.Errorf("Status(%v) = %d, want 404", err, got)
	}
}
