package httpstats

import (
	"context"
	"net/http"
	"net/http/httptest"
	"reflect"
	"sync"
	"testing"
)

// Methods keys by label and upper-cased method; Summarize rolls up per
// label and leaves the breakdown intact: the caller logs both.
func TestRecordMethodsAndSummarize(t *testing.T) {
	_, c := WithScope(context.Background())
	c.Record("bitbucket", "get")
	c.Record("bitbucket", "GET")
	c.Record("bitbucket", "post")
	c.Record("jira", "GET")

	if got, want := c.Summarize(), map[string]int{"bitbucket": 3, "jira": 1}; !reflect.DeepEqual(got, want) {
		t.Fatalf("Summarize() = %v, want %v", got, want)
	}
	if got, want := c.Methods(), map[string]int{"bitbucket:GET": 2, "bitbucket:POST": 1, "jira:GET": 1}; !reflect.DeepEqual(got, want) {
		t.Fatalf("Methods() = %v, want %v", got, want)
	}
}

// Outside a scope, recording is a silent no-op rather than a panic: adapters
// are called from startup paths that never open one.
func TestNoScopeIsNoOp(t *testing.T) {
	if c := FromContext(context.Background()); c != nil {
		t.Fatalf("FromContext outside a scope = %v, want nil", c)
	}
	FromContext(context.Background()).Record("bitbucket", "GET") // must not panic
}

// A nested scope gets its own counter; the outer never sees the inner's counts.
func TestNestedScopeIsIsolated(t *testing.T) {
	outerCtx, outer := WithScope(context.Background())
	outer.Record("bitbucket", "GET")

	_, inner := WithScope(outerCtx)
	inner.Record("bitbucket", "POST")

	if got := outer.Methods(); !reflect.DeepEqual(got, map[string]int{"bitbucket:GET": 1}) {
		t.Fatalf("outer saw inner counts: %v", got)
	}
}

func TestTransportCountsEveryRequestSent(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		// A non-2xx still counts: the request went out.
		if r.URL.Path == "/boom" {
			w.WriteHeader(http.StatusInternalServerError)
			return
		}
		w.WriteHeader(http.StatusOK)
	}))
	defer srv.Close()

	client := &http.Client{Transport: Transport("bitbucket", nil)}
	ctx, c := WithScope(context.Background())

	for _, path := range []string{"/ok", "/boom"} {
		req, err := http.NewRequestWithContext(ctx, http.MethodGet, srv.URL+path, nil)
		if err != nil {
			t.Fatal(err)
		}
		resp, err := client.Do(req)
		if err != nil {
			t.Fatal(err)
		}
		resp.Body.Close()
	}

	if got := c.Summarize()["bitbucket"]; got != 2 {
		t.Fatalf("counted %d requests, want 2 (a non-2xx still counts)", got)
	}
}

// Concurrent requests share the counter, so it must be atomic on its own and
// survive -race.
func TestCounterIsConcurrencySafe(t *testing.T) {
	_, c := WithScope(context.Background())
	var wg sync.WaitGroup
	for i := 0; i < 50; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			c.Record("bitbucket", "GET")
		}()
	}
	wg.Wait()
	if got := c.Methods()["bitbucket:GET"]; got != 50 {
		t.Fatalf("counted %d, want 50", got)
	}
}
