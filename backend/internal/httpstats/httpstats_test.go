package httpstats

import (
	"context"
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
