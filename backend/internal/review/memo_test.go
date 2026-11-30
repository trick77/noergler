package review

import (
	"testing"

	"github.com/trick77/noergler/internal/store"
)

// The memo is per PR and the process lives for weeks: it starts over past
// prMemoMax (a check or a diff read again, nothing more).
func TestBoundedMemoIsBounded(t *testing.T) {
	var m boundedMemo[store.PRKey, string]
	for i := range prMemoMax + 10 {
		m.put(store.PRKey{Project: "P", Repo: "r", PRID: i}, "sig")
	}
	if n := len(m.m); n > prMemoMax {
		t.Fatalf("memo holds %d PRs, want at most %d", n, prMemoMax)
	}
	last := store.PRKey{Project: "P", Repo: "r", PRID: prMemoMax + 9}
	if v, ok := m.get(last); !ok || v != "sig" {
		t.Error("the newest entry must survive the reset")
	}
}

// Full, an update of a PR it holds keeps every other PR's entry: only a new
// PR may start the memo over.
func TestBoundedMemoUpdateKeepsTheOthers(t *testing.T) {
	var m boundedMemo[store.PRKey, string]
	for i := range prMemoMax {
		m.put(store.PRKey{Project: "P", Repo: "r", PRID: i}, "sig")
	}
	m.put(store.PRKey{Project: "P", Repo: "r", PRID: 0}, "sig2")
	if n := len(m.m); n != prMemoMax {
		t.Fatalf("memo holds %d PRs after an update, want %d", n, prMemoMax)
	}
	if v, _ := m.get(store.PRKey{Project: "P", Repo: "r", PRID: 0}); v != "sig2" {
		t.Errorf("updated entry = %q, want sig2", v)
	}
}

func TestBoundedMemoForget(t *testing.T) {
	var m boundedMemo[string, int]
	m.forget("a") // nil map: no panic
	m.put("a", 1)
	m.forget("a")
	if _, ok := m.get("a"); ok {
		t.Error("forget kept the entry")
	}
}
