package review

import "sync"

// prMemoMax bounds an in-memory per-PR memo (the offer check's, the
// SNAPSHOT hits'): past it, the memo starts over (a check or a diff read is
// repeated, nothing more). The process lives for weeks, PRs keep coming.
const prMemoMax = 1000

// boundedMemo is an in-memory memo bounded by prMemoMax keys. The zero
// value is ready to use.
type boundedMemo[K comparable, V any] struct {
	mu sync.Mutex
	m  map[K]V
}

func (c *boundedMemo[K, V]) get(k K) (V, bool) {
	c.mu.Lock()
	defer c.mu.Unlock()
	v, ok := c.m[k]
	return v, ok
}

func (c *boundedMemo[K, V]) put(k K, v V) {
	c.mu.Lock()
	defer c.mu.Unlock()
	// Starts over only for a key it does not hold: updating one never grows
	// the map, so it never costs the others theirs.
	if _, held := c.m[k]; c.m == nil || (!held && len(c.m) >= prMemoMax) {
		c.m = map[K]V{}
	}
	c.m[k] = v
}

// forget drops a closed PR, so the cap is a backstop, not the eviction.
func (c *boundedMemo[K, V]) forget(k K) {
	c.mu.Lock()
	defer c.mu.Unlock()
	delete(c.m, k)
}
