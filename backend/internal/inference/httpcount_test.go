package inference

import (
	"context"
	"errors"
	"net/http"
	"testing"
	"time"

	"github.com/trick77/toolkit/llmwire"

	"github.com/trick77/noergler/internal/config"
	"github.com/trick77/noergler/internal/httpstats"
)

// Supplying an HTTPClient means llmwire skips building its own, so the two
// properties of its default are reproduced in countingClient and pinned here.
// Mirrors llmwire's TestNew_DefaultHTTPClientHasNoWholeRequestTimeout.
func TestCountingClientKeepsLLMWiresTimeoutShape(t *testing.T) {
	c := countingClient(config.DefaultCallTimeout)

	// A whole-request timeout would cut a slow completion body mid-read, the
	// same reason Bitbucket's client must not carry one. The caller's ctx and
	// llmwire's CallTimeout bound the call instead.
	if c.Timeout != 0 {
		t.Errorf("Timeout = %v, want 0: a whole-request bound would cut a long completion", c.Timeout)
	}

	// Assert on the transport actually installed in the client, not a second
	// one built the same way: the point is that countingClient wires the tuned
	// transport in, which a fresh tunedTransport() call would not catch.
	wrapper, ok := c.Transport.(interface{ Unwrap() http.RoundTripper })
	if !ok {
		t.Fatalf("client transport %T does not expose the wrapped transport", c.Transport)
	}
	tr, ok := wrapper.Unwrap().(*http.Transport)
	if !ok {
		t.Fatalf("wrapped transport is %T, want *http.Transport", wrapper.Unwrap())
	}

	// The backstop must sit exactly one headroom above the largest bound
	// llmwire arms on this client: HeaderTimeout on a stream, the call cap on
	// the non-streaming model listing. Asserting merely "later than
	// DefaultHeaderTimeout" is what once let the backstop land at 90s while the
	// guard was at 300s: the transport then won the race and every review
	// slower than 90s failed with net/http's generic error instead of
	// ErrNoResponseHeaders.
	if want := config.DefaultCallTimeout + headerBackstopHeadroom; tr.ResponseHeaderTimeout != want {
		t.Errorf("ResponseHeaderTimeout = %v, want %v (call cap + headroom), "+
			"so llmwire's guard reports the timeout under its own name",
			tr.ResponseHeaderTimeout, want)
	}
}

// A cap below the stream bound leaves the backstop on HeaderTimeout.
func TestCountingClientBackstopFollowsTheLargerBound(t *testing.T) {
	wrapper := countingClient(time.Minute).Transport.(interface{ Unwrap() http.RoundTripper })
	if got, want := wrapper.Unwrap().(*http.Transport).ResponseHeaderTimeout, HeaderTimeout+headerBackstopHeadroom; got != want {
		t.Errorf("ResponseHeaderTimeout = %v, want %v", got, want)
	}
}

// A notice quotes the bound that fired: a stream's own bound when its
// sentinel is in the error, the call cap otherwise. A cap shorter than
// HeaderTimeout that wins before the headers carries both sentinels, and the
// cap is what fired.
func TestTimeoutOfNamesTheBoundThatFired(t *testing.T) {
	c := &Client{timeout: 2 * time.Minute}
	for _, tc := range []struct {
		err  error
		want time.Duration
	}{
		{llmwire.ErrStreamIdle, IdleTimeout},
		{llmwire.ErrNoResponseHeaders, HeaderTimeout},
		{llmwire.ErrCallCap, 2 * time.Minute},
		{errors.Join(llmwire.ErrNoResponseHeaders, llmwire.ErrCallCap), 2 * time.Minute},
	} {
		if got := c.TimeoutOf(tc.err); got != tc.want {
			t.Errorf("TimeoutOf(%v) = %v, want %v", tc.err, got, tc.want)
		}
	}
}

// The inference label has to reach the per-review HTTP totals (once they read
// inference=0 on every review, the one upstream that costs money). A counter
// is per review: a client built once must count into whichever scope the call
// runs in, not the one it was built in.
func TestInferenceCountsIntoTheCallersScope(t *testing.T) {
	const alias = "gateway-alias"
	f := &fakeGateway{}
	srv := f.start(t, alias)
	c := newTestClient(t, srv, alias)

	if err := c.Startup(context.Background()); err != nil {
		t.Fatalf("Startup: %v", err)
	}

	ctx, counter := httpstats.WithScope(context.Background())
	p, _ := testRegistry.Lookup(testProfile)
	if err := c.ping(ctx, p); err != nil {
		t.Fatalf("ping: %v", err)
	}
	if got := counter.Summarize(); got["inference"] != 1 || got["bitbucket"] != 0 {
		t.Errorf("totals = %v, want inference 1 for a single call in this scope", got)
	}
}
