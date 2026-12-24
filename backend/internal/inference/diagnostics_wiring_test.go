package inference

import (
	"bytes"
	"context"
	"log/slog"
	"strings"
	"testing"
)

// The parser returns diagnostics as data; they only reach an operator if
// Review emits them. These pin the wiring, which a test of ParseReview alone
// cannot see.

// capturingClient is a client whose log output can be read back, answering
// every completion with body.
func capturingClient(t *testing.T, body string) (*Client, *bytes.Buffer) {
	t.Helper()
	const alias = "gateway-alias"
	f := &fakeGateway{chatBody: body}
	srv := f.start(t, alias)

	var buf bytes.Buffer
	c := newTestClient(t, srv, alias, func(o *Options) {
		o.Logger = slog.New(slog.NewTextHandler(&buf, &slog.HandlerOptions{Level: slog.LevelDebug}))
	})
	return c, &buf
}

func TestReviewEmitsParserDiagnostics(t *testing.T) {
	// An empty overview and a malformed finding: one WARN each, and both must
	// reach the log rather than being returned and dropped.
	c, buf := capturingClient(t, chatBody(`{"overview":"","findings":[42]}`))

	res := c.Review(context.Background(), ReviewRequest{Prompt: "p"})
	if res.Outcome != OutcomeOK {
		t.Fatalf("outcome = %v, want OK", res.Outcome)
	}
	if len(res.Review.Diagnostics) != 2 {
		t.Fatalf("diagnostics = %v, want 2", res.Review.Diagnostics)
	}

	out := buf.String()
	for _, want := range []string{"overview empty after parse", `msg="skipping malformed entry" field=findings item=42`} {
		if !strings.Contains(out, want) {
			t.Errorf("log does not carry %q:\n%s", want, out)
		}
	}
	if !strings.Contains(out, "level=WARN") {
		t.Errorf("diagnostics did not reach the log at WARN:\n%s", out)
	}
}

// A parse failure logs the prefix line AND still reports unparseable: it is
// logged twice, once in the parser and once in the review path.
func TestReviewEmitsTheParseFailureLine(t *testing.T) {
	c, buf := capturingClient(t, chatBody("not json at all"))

	res := c.Review(context.Background(), ReviewRequest{Prompt: "p"})

	if res.Outcome != OutcomeUnparseable {
		t.Fatalf("outcome = %v, want unparseable", res.Outcome)
	}
	out := buf.String()
	if !strings.Contains(out, `msg="failed to parse review response as JSON" item="not json at all"`) {
		t.Errorf("log does not carry the parse failure:\n%s", out)
	}
	if !strings.Contains(out, "level=ERROR") {
		t.Errorf("parse failure was not logged at ERROR:\n%s", out)
	}
}
