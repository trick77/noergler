package review

import (
	"bytes"
	"log/slog"
	"testing"

	"github.com/trick77/ship/kit/logging"
)

// capturingReviewer is a Reviewer whose log output can be read back.
func capturingReviewer(t *testing.T) (*Reviewer, *bytes.Buffer) {
	t.Helper()
	return capturingReviewerWith(t, newFakeBitbucket())
}

// capturingReviewerWith is capturingReviewer on a fake the test keeps: New
// wraps the client, so the Reviewer's own handle is not the fake.
func capturingReviewerWith(t *testing.T, bb *fakeBitbucket) (*Reviewer, *bytes.Buffer) {
	t.Helper()
	log, buf := ecsLog()
	r := New(Options{
		TeamSlug:  "payments",
		Bitbucket: bb,
		Log:       log,
	})
	return r, buf
}

// ecsLog is a logger as the server's, with what ctx binds (pr_tag) on every
// line, and its output.
func ecsLog() (*slog.Logger, *bytes.Buffer) {
	var buf bytes.Buffer
	return slog.New(logging.NewECSHandler(&buf, slog.LevelDebug, "noergler", "test", nil)), &buf
}
