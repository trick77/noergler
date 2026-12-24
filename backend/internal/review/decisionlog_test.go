package review

import (
	"bytes"
	"context"
	"fmt"
	"log/slog"
	"strings"
	"testing"

	"github.com/trick77/noergler/internal/store"
	"github.com/trick77/noergler/internal/webhook"
)

// reviewLogs runs one review of an opened PR and returns its log.
func reviewLogs(t *testing.T, tweak func(*harness), payload *webhook.Payload) string {
	t.Helper()
	h := newHarness(t, tweak)
	var buf bytes.Buffer
	h.r.log = slog.New(slog.NewTextHandler(&buf, nil))
	if payload == nil {
		payload = prPayload(webhook.EventOpened)
	}
	h.r.reviewInline(context.Background(), payload, false)
	return buf.String()
}

func wantLogged(t *testing.T, logs string, wants ...string) {
	t.Helper()
	for _, want := range wants {
		if !strings.Contains(logs, want) {
			t.Errorf("log lacks %q:\n%s", want, logs)
		}
	}
}

// Each of these changes what a run reviews or posts. None left a log line:
// a finding the model raised could vanish, a file could go unreviewed and a
// verdict could change with nothing to say so.
func TestSilentDecisionsAreLogged(t *testing.T) {
	t.Run("a finding an earlier run already posted", func(t *testing.T) {
		logs := reviewLogs(t, func(h *harness) {
			h.st.existing = []store.Finding{{FilePath: "a.go", LineNumber: 2, Severity: "issue", CommentText: "old"}}
			h.llm.review = okResultWith(finding("a.go", 2, "issue", "again"))
		}, nil)
		wantLogged(t, logs, `msg="finding already posted by an earlier run, not posted again" file=a.go line=2 severity=issue`)
	})

	t.Run("a finding over the comment cap", func(t *testing.T) {
		h := newHarness(t, func(h *harness) {
			h.llm.review = okResultWith(finding("a.go", 2, "suggestion", "minor"), finding("a.go", 2, "issue", "major"))
		})
		h.r.cfg.MaxComments = 1
		var buf bytes.Buffer
		h.r.log = slog.New(slog.NewTextHandler(&buf, nil))
		h.r.reviewInline(context.Background(), prPayload(webhook.EventOpened), false)
		wantLogged(t, buf.String(), `msg="finding over the comment cap, not posted" file=a.go line=2 severity=suggestion limit=1`)
		if strings.Count(buf.String(), "finding over the comment cap") != 1 {
			t.Errorf("the kept finding was logged as cut:\n%s", buf.String())
		}
	})

	t.Run("a verdict lowered after validation", func(t *testing.T) {
		logs := reviewLogs(t, func(h *harness) {
			invented := finding("a.go", 2, "issue", "invented")
			invented.Evidence = []string{"func missing() {}"}
			res := okResultWith(invented)
			res.Review.Summary.VerdictDecision = "request_changes"
			h.llm.review = res
		}, nil)
		wantLogged(t, logs, `msg="verdict changed to match the PR summary's list" model_verdict=request_changes verdict=approve earlier_open=0 new=0 dropped=1`)
	})

	t.Run("previously posted findings trimmed from the prompt", func(t *testing.T) {
		logs := reviewLogs(t, func(h *harness) {
			for i := 0; i <= maxPreviouslyPostedFindings; i++ {
				h.st.existing = append(h.st.existing, store.Finding{
					FilePath: fmt.Sprintf("f%02d.go", i), LineNumber: i + 1, Severity: "issue", CommentText: "short",
				})
			}
		}, nil)
		wantLogged(t, logs, fmt.Sprintf(`msg="previously posted findings trimmed, closed then oldest dropped" shown=%d count=%d `,
			maxPreviouslyPostedFindings, maxPreviouslyPostedFindings+1))
	})

	t.Run("no Jira key on the branch", func(t *testing.T) {
		logs := reviewLogs(t, func(h *harness) { h.jr = &fakeJira{} }, nil)
		wantLogged(t, logs, `msg="no Jira key in branch or title, reviewing without ticket context" source_branch=feature/thing`)
	})

	t.Run("a Jira key that resolves to no ticket", func(t *testing.T) {
		p := prPayload(webhook.EventOpened)
		p.PullRequest.FromRef.DisplayID = "feature/ABC-123-thing"
		logs := reviewLogs(t, func(h *harness) { h.jr = &fakeJira{} }, p)
		wantLogged(t, logs, `msg="Jira ticket not readable, reviewing without ticket context" ticket=ABC-123`)
	})

	t.Run("files skipped as non-reviewable are named", func(t *testing.T) {
		logs := reviewLogs(t, func(h *harness) {
			h.bb.prDiff = sampleDiff + addedFileDiff("go.sum", "example.com/mod v1.0.0 h1:hash")
		}, nil)
		wantLogged(t, logs, `msg="files skipped as binary/non-reviewable" count=1 paths=go.sum`,
			`msg="diff read" files=2 reviewable_files=1 skipped=1`)
	})

	t.Run("files compression leaves unreviewed are named", func(t *testing.T) {
		logs := reviewLogs(t, func(h *harness) {
			h.llm.budget = 400
			h.bb.prDiff = sampleDiff + addedFileDiff("big.go", strings.Repeat("y", 4_000))
		}, nil)
		wantLogged(t, logs, `msg="files over the token budget are NOT reviewed, named to the model only" count=1 budget_tokens=400 paths=big.go`)
	})
}
