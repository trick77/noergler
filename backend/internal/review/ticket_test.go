package review

import (
	"context"
	"errors"
	"strings"
	"testing"

	"github.com/trick77/noergler/internal/inference"
	"github.com/trick77/noergler/internal/jira"
	"github.com/trick77/noergler/internal/webhook"
)

// The prompt's ticket block had no test at all: formatTicketBlock sat at 0%
// and renderTicketContext at 22%, because no review test ever built a
// Reviewer with a Jira client. These exercise the formatter directly and then
// drive one review end to end through it.

func fullTicket() *jira.Ticket {
	return &jira.Ticket{
		Key:                "PROJ-123",
		Title:              "Add the widget",
		Description:        "A widget is needed.",
		Labels:             []string{"backend", "urgent"},
		AcceptanceCriteria: "AC1: it widgets",
		Subtasks:           []string{"PROJ-124 build it", "PROJ-125 test it"},
		URL:                "https://jira/browse/PROJ-123",
		IssueType:          "Story",
		Status:             "In Progress",
	}
}

func TestFormatTicketBlockRendersEveryField(t *testing.T) {
	got := strings.Join(formatTicketBlock(fullTicket(), "Jira ticket"), "\n")

	want := strings.Join([]string{
		"### Jira ticket: [PROJ-123](https://jira/browse/PROJ-123)",
		"**Title:** Add the widget",
		"**Type:** Story · **Status:** In Progress",
		"**Description:** A widget is needed.",
		"**Labels:** backend, urgent",
		"**Acceptance criteria:** AC1: it widgets",
		"**Subtasks:**",
		"- PROJ-124 build it",
		"- PROJ-125 test it",
	}, "\n")

	if got != want {
		t.Fatalf("ticket block\n got:\n%s\nwant:\n%s", got, want)
	}
}

// The parent is rendered first and the ticket becomes the sub-task, separated
// by a blank line.
func TestRenderTicketContextWithParent(t *testing.T) {
	parent := &jira.Ticket{Key: "PROJ-100", Title: "The epic", URL: "https://jira/browse/PROJ-100", IssueType: "Epic"}
	got := renderTicketContext(fullTicket(), parent)

	parentAt := strings.Index(got, "### Parent ticket: [PROJ-100](https://jira/browse/PROJ-100)")
	subAt := strings.Index(got, "### Sub-task: [PROJ-123](https://jira/browse/PROJ-123)")
	if parentAt != 0 {
		t.Fatalf("parent block should open the context, got:\n%s", got)
	}
	if subAt < 0 {
		t.Fatalf("no sub-task block:\n%s", got)
	}
	if !strings.Contains(got, "\n\n### Sub-task:") {
		t.Errorf("parent and sub-task should be separated by a blank line, got:\n%s", got)
	}
	if strings.Contains(got, "### Jira ticket:") {
		t.Errorf("a sub-task must not also render the lone-ticket heading:\n%s", got)
	}
}

// jiraHarness is a review harness with a Jira client attached, which no other
// review test builds.
func jiraHarness(t *testing.T, ticket, parent *jira.Ticket) *harness {
	t.Helper()
	return newHarness(t, func(h *harness) {
		h.jr = &fakeJira{ticket: ticket, parent: parent}
	})
}

// jiraPayload is prPayload with a ticket key on the branch name.
func jiraPayload(event string) *webhook.Payload {
	p := prPayload(event)
	p.PullRequest.FromRef.DisplayID = "feature/PROJ-123-the-widget"
	return p
}

// The whole point of the Jira path: the ticket reaches the model's prompt.
func TestReviewWithJiraPutsTicketInPrompt(t *testing.T) {
	h := jiraHarness(t, fullTicket(), nil)

	h.r.reviewInline(context.Background(), jiraPayload(webhook.EventOpened), false)

	if len(h.jr.Calls) != 1 || h.jr.Calls[0] != "PROJ-123" {
		t.Fatalf("expected one Jira lookup for PROJ-123, got %v", h.jr.Calls)
	}
	if len(h.llm.Reviews) != 1 {
		t.Fatalf("expected one LLM call, got %d", len(h.llm.Reviews))
	}
	prompt := h.llm.Reviews[0].Prompt
	for _, want := range []string{
		"### Jira ticket: [PROJ-123](https://jira/browse/PROJ-123)",
		"**Title:** Add the widget",
		"**Acceptance criteria:** AC1: it widgets",
	} {
		if !strings.Contains(prompt, want) {
			t.Errorf("prompt is missing %q", want)
		}
	}
}

// The summary shows only the requirements a quoted line of the shown code
// proves implemented. One the model calls unmet never shows: a PR is a
// delta, and the requirement can be met by code outside it, which is how a
// requirement met in deployment scripts the PR did not touch once read "not
// compliant".
func TestReviewWithJiraShowsOnlyProvenCompliance(t *testing.T) {
	h := jiraHarness(t, fullTicket(), nil)
	result := okResultWith()
	result.Review.ComplianceRequirements = []inference.ComplianceRequirement{
		{Requirement: "it widgets", Met: true, File: "a.go", Quote: "func new() {}"},
		{Requirement: "it sprockets", Met: false, File: "a.go", Quote: "func new() {}"},
		{Requirement: "it gizmos", Met: true, File: "a.go", Quote: "func old() {}"},
		{Requirement: "it gadgets", Met: true, File: "a.go", Quote: "func gadget() {}"},
		{Requirement: "it doodads", Met: true},
	}
	h.llm.review = result

	h.r.reviewInline(context.Background(), jiraPayload(webhook.EventOpened), false)

	if len(h.bb.Posted) != 1 {
		t.Fatalf("expected one summary comment, got %d", len(h.bb.Posted))
	}
	summary := h.bb.Posted[0].Text
	for _, want := range []string{"[PROJ-123]", "it widgets ✅"} {
		if !strings.Contains(summary, want) {
			t.Errorf("summary is missing %q, got:\n%s", want, summary)
		}
	}
	for _, unwanted := range []string{"it sprockets", "it gizmos", "it gadgets", "it doodads", "❌", "compliant"} {
		if strings.Contains(summary, unwanted) {
			t.Errorf("summary carries %q, got:\n%s", unwanted, summary)
		}
	}
}

// The PR's whole diff unreadable on a later push: what earlier pushes
// implemented went unchecked, so the summary says so instead of "none
// shown", a claim about lines nobody read.
func TestIncrementalReviewWithoutHistorySaysUnchecked(t *testing.T) {
	h := newHarness(t, func(h *harness) {
		h.jr = &fakeJira{ticket: fullTicket()}
		h.st.lastCommit, h.st.hasLast = "old1", true
		h.bb.commitDiff = sampleDiff
		h.bb.prDiffErr = errors.New("bitbucket down")
	})
	result := okResultWith()
	result.Review.ComplianceRequirements = []inference.ComplianceRequirement{
		{Requirement: "it widgets", Met: true, File: "widget.go", Quote: "func Widget() {}"},
	}
	h.llm.review = result

	h.r.reviewInline(context.Background(), jiraPayload(webhook.EventFromRefUpdated), false)

	if len(h.bb.Posted) != 1 {
		t.Fatalf("expected one summary comment, got %d", len(h.bb.Posted))
	}
	summary := h.bb.Posted[0].Text
	if !strings.Contains(summary, "Requirements not checked") || strings.Contains(summary, "No requirement shown") {
		t.Errorf("summary claims what it could not check:\n%s", summary)
	}
}

// The summary is the PR's on every push: a requirement an earlier push
// implemented stays shown on a push that never touched its file. Without the
// PR's cumulative diff the section flipped to "none shown" on every later push.
func TestIncrementalReviewKeepsComplianceFromEarlierPushes(t *testing.T) {
	h := newHarness(t, func(h *harness) {
		h.jr = &fakeJira{ticket: fullTicket()}
		h.st.lastCommit, h.st.hasLast = "old1", true
		h.bb.commitDiff = sampleDiff
		h.bb.prDiff = sampleDiff + addedFileDiff("widget.go", "func Widget() {}")
	})
	result := okResultWith()
	result.Review.ComplianceRequirements = []inference.ComplianceRequirement{
		{Requirement: "it widgets", Met: true, File: "widget.go", Quote: "func Widget() {}"},
		{Requirement: "it sprockets", Met: true, File: "widget.go", Quote: "func Sprocket() {}"},
	}
	h.llm.review = result

	h.r.reviewInline(context.Background(), jiraPayload(webhook.EventFromRefUpdated), false)

	if len(h.bb.Posted) != 1 {
		t.Fatalf("expected one summary comment, got %d", len(h.bb.Posted))
	}
	summary := h.bb.Posted[0].Text
	if !strings.Contains(summary, "it widgets ✅") {
		t.Errorf("summary lost the earlier push's requirement:\n%s", summary)
	}
	if strings.Contains(summary, "it sprockets") {
		t.Errorf("summary shows a requirement no line of the PR proves:\n%s", summary)
	}
}

// A Jira failure is not a review failure: the review proceeds without a
// ticket block and the summary says the check was skipped, not "no ticket".
func TestReviewContinuesWhenJiraFails(t *testing.T) {
	h := newHarness(t, func(h *harness) {
		h.jr = &fakeJira{err: errors.New("jira is down")}
	})

	h.r.reviewInline(context.Background(), jiraPayload(webhook.EventOpened), false)

	if len(h.jr.Calls) != 1 {
		t.Fatalf("expected the lookup to be attempted, got %v", h.jr.Calls)
	}
	if len(h.llm.Reviews) != 1 {
		t.Fatalf("review should proceed without the ticket, got %d LLM calls", len(h.llm.Reviews))
	}
	if strings.Contains(h.llm.Reviews[0].Prompt, "### Jira ticket") {
		t.Error("prompt carries a ticket block after a failed lookup")
	}
	if !strings.Contains(h.llm.Reviews[0].Prompt, jiraUnavailableNote) {
		t.Error("prompt does not tell the model Jira was unavailable")
	}
	if len(h.bb.Posted) != 1 {
		t.Fatalf("expected the summary to be posted anyway, got %d", len(h.bb.Posted))
	}
	summary := h.bb.Posted[0].Text
	if !strings.Contains(summary, "Ticket-Prüfung übersprungen") && !strings.Contains(summary, "ticket check skipped") {
		t.Errorf("summary does not say the ticket check was skipped:\n%s", summary)
	}
	if strings.Contains(summary, "Kein Ticket") || strings.Contains(summary, "No ticket found") {
		t.Errorf("summary claims no ticket while Jira was down:\n%s", summary)
	}
}
