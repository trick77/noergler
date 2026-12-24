package review

import (
	"bytes"
	"context"
	"errors"
	"log/slog"
	"slices"
	"strings"
	"testing"

	"github.com/trick77/noergler/internal/inference"
	"github.com/trick77/noergler/internal/store"
	"github.com/trick77/noergler/internal/webhook"
)

// Every review logs and records its blocking rules, none found included,
// with how the target's rules file read: "my rule does not block" starts
// there.
func TestBlockingRulesAreLoggedNoneIncluded(t *testing.T) {
	for name, c := range map[string]struct {
		setup func(h *harness)
		log   string
		read  string
		rules int
	}{
		"found": {func(*harness) {}, `msg="blocking rules read" count=1 root_count=1 nested_count=0 rules_file=AGENTS.md branch=master root_read=ok`, rootOK, 1},
		"none marked": {func(h *harness) { h.bb.files["master:AGENTS.md"] = "# Rules\n- Be terse.\n" },
			`msg="blocking rules read" count=0 root_count=0 nested_count=0 rules_file=AGENTS.md branch=master root_read=ok`, rootOK, 0},
		"missing": {func(h *harness) { delete(h.bb.files, "master:AGENTS.md") },
			`msg="blocking rules read" count=0 root_count=0 nested_count=0 rules_file=AGENTS.md branch=master root_read=missing`, rootMissing, 0},
		"unreadable": {func(h *harness) { h.bb.fileErr["master:AGENTS.md"] = errors.New("boom") },
			`msg="blocking rules read" count=0 root_count=0 nested_count=0 rules_file=AGENTS.md branch=master root_read=unreadable`, rootUnreadable, 0},
	} {
		t.Run(name, func(t *testing.T) {
			h := blockingHarness(t)
			c.setup(h)
			var logs bytes.Buffer
			h.r.log = slog.New(slog.NewTextHandler(&logs, nil))

			h.r.reviewInline(context.Background(), prPayload(webhook.EventOpened), false)

			if !strings.Contains(logs.String(), c.log) {
				t.Errorf("log lacks %q:\n%s", c.log, logs.String())
			}
			b := decodeDetail(t, h).Blocking
			if b == nil || b.Branch != "master" || b.RootRead != c.read || len(b.Rules) != c.rules || b.Claims == nil {
				t.Errorf("record = %+v, want branch master, read %s, %d rule(s), claims not null", b, c.read, c.rules)
			}
		})
	}
}

// The run page's record holds each rule and every claim the model made,
// whatever became of it: posted, cut by the comment cap, dropped by
// validation.
func TestBlockingClaimsAreRecorded(t *testing.T) {
	task := marked("B1", 95, "controller runs SQL")
	weak := marked("B1", 85, "maybe SQL")
	invented := marked("B9", 95, "invented")
	invented.Evidence = []string{"func missing() {}"}
	h := blockingHarness(t, task, weak, invented)
	h.r.cfg.MaxComments = 1

	h.r.reviewInline(context.Background(), prPayload(webhook.EventOpened), false)

	b := decodeDetail(t, h).Blocking
	if b == nil {
		t.Fatal("no blocking record")
	}
	if want := []store.BlockingRuleFact{{ID: "B1", Text: "No SQL in controllers."}}; !slices.Equal(b.Rules, want) {
		t.Errorf("rules = %+v, want %+v", b.Rules, want)
	}
	got := map[string]store.BlockingClaimFact{}
	for _, c := range b.Claims {
		got[c.Posted] = c
	}
	for posted, want := range map[string]struct {
		rule, text string
		outcome    inference.BlockingOutcome
		conf       int
	}{
		"posted":  {"B1", "No SQL in controllers.", inference.BlockingTask, 95},
		"cut":     {"B1", "No SQL in controllers.", inference.BlockingConfidence, 85},
		"dropped": {"B9", "", inference.BlockingUnknownRule, 95},
	} {
		c, ok := got[posted]
		if !ok || c.Rule != want.rule || c.RuleText != want.text || c.Outcome != string(want.outcome) ||
			c.Confidence == nil || *c.Confidence != want.conf || c.File != "a.go" || c.Severity != "issue" {
			t.Errorf("%s claim = %+v (found %v), want %+v", posted, c, ok, want)
		}
	}
	if len(b.Claims) != 3 {
		t.Errorf("claims = %+v, want 3", b.Claims)
	}
}

// A run the model never answered records its rules but no claims (null),
// so the page never says the model tied nothing to a rule.
func TestUnansweredRunRecordsNoClaims(t *testing.T) {
	h := blockingHarness(t)
	h.llm.review = inference.ReviewResult{Outcome: inference.OutcomeUnparseable,
		Review: inference.ParsedReview{Summary: inference.NewReviewSummary()}, Raw: "garbage"}

	h.r.reviewInline(context.Background(), prPayload(webhook.EventOpened), false)

	b := decodeDetail(t, h).Blocking
	if b == nil || len(b.Rules) != 1 || b.Claims != nil {
		t.Errorf("record = %+v, want the rule and claims null", b)
	}
}

// A repeat's claim is settled as a posted one would be: with tasks off it
// is no task on the page either.
func TestRepeatClaimWithTasksOffIsNoTask(t *testing.T) {
	h := blockingHarness(t, marked("B1", 95, "controller runs SQL"))
	earlierTask(h, "No SQL in controllers.")
	h.r.teamTasks.Store(false)

	h.r.reviewInline(context.Background(), prPayload(webhook.EventOpened), false)

	b := decodeDetail(t, h).Blocking
	if b == nil || len(b.Claims) != 1 || b.Claims[0].Posted != "repeat" ||
		b.Claims[0].Outcome != string(inference.BlockingTasksOff) {
		t.Errorf("record = %+v, want one repeat claim, tasks off", b)
	}
}

// A nested file's rule names the file it came from.
func TestNestedBlockingRuleIsRecordedWithItsFile(t *testing.T) {
	h := nestedBlockingHarness(t, markedAt("services/pay/a.go", "B2"))

	h.r.reviewInline(context.Background(), prPayload(webhook.EventOpened), false)

	b := decodeDetail(t, h).Blocking
	if b == nil || len(b.Rules) != 2 {
		t.Fatalf("record = %+v, want two rules", b)
	}
	if r := b.Rules[1]; r.Dir != "services/pay/" || r.Path != "services/pay/AGENTS.md" {
		t.Errorf("nested rule = %+v, want its directory and file", r)
	}
	if b.Rules[0].Path != "" {
		t.Errorf("root rule = %+v: the root's has no path", b.Rules[0])
	}
}
