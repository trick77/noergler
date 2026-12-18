package prompts

import (
	"regexp"
	"slices"
	"strings"
	"testing"

	"github.com/trick77/noergler/internal/tokens"
)

func helpTopic(t *testing.T, topic string) string {
	t.Helper()
	text, ok := Help(topic)
	if !ok {
		t.Fatalf("topic %q does not resolve", topic)
	}
	return text
}

func TestHelpTopicsResolve(t *testing.T) {
	for _, topic := range HelpTopics() {
		if strings.TrimSpace(helpTopic(t, topic)) == "" {
			t.Errorf("topic %q is empty", topic)
		}
	}
	for _, unknown := range []string{"", "nope", "faq", "faq_nope", "../prompts", "review"} {
		if _, ok := Help(unknown); ok {
			t.Errorf("Help(%q) resolved, want false", unknown)
		}
	}
}

// A tool result has a hard cap of 1500 tokens; a hand-written topic stays
// well under it so the filled placeholders still fit.
func TestHelpTopicSize(t *testing.T) {
	counter, err := tokens.New()
	if err != nil {
		t.Fatal(err)
	}
	for _, topic := range HelpTopics() {
		n := counter.Count(helpTopic(t, topic))
		limit := 1500
		if !strings.HasPrefix(topic, faqPrefix) {
			limit = 500
		}
		t.Logf("%s: %d tokens", topic, n)
		if n > limit {
			t.Errorf("topic %q is %d tokens, limit %d", topic, n, limit)
		}
	}
}

func TestHelpPlaceholders(t *testing.T) {
	re := regexp.MustCompile(`\{[a-z_]+\}`)
	for _, topic := range HelpTopics() {
		for _, p := range re.FindAllString(helpTopic(t, topic), -1) {
			if !slices.Contains(HelpPlaceholders, p) {
				t.Errorf("topic %q has unknown placeholder %s", topic, p)
			}
			if p == "{api_operations}" && topic != "api" {
				t.Errorf("topic %q has {api_operations}, only api may", topic)
			}
		}
	}
	if !strings.Contains(helpTopic(t, "api"), "{api_operations}") {
		t.Error("topic api lacks {api_operations}")
	}
}

func TestHelpBlockingRules(t *testing.T) {
	text := helpTopic(t, "blocking_rules")
	for _, want := range []string{"- [blocking]", "{max_blocking_rules}", "{max_blocking_tasks}", "{blocking_min_confidence}"} {
		if !strings.Contains(text, want) {
			t.Errorf("blocking_rules lacks %q", want)
		}
	}
}

func TestHelpAPI(t *testing.T) {
	text := helpTopic(t, "api")
	for _, want := range []string{
		`curl -sS -X PUT {public_url}/teams/{team}/settings -H "Authorization: Bearer $SECRET" -H 'Content-Type: application/json' -d '{…}'`,
		"$SECRET",
		"{public_url_note}",
		"{api_docs_line}",
	} {
		if !strings.Contains(text, want) {
			t.Errorf("api lacks %q", want)
		}
	}
}

func TestHelpOverviewNamesEveryTopic(t *testing.T) {
	text := helpTopic(t, "overview")
	for _, topic := range HelpTopics() {
		if topic != "overview" && !strings.Contains(text, topic) {
			t.Errorf("overview does not name topic %q", topic)
		}
	}
}

// The handbook is for PR users and team admins: no operator configuration,
// no secrets, no internal hosts.
func TestHelpHasNoOperatorDetails(t *testing.T) {
	envVar := regexp.MustCompile(`\b[A-Z][A-Z0-9]*_[A-Z0-9_]+\b`)
	for _, topic := range HelpTopics() {
		text := strings.ReplaceAll(helpTopic(t, topic), "$NOERGLER_URL", "")
		if m := envVar.FindString(text); m != "" {
			t.Errorf("topic %q names %q, which looks like an env var", topic, m)
		}
		lower := strings.ToLower(text)
		for _, banned := range []string{"riptide", "litellm", "gateway host"} {
			if strings.Contains(lower, banned) {
				t.Errorf("topic %q mentions %q", topic, banned)
			}
		}
	}
}
