package prompts

import (
	"embed"
	"slices"
	"strings"
)

// The user handbook: what noergler answers about itself when asked on a PR.
// Audience is PR users and team admins, never operators. help/faq.txt is
// generated from the dashboard's FAQ by ui/src/faqHandbook.test.ts
// (FAQ_HANDBOOK_UPDATE=1); never edit it by hand.
//
//go:embed help/*.txt
var helpFS embed.FS

// HelpTopics lists the handbook's topics in the order the overview names
// them. The faq_* topics are the blocks of help/faq.txt.
func HelpTopics() []string {
	return []string{
		"overview", "blocking_rules", "agents_md", "mentions",
		"fixes_and_conflicts", "cost", "api",
		"faq_not_reviewed", "faq_agents_md", "faq_usage",
	}
}

// HelpPlaceholders are the {name} placeholders a topic may carry, filled in
// one pass by the caller, never text/template. {api_operations} occurs in
// topic api only.
var HelpPlaceholders = []string{
	"{team}",
	"{public_url}",
	"{public_url_note}",
	"{api_docs_line}",
	"{agents_md_name}",
	"{max_blocking_rules}",
	"{max_blocking_tasks}",
	"{blocking_min_confidence}",
	"{max_pr_cost}",
	"{api_operations}",
}

const faqPrefix = "faq_"

// Help returns a topic's raw text, placeholders unfilled; false for a topic
// not in HelpTopics.
func Help(topic string) (string, bool) {
	if !slices.Contains(HelpTopics(), topic) {
		return "", false
	}
	if strings.HasPrefix(topic, faqPrefix) {
		text, ok := faqBlocks()[topic]
		return text, ok
	}
	b, err := helpFS.ReadFile("help/" + topic + ".txt")
	if err != nil {
		return "", false
	}
	return strings.TrimSpace(string(b)), true
}

// faqBlocks splits help/faq.txt on its marker lines, "=== <topic> ===".
func faqBlocks() map[string]string {
	b, err := helpFS.ReadFile("help/faq.txt")
	if err != nil {
		return nil
	}
	blocks := map[string]string{}
	var name string
	var body strings.Builder
	flush := func() {
		if name != "" {
			blocks[name] = strings.TrimSpace(body.String())
		}
		body.Reset()
	}
	for line := range strings.Lines(string(b)) {
		trimmed := strings.TrimRight(line, "\r\n")
		if strings.HasPrefix(trimmed, "=== ") && strings.HasSuffix(trimmed, " ===") {
			flush()
			name = strings.TrimSuffix(strings.TrimPrefix(trimmed, "=== "), " ===")
			continue
		}
		body.WriteString(line)
	}
	flush()
	return blocks
}
