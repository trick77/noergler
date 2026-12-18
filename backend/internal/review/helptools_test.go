package review

import (
	"context"
	"encoding/json"
	"os"
	"reflect"
	"regexp"
	"slices"
	"strconv"
	"strings"
	"testing"
	"time"

	"github.com/getkin/kin-openapi/openapi3"
	spec "github.com/trick77/noergler/api"
	"github.com/trick77/noergler/internal/inference"
	"github.com/trick77/noergler/internal/prompts"
	"github.com/trick77/noergler/internal/store"
	"github.com/trick77/noergler/internal/tokens"
)

func helpHarness(t *testing.T, publicURL string) *harness {
	t.Helper()
	h := newHarness(t, nil)
	h.r.publicURL = publicURL
	return h
}

func callTool(t *testing.T, h *harness, name, args string) string {
	t.Helper()
	return toolByName(t, h, testAsk("alice", "how does this work?"), name)(args)
}

func decodeTool(t *testing.T, out string) map[string]any {
	t.Helper()
	var v map[string]any
	if err := json.Unmarshal([]byte(out), &v); err != nil {
		t.Fatalf("not JSON: %v\n%s", err, out)
	}
	return v
}

func helpText(t *testing.T, h *harness, topic string) string {
	t.Helper()
	v := decodeTool(t, callTool(t, h, "noergler_help", `{"topic":"`+topic+`"}`))
	text, _ := v["text"].(string)
	if v["error"] != nil || text == "" || v["topic"] != topic {
		t.Fatalf("noergler_help %s = %v", topic, v)
	}
	return text
}

// specDoc is the published contract, read independently of the tool.
func specDoc(t *testing.T) *openapi3.T {
	t.Helper()
	loader := openapi3.NewLoader()
	loader.IsExternalRefsAllowed = false
	doc, err := loader.LoadFromData(spec.OpenAPISpec)
	if err != nil {
		t.Fatal(err)
	}
	return doc
}

// specOps is every operation of the contract as "METHOD /path".
func specOps(t *testing.T) map[string]*openapi3.Operation {
	t.Helper()
	ops := map[string]*openapi3.Operation{}
	for path, item := range specDoc(t).Paths.Map() {
		for method, op := range item.Operations() {
			ops[strings.ToUpper(method)+" "+path] = op
		}
	}
	if len(ops) == 0 {
		t.Fatal("the spec has no operations")
	}
	return ops
}

func sortedKeys[V any](m map[string]V) []string {
	keys := make([]string, 0, len(m))
	for k := range m {
		keys = append(keys, k)
	}
	slices.Sort(keys)
	return keys
}

var placeholderRE = regexp.MustCompile(`\{[a-z_]+\}`)

func TestNoerglerHelpBlockingRules(t *testing.T) {
	h := helpHarness(t, "")
	text := helpText(t, h, "blocking_rules")
	for _, want := range []string{
		"- [blocking]",
		"At most " + strconv.Itoa(inference.MaxBlockingRules) + " marked rules",
		"At most " + strconv.Itoa(inference.MaxBlockingTasks) + " tasks",
		"at least " + strconv.Itoa(inference.BlockingMinConfidence),
	} {
		if !strings.Contains(text, want) {
			t.Errorf("blocking_rules lacks %q:\n%s", want, text)
		}
	}
}

// Every placeholder is filled; the only braces left are the path templates
// of the operation list, which api_reference takes as ids.
func TestNoerglerHelpFillsEveryPlaceholder(t *testing.T) {
	ops := sortedKeys(specOps(t))
	for _, publicURL := range []string{"", "https://noergler.example.com"} {
		h := helpHarness(t, publicURL)
		h.r.SetAgentsMDName("REVIEW.md")
		for _, topic := range prompts.HelpTopics() {
			text := helpText(t, h, topic)
			for _, op := range ops {
				text = strings.ReplaceAll(text, op, "")
			}
			if m := placeholderRE.FindString(text); m != "" {
				t.Errorf("url %q topic %s: unfilled %s", publicURL, topic, m)
			}
		}
		if text := helpText(t, h, "agents_md"); !strings.Contains(text, "REVIEW.md at the repository root") ||
			!strings.Contains(text, "/teams/payments/settings") {
			t.Errorf("agents_md not filled with the team's values:\n%s", text)
		}
		// Money as the mention prompt shows it: dollars, two decimals.
		for _, topic := range []string{"cost", "overview"} {
			if text := helpText(t, h, topic); !strings.Contains(text, "cost cap of $5.00") || strings.Contains(text, "USD") {
				t.Errorf("%s lacks the cap as $5.00:\n%s", topic, text)
			}
		}
	}
	out := callTool(t, helpHarness(t, ""), "noergler_help", `{"topic":"weather"}`)
	if v := decodeTool(t, out); v["error"] == nil || !strings.Contains(out, `"blocking_rules"`) {
		t.Errorf("unknown topic: %s", out)
	}
	if out := callTool(t, helpHarness(t, ""), "noergler_help", `{}`); !strings.Contains(out, `"error"`) || !strings.Contains(out, `"overview"`) {
		t.Errorf("missing topic: %s", out)
	}
}

// The handbook leaves with the instance URL at most: no operator
// configuration, no internal host, no invented address.
func TestNoerglerHelpKeepsOperatorDetailsOut(t *testing.T) {
	envVar := regexp.MustCompile(`\b[A-Z][A-Z0-9]*_[A-Z0-9_]+\b`)
	const known = "https://noergler.example.com"
	for _, publicURL := range []string{"", known} {
		h := helpHarness(t, publicURL)
		for _, topic := range prompts.HelpTopics() {
			raw, _ := prompts.Help(topic)
			text := helpText(t, h, topic)
			if m := envVar.FindString(strings.ReplaceAll(text, noURL, "")); m != "" {
				t.Errorf("url %q topic %s names %q", publicURL, topic, m)
			}
			lower := strings.ToLower(text)
			for _, banned := range []string{"riptide", "litellm", "gateway.internal"} {
				if strings.Contains(lower, banned) {
					t.Errorf("url %q topic %s mentions %q", publicURL, topic, banned)
				}
			}
			if publicURL == "" {
				if strings.Contains(text, "/api/docs") || strings.Contains(text, "http") {
					t.Errorf("topic %s links somewhere without a known URL:\n%s", topic, text)
				}
				if strings.Contains(raw, "{public_url}") && !strings.Contains(text, noURL) {
					t.Errorf("topic %s lacks %s:\n%s", topic, noURL, text)
				}
				continue
			}
			if strings.Contains(text, noURL) {
				t.Errorf("topic %s says %s though the URL is known", topic, noURL)
			}
			if strings.Contains(raw, "{api_docs_line}") && !strings.Contains(text, known+"/api/docs") {
				t.Errorf("topic %s lacks the docs link:\n%s", topic, text)
			}
		}
	}
}

// The FAQ topics answer every skip reason pr_status can report, and carry
// every question of the dashboard's FAQ.
func TestNoerglerHelpCoversTheFAQ(t *testing.T) {
	h := helpHarness(t, "")
	var faq strings.Builder
	for _, topic := range prompts.HelpTopics() {
		if strings.HasPrefix(topic, "faq_") {
			faq.WriteString(helpText(t, h, topic) + "\n")
		}
	}
	for _, r := range allSkipReasons {
		// repo_not_claimed is not in the dashboard's FAQ; pr_status can
		// still report it.
		if r == SkipNone || r == SkipRepoNotClaimed {
			continue
		}
		if !strings.Contains(faq.String(), string(r)+",") {
			t.Errorf("the FAQ topics lack skip reason %s", r)
		}
	}
	raw, err := os.ReadFile("../prompts/help/faq.txt")
	if err != nil {
		t.Fatal(err)
	}
	n := 0
	for line := range strings.Lines(string(raw)) {
		if q := strings.TrimSpace(line); strings.HasPrefix(q, "Q: ") {
			n++
			if !strings.Contains(faq.String(), q) {
				t.Errorf("the FAQ topics lack %q", q)
			}
		}
	}
	if n == 0 {
		t.Error("faq.txt has no questions")
	}
}

func TestNoerglerHelpAPIListsTheSpec(t *testing.T) {
	text := helpText(t, helpHarness(t, ""), "api")
	listed := map[string]bool{}
	for _, m := range regexp.MustCompile(`(?m)^([A-Z]+ /\S*): \S`).FindAllStringSubmatch(text, -1) {
		listed[m[1]] = true
	}
	if got, want := sortedKeys(listed), sortedKeys(specOps(t)); !reflect.DeepEqual(got, want) {
		t.Errorf("topic api lists %v, the spec has %v", got, want)
	}
}

// schemaProps is every property name under s, nested and $ref'd ones
// included.
func schemaProps(s *openapi3.SchemaRef, seen map[*openapi3.Schema]bool, out map[string]bool) {
	if s == nil || s.Value == nil || seen[s.Value] {
		return
	}
	seen[s.Value] = true
	for name, p := range s.Value.Properties {
		out[name] = true
		schemaProps(p, seen, out)
	}
	schemaProps(s.Value.Items, seen, out)
	for _, list := range []openapi3.SchemaRefs{s.Value.OneOf, s.Value.AnyOf, s.Value.AllOf} {
		for _, alt := range list {
			schemaProps(alt, seen, out)
		}
	}
}

func TestAPIReferenceCoversEveryOperation(t *testing.T) {
	doc := specDoc(t)
	ops := specOps(t)
	h := helpHarness(t, "https://noergler.example.com")
	envVar := regexp.MustCompile(`\b[A-Z][A-Z0-9]*_[A-Z0-9_]+\b`)

	for id, op := range ops {
		path := strings.SplitN(id, " ", 2)[1]
		for _, part := range []string{"request", "responses"} {
			v := decodeTool(t, callTool(t, h, "api_reference", `{"operation":"`+id+`","part":"`+part+`"}`))
			text, _ := v["text"].(string)
			if v["error"] != nil || text == "" || v["team"] != "payments" || v["base_url"] != "https://noergler.example.com" ||
				v["operation"] != id || v["part"] != part {
				t.Fatalf("%s %s = %v", id, part, v)
			}
			if m := envVar.FindString(text); m != "" {
				t.Errorf("%s %s names %q", id, part, m)
			}
			if part == "responses" {
				for _, code := range sortedKeys(op.Responses.Map()) {
					if !regexp.MustCompile(`(?m)^` + regexp.QuoteMeta(code) + `[ :]`).MatchString(text) {
						t.Errorf("%s responses lack %s:\n%s", id, code, text)
					}
				}
				continue
			}
			if !strings.Contains(text, "bearer") {
				t.Errorf("%s request lacks the bearer authentication:\n%s", id, text)
			}
			params := append(openapi3.Parameters{}, doc.Paths.Find(path).Parameters...)
			for _, p := range append(params, op.Parameters...) {
				if !regexp.MustCompile(`(?m)^\s+` + regexp.QuoteMeta(p.Value.Name) + ` \(`).MatchString(text) {
					t.Errorf("%s request lacks parameter %s:\n%s", id, p.Value.Name, text)
				}
			}
			props := map[string]bool{}
			if op.RequestBody != nil {
				for _, media := range op.RequestBody.Value.Content {
					schemaProps(media.Schema, map[*openapi3.Schema]bool{}, props)
				}
			}
			for name := range props {
				if !regexp.MustCompile(`(?m)^\s+` + regexp.QuoteMeta(name) + `: `).MatchString(text) {
					t.Errorf("%s request lacks field %s:\n%s", id, name, text)
				}
			}
		}
	}

	// The default part is the request; no base_url without a known URL.
	v := decodeTool(t, callTool(t, helpHarness(t, ""), "api_reference", `{"operation":"PUT /teams/{team}/settings"}`))
	if _, ok := v["base_url"]; ok || v["part"] != "request" || v["team"] != "payments" {
		t.Errorf("no URL: %v", v)
	}
	// Without it, every request says what stands for the host, and no
	// part names one.
	noURLHarness := helpHarness(t, "")
	for id := range ops {
		for _, part := range []string{"request", "responses"} {
			v := decodeTool(t, callTool(t, noURLHarness, "api_reference", `{"operation":"`+id+`","part":"`+part+`"}`))
			text, _ := v["text"].(string)
			if _, ok := v["base_url"]; ok || text == "" {
				t.Errorf("%s %s without a URL: %v", id, part, v)
			}
			if strings.Contains(text, "http") {
				t.Errorf("%s %s names a host without a known URL:\n%s", id, part, text)
			}
			if part == "request" && !strings.Contains(text, noURLNote) {
				t.Errorf("%s request lacks %q:\n%s", id, noURLNote, text)
			}
		}
	}
	if text, _ := decodeTool(t, callTool(t, h, "api_reference", `{"operation":"PUT /teams/{team}/settings"}`))["text"].(string); strings.Contains(text, noURL) {
		t.Errorf("request says %s though the URL is known:\n%s", noURL, text)
	}
	out := callTool(t, h, "api_reference", `{"operation":"GET /weather"}`)
	if v := decodeTool(t, out); v["error"] == nil || !strings.Contains(out, "PUT /teams/{team}/settings") {
		t.Errorf("unknown operation: %s", out)
	}
	if v := decodeTool(t, callTool(t, h, "api_reference", `{"operation":"PUT /teams/{team}/settings","part":"all"}`)); v["error"] == nil {
		t.Errorf("unknown part: %v", v)
	}

	// The enum offered is the spec's operations.
	var enum []string
	for _, tool := range h.r.mentionTools(testAsk("alice", "?")) {
		if tool.Name == "api_reference" {
			for _, e := range tool.Parameters["properties"].(map[string]any)["operation"].(map[string]any)["enum"].([]any) {
				enum = append(enum, e.(string))
			}
		}
	}
	slices.Sort(enum)
	if want := sortedKeys(ops); !reflect.DeepEqual(enum, want) {
		t.Errorf("api_reference enum = %v, spec %v", enum, want)
	}
}

// Every result of the three tools stays under the 1500-token cap, whole.
func TestHelpToolResultsFit(t *testing.T) {
	counter, err := tokens.New()
	if err != nil {
		t.Fatal(err)
	}
	const limit = 1500
	// With and without a public URL: without, the request part carries the
	// placeholder note instead.
	for _, publicURL := range []string{"https://noergler.platform-engineering.example-corporation.internal", ""} {
		h := helpHarness(t, publicURL)
		h.r.TeamSlug = "platform-engineering-payments-backend"
		h.r.SetAgentsMDName("REVIEW-GUIDELINES.md")
		cost := int64(123_456_789_012)
		h.st.teamTotals = map[string]store.Totals{h.r.TeamSlug: {Runs: 123456, Unpriced: 1234, CostNanoUSD: &cost}}
		h.st.teamPRs = map[string]int{h.r.TeamSlug: 98765}

		largest := map[string]int{}
		check := func(tool, args string) {
			out := callTool(t, h, tool, args)
			if strings.Contains(out, `"error"`) {
				t.Errorf("url %q %s %s: %s", publicURL, tool, args, out)
			}
			n := counter.Count(out)
			if n > largest[tool] {
				largest[tool] = n
				t.Logf("url %q %s %s: %d tokens", publicURL, tool, args, n)
			}
			if n > limit {
				t.Errorf("url %q %s %s is %d tokens, limit %d", publicURL, tool, args, n, limit)
			}
		}
		for _, topic := range prompts.HelpTopics() {
			check("noergler_help", `{"topic":"`+topic+`"}`)
		}
		for _, id := range sortedKeys(specOps(t)) {
			for _, part := range []string{"request", "responses"} {
				check("api_reference", `{"operation":"`+id+`","part":"`+part+`"}`)
			}
		}
		for _, days := range teamCostDays {
			check("team_cost", `{"days":`+strconv.Itoa(days)+`}`)
		}
	}
}

// The redacted env var names leave grammatical sentences.
func TestAPIReferenceRedactsEnvNamesGrammatically(t *testing.T) {
	h := helpHarness(t, "https://noergler.example.com")
	var all strings.Builder
	for _, id := range sortedKeys(specOps(t)) {
		for _, part := range []string{"request", "responses"} {
			text, _ := decodeTool(t, callTool(t, h, "api_reference", `{"operation":"`+id+`","part":"`+part+`"}`))["text"].(string)
			all.WriteString(text + "\n")
		}
	}
	text := all.String()
	// The two fields whose descriptions name an env var, as the model reads
	// them.
	for field, want := range map[string]string{
		"ignore_author_globs": "Set by the noergler admin, not by the team API; no team can lift them.",
		"create_tasks":        "An instance-wide admin setting gates it: off there, no team gets a task.",
	} {
		line := regexp.MustCompile(`(?m)^\s+` + field + `: .*$`).FindString(text)
		t.Logf("%s", strings.TrimSpace(line))
		if !strings.Contains(line, want) {
			t.Errorf("%s reads %q, want it to contain %q", field, line, want)
		}
	}
	for _, broken := range []string{"instance's an", "(an instance", "an admin setting"} {
		if strings.Contains(text, broken) {
			t.Errorf("a redaction left %q", broken)
		}
	}
	for in, want := range map[string]string{
		"Set by the noergler admin\n(REVIEW_IGNORE_AUTHOR_GLOBS), not by the team API.": "Set by the noergler admin, not by the team API.",
		"The instance's\n`REVIEW_CREATE_TASKS` gates it.":                               "An instance-wide admin setting gates it.",
		"Off where the instance's `REVIEW_X` is.":                                       "Off where an instance-wide admin setting is.",
		"Read REVIEW_X first.":                                                          "Read an instance-wide admin setting first.",
	} {
		if got := flow(in); got != want {
			t.Errorf("flow(%q) = %q, want %q", in, got, want)
		}
	}
}

func TestTeamCostIsTheAskersTeam(t *testing.T) {
	now := time.Date(2026, 12, 18, 15, 30, 0, 0, time.UTC)
	costA, costB := int64(12_345_678_901), int64(98_765_000_000)
	setup := func(publicURL string) *harness {
		h := helpHarness(t, publicURL)
		h.r.now = func() time.Time { return now }
		h.st.teamTotals = map[string]store.Totals{
			"payments": {Runs: 17, Unpriced: 2, CostNanoUSD: &costA},
			"billing":  {Runs: 431, Unpriced: 55, CostNanoUSD: &costB},
		}
		h.st.teamPRs = map[string]int{"payments": 9, "billing": 77}
		return h
	}

	for _, days := range teamCostDays {
		h := setup("https://noergler.example.com")
		out := callTool(t, h, "team_cost", `{"days":`+strconv.Itoa(days)+`}`)
		since := store.DaysWindowStart(now, days)
		want := `{"team":"payments","days":` + strconv.Itoa(days) + `,"since":"` + since.Format(time.RFC3339) +
			`","cost_usd":"12.346","review_runs":17,"unpriced_runs":2,"reviewed_prs":9,` +
			`"dashboard_url":"https://noergler.example.com/metrics?days=` + strconv.Itoa(days) + `&team=payments"}`
		if out != want {
			t.Errorf("days %d:\n got %s\nwant %s", days, out, want)
		}
		for _, b := range []string{"billing", "98.765", "431", "55", "77"} {
			if strings.Contains(out, b) {
				t.Errorf("team_cost leaks team B's %q: %s", b, out)
			}
		}
		if len(h.st.CostSince) == 0 {
			t.Fatal("the store was not asked")
		}
		for _, s := range h.st.CostSince {
			if !s.Equal(since) {
				t.Errorf("days %d: store asked from %v, want %v", days, s, since)
			}
		}
	}

	// Default 30, no URL: no link; the key set is the allowlist.
	h := setup("")
	for _, args := range []string{`{}`, ``} {
		v := decodeTool(t, callTool(t, h, "team_cost", args))
		if v["days"] != float64(30) || v["dashboard_url"] != nil {
			t.Errorf("default %q: %v", args, v)
		}
		keys := sortedKeys(v)
		if want := []string{"cost_usd", "days", "review_runs", "reviewed_prs", "since", "team", "unpriced_runs"}; !reflect.DeepEqual(keys, want) {
			t.Errorf("team_cost keys = %v, want %v", keys, want)
		}
	}
	var tags []string
	typ := reflect.TypeOf(teamCostView{})
	for i := range typ.NumField() {
		tags = append(tags, strings.Split(typ.Field(i).Tag.Get("json"), ",")[0])
	}
	if want := []string{"team", "days", "since", "cost_usd", "review_runs", "unpriced_runs", "reviewed_prs", "dashboard_url"}; !reflect.DeepEqual(tags, want) {
		t.Errorf("team_cost fields = %v, want %v (review what a commenter may read before changing this)", tags, want)
	}

	// Unpriced reads null, never "0.000".
	h.st.teamTotals["payments"] = store.Totals{Runs: 3, Unpriced: 3}
	if out := callTool(t, h, "team_cost", `{"days":7}`); !strings.Contains(out, `"cost_usd":null`) {
		t.Errorf("unpriced: %s", out)
	}

	for _, args := range []string{`{"days":14}`, `{"days":"30"}`, `{"days":0}`, `not json`} {
		out := callTool(t, h, "team_cost", args)
		if !strings.Contains(out, `"error"`) || strings.Contains(out, `"team"`) {
			t.Errorf("%s: %s", args, out)
		}
	}

	h.st.failAll = true
	out := callTool(t, h, "team_cost", `{"days":30}`)
	if !strings.Contains(out, "unavailable right now") || strings.Contains(out, `"cost_usd"`) {
		t.Errorf("a DB fault must read as unavailable, not as nothing spent: %s", out)
	}
}

// The team is the webhook's: no tool takes it as an argument.
func TestHelpToolsTakeNoTeam(t *testing.T) {
	h := helpHarness(t, "")
	found := 0
	for _, tool := range h.r.mentionTools(testAsk("alice", "?")) {
		if !slices.Contains([]string{"noergler_help", "api_reference", "team_cost"}, tool.Name) {
			continue
		}
		found++
		props, _ := tool.Parameters["properties"].(map[string]any)
		for name := range props {
			if strings.Contains(name, "team") || strings.Contains(name, "slug") {
				t.Errorf("%s takes %q", tool.Name, name)
			}
		}
		if tool.Parameters["additionalProperties"] != false {
			t.Errorf("%s accepts other arguments", tool.Name)
		}
	}
	if found != 3 {
		t.Errorf("found %d of the three tools", found)
	}
}

// End to end: a Q&A that calls all three posts the model's answer.
func TestMentionAnswersAboutNoergler(t *testing.T) {
	h := newHarness(t, nil)
	h.r.publicURL = "https://noergler.example.com"
	cost := int64(2_500_000_000)
	h.st.teamTotals = map[string]store.Totals{"payments": {Runs: 4, CostNanoUSD: &cost}}
	h.st.teamPRs = map[string]int{"payments": 3}
	var results []string
	h.llm.onMention = func(_ context.Context, tools []string, run func(name, args string) string) string {
		for _, name := range []string{"noergler_help", "api_reference", "team_cost"} {
			if !slices.Contains(tools, name) {
				t.Errorf("%s not offered: %v", name, tools)
			}
		}
		results = append(results,
			run("noergler_help", `{"topic":"blocking_rules"}`),
			run("api_reference", `{"operation":"PUT /teams/{team}/settings","part":"request"}`),
			run("team_cost", `{"days":30}`))
		return "Mark the rule with [blocking]; your team spent $2.50."
	}

	h.r.HandleMention(context.Background(), mentionPayload("@noergler how do blocking rules work and what did we spend?", "erin"), "payments", &inlineScheduler{})

	if len(results) != 3 {
		t.Fatalf("results = %v", results)
	}
	for _, out := range results {
		if v := decodeTool(t, out); v["error"] != nil {
			t.Errorf("tool error: %s", out)
		}
	}
	if !strings.Contains(results[2], `"cost_usd":"2.500"`) {
		t.Errorf("team_cost = %s", results[2])
	}
	if len(h.bb.Replies) != 1 || !strings.Contains(h.bb.Replies[0].Text, "Mark the rule with [blocking]; your team spent $2.50.") {
		t.Errorf("replies = %+v", h.bb.Replies)
	}
}
