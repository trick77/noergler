package review

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"net/url"
	"regexp"
	"slices"
	"strconv"
	"strings"
	"sync"
	"time"

	spec "github.com/trick77/noergler/api"
	"github.com/trick77/noergler/internal/inference"
	"github.com/trick77/noergler/internal/prompts"
	"github.com/trick77/noergler/internal/store"
	"github.com/trick77/ship/kit/logging"
	"go.yaml.in/yaml/v3"
)

// The three read-only tools that let a Q&A answer questions about noergler
// itself: the handbook, the self-service API's contract, the team's cost.
// Mention Q&A only; no other prompt is offered them. Each result stays under
// 1500 tokens (TestHelpToolResultsFit), never truncated.

// helpTools are appended to every Q&A's tools, ungated: all three only read.
func (r *Reviewer) helpTools() []inference.MentionTool {
	tools := []inference.MentionTool{{
		Name: "noergler_help",
		Description: "noergler's user handbook, one topic per call: what noergler does and how to use and " +
			"configure it (blocking rules, AGENTS.md, mentions, fixes, cost, the self-service API, the dashboard " +
			"FAQ). Returns the topic's text with this team's values filled in. Start with overview when unsure.",
		Parameters: map[string]any{
			"type":                 "object",
			"additionalProperties": false,
			"required":             []any{"topic"},
			"properties": map[string]any{
				"topic": map[string]any{"type": "string", "enum": anySlice(prompts.HelpTopics())},
			},
		},
		Run: func(_ context.Context, args string) string { return helpJSON(r.noerglerHelp(args)) },
	}}
	if doc, err := apiSpec(); err == nil {
		tools = append(tools, inference.MentionTool{
			Name: "api_reference",
			Description: "One operation of noergler's self-service API, from its published contract: part request " +
				"(authentication, parameters, every body field with type, default and meaning, examples) or " +
				"responses (every status code and response body). Also returns base_url and team for a curl example.",
			Parameters: map[string]any{
				"type":                 "object",
				"additionalProperties": false,
				"required":             []any{"operation"},
				"properties": map[string]any{
					"operation": map[string]any{"type": "string", "enum": anySlice(doc.ids())},
					"part":      map[string]any{"type": "string", "enum": []any{"request", "responses"}, "default": "request"},
				},
			},
			Run: func(_ context.Context, args string) string { return helpJSON(r.apiReference(args)) },
		})
	}
	return append(tools, inference.MentionTool{
		Name: "team_cost",
		Description: "This team's model cost over the last 7, 30 or 90 days, today included: cost in USD " +
			"(null when unpriced), review runs, unpriced runs, reviewed PRs, and a dashboard link when known.",
		Parameters: map[string]any{
			"type":                 "object",
			"additionalProperties": false,
			"properties": map[string]any{
				"days": map[string]any{"type": "integer", "enum": []any{7, 30, 90}, "default": 30},
			},
		},
		Run: func(ctx context.Context, args string) string { return helpJSON(r.teamCost(ctx, args)) },
	})
}

func anySlice(s []string) []any {
	out := make([]any, len(s))
	for i, v := range s {
		out[i] = v
	}
	return out
}

// helpJSON is toolJSON without HTML escaping: a link's & and an example's
// <token> reach the model as written, not as \u0026.
func helpJSON(v any) string {
	var b bytes.Buffer
	enc := json.NewEncoder(&b)
	enc.SetEscapeHTML(false)
	if err := enc.Encode(v); err != nil {
		return `{"error": "unavailable"}`
	}
	return strings.TrimSuffix(b.String(), "\n")
}

// parseArgs reads a tool's arguments; none at all reads as {}.
func parseArgs(args string, into any) error {
	if strings.TrimSpace(args) == "" {
		return nil
	}
	return json.Unmarshal([]byte(args), into)
}

// noURL stands for the instance's address when it is not configured: a
// placeholder the user fills in, never an invented host.
const noURL = "$NOERGLER_URL"

// noURLNote says so wherever noURL stands in for the address.
const noURLNote = "The address of this noergler instance is not known here; " + noURL + " stands for it."

// usd2 is a USD figure as the mention prompt shows money: "$5.00", rounded
// half up in integer arithmetic.
func usd2(usd float64) string {
	cents := (int64(math.Round(usd*nanoPerUSD)) + 5_000_000) / 10_000_000
	return fmt.Sprintf("$%d.%02d", cents/100, cents%100)
}

type helpView struct {
	Topic string `json:"topic"`
	Text  string `json:"text"`
}

// noerglerHelp answers noergler_help: the embedded handbook only, its
// placeholders filled in one pass (never text/template).
func (r *Reviewer) noerglerHelp(args string) any {
	var in struct {
		Topic string `json:"topic"`
	}
	_ = parseArgs(args, &in)
	text, ok := prompts.Help(in.Topic)
	if !ok {
		return map[string]any{"error": fmt.Sprintf("unknown topic %q", in.Topic), "topics": prompts.HelpTopics()}
	}
	return helpView{Topic: in.Topic, Text: r.helpReplacer().Replace(text)}
}

func (r *Reviewer) helpReplacer() *strings.Replacer {
	publicURL, note, docs := r.publicURL, "", ""
	if publicURL == "" {
		publicURL = noURL
		note = noURLNote
	} else {
		docs = "Full API reference: " + r.publicURL + "/api/docs"
	}
	ops := "(the operation list is unavailable)"
	if doc, err := apiSpec(); err == nil {
		lines := make([]string, len(doc.ops))
		for i, op := range doc.ops {
			lines[i] = op.id + ": " + op.summary
		}
		ops = strings.Join(lines, "\n")
	}
	return strings.NewReplacer(
		"{team}", r.TeamSlug,
		"{public_url}", publicURL,
		"{public_url_note}", note,
		"{api_docs_line}", docs,
		"{agents_md_name}", r.mdName(),
		"{max_blocking_rules}", strconv.Itoa(inference.MaxBlockingRules),
		"{max_blocking_tasks}", strconv.Itoa(inference.MaxBlockingTasks),
		"{blocking_min_confidence}", strconv.Itoa(inference.BlockingMinConfidence),
		"{max_pr_cost}", usd2(r.cfg.MaxPRCostUSD),
		"{api_operations}", ops,
	)
}

// teamCostView is what team_cost returns. An allowlist, the asker's own
// team only: the slug is the webhook's, never a model argument.
type teamCostView struct {
	Team  string `json:"team"`
	Days  int    `json:"days"`
	Since string `json:"since"`
	// CostUSD is nil when nothing in the window was priced: never "0.000"
	// for an unknown.
	CostUSD      *string `json:"cost_usd"`
	ReviewRuns   int     `json:"review_runs"`
	UnpricedRuns int     `json:"unpriced_runs"`
	ReviewedPRs  int     `json:"reviewed_prs"`
	// DashboardURL is the metrics page scrolled to this team's row; absent
	// without a public URL.
	DashboardURL string `json:"dashboard_url,omitempty"`
}

var teamCostDays = []int{7, 30, 90}

// teamCost answers team_cost over the metrics page's window for the same
// days. A DB fault says so rather than reading as "nothing spent".
func (r *Reviewer) teamCost(ctx context.Context, args string) any {
	var in struct {
		Days *int `json:"days"`
	}
	days := 30
	if err := parseArgs(args, &in); err != nil || (in.Days != nil && !slices.Contains(teamCostDays, *in.Days)) {
		return map[string]any{"error": "days must be one of 7, 30, 90", "days": teamCostDays}
	}
	if in.Days != nil {
		days = *in.Days
	}
	since := store.DaysWindowStart(r.now().UTC(), days)
	unavailable := map[string]string{"error": "noergler's records are unavailable right now; say so, do not guess"}
	totals, err := r.store.TeamTotalsSince(ctx, r.TeamSlug, since)
	if err != nil {
		r.log.WarnContext(ctx, "DB operation failed", "op", "TeamTotalsSince", logging.Err(err))
		return unavailable
	}
	prs, err := r.store.TeamReviewedPRsSince(ctx, r.TeamSlug, since)
	if err != nil {
		r.log.WarnContext(ctx, "DB operation failed", "op", "TeamReviewedPRsSince", logging.Err(err))
		return unavailable
	}
	v := teamCostView{Team: r.TeamSlug, Days: days, Since: since.Format(time.RFC3339),
		ReviewRuns: totals.Runs, UnpricedRuns: totals.Unpriced, ReviewedPRs: prs}
	if totals.CostNanoUSD != nil {
		s := inference.FormatUSD3(*totals.CostNanoUSD)
		v.CostUSD = &s
	}
	if r.publicURL != "" {
		v.DashboardURL = fmt.Sprintf("%s/metrics?days=%d&team=%s", r.publicURL, days, url.QueryEscape(r.TeamSlug))
	}
	return v
}

// apiReferenceView is what api_reference returns: one part of one
// operation, rendered as indented text (compact enough to stay under the
// result cap without dropping a field).
type apiReferenceView struct {
	Operation string `json:"operation"`
	Part      string `json:"part"`
	Team      string `json:"team"`
	// BaseURL is absent when the instance's address is not known.
	BaseURL string `json:"base_url,omitempty"`
	Text    string `json:"text"`
}

func (r *Reviewer) apiReference(args string) any {
	doc, err := apiSpec()
	if err != nil {
		return map[string]string{"error": "the API reference is unavailable"}
	}
	in := struct {
		Operation string `json:"operation"`
		Part      string `json:"part"`
	}{Part: "request"}
	_ = parseArgs(args, &in)
	in.Part = strings.TrimSpace(in.Part)
	if in.Part == "" {
		in.Part = "request"
	}
	i := slices.IndexFunc(doc.ops, func(op apiOp) bool { return op.id == strings.TrimSpace(in.Operation) })
	if i < 0 {
		return map[string]any{"error": fmt.Sprintf("unknown operation %q", in.Operation), "operations": doc.ids()}
	}
	var text string
	switch in.Part {
	case "request":
		text = doc.request(doc.ops[i])
		if r.publicURL == "" {
			text += "\n" + noURLNote
		}
	case "responses":
		text = doc.responses(doc.ops[i])
	default:
		return map[string]any{"error": fmt.Sprintf("unknown part %q", in.Part), "parts": []string{"request", "responses"}}
	}
	return apiReferenceView{Operation: doc.ops[i].id, Part: in.Part, Team: r.TeamSlug, BaseURL: r.publicURL, Text: text}
}

// apiSpec is the published OpenAPI contract, parsed once. Read as YAML nodes
// rather than through an OpenAPI library: paths, properties and examples
// keep the spec's order.
var apiSpec = sync.OnceValues(func() (*apiDoc, error) { return parseAPISpec(spec.OpenAPISpec) })

type apiDoc struct {
	root *yaml.Node
	ops  []apiOp
}

type apiOp struct {
	// id is "METHOD /path", the operation's name in the tool's enum.
	id, summary string
	node        *yaml.Node
	// pathParams are the path item's parameters, shared by its operations.
	pathParams *yaml.Node
}

var httpMethods = []string{"get", "put", "post", "delete", "options", "head", "patch", "trace"}

func parseAPISpec(b []byte) (*apiDoc, error) {
	var file yaml.Node
	if err := yaml.Unmarshal(b, &file); err != nil {
		return nil, err
	}
	if len(file.Content) == 0 {
		return nil, errors.New("empty spec")
	}
	doc := &apiDoc{root: file.Content[0]}
	paths := yField(doc.root, "paths")
	if paths == nil || paths.Kind != yaml.MappingNode {
		return nil, errors.New("spec has no paths")
	}
	for i := 0; i+1 < len(paths.Content); i += 2 {
		path, item := paths.Content[i].Value, yDeref(paths.Content[i+1])
		for j := 0; j+1 < len(item.Content); j += 2 {
			method := item.Content[j].Value
			if !slices.Contains(httpMethods, method) {
				continue
			}
			op := yDeref(item.Content[j+1])
			doc.ops = append(doc.ops, apiOp{id: strings.ToUpper(method) + " " + path,
				summary: flow(yStr(op, "summary")), node: op, pathParams: yField(item, "parameters")})
		}
	}
	if len(doc.ops) == 0 {
		return nil, errors.New("spec has no operations")
	}
	return doc, nil
}

func (d *apiDoc) ids() []string {
	out := make([]string, len(d.ops))
	for i, op := range d.ops {
		out[i] = op.id
	}
	return out
}

func yDeref(n *yaml.Node) *yaml.Node {
	for n != nil && n.Kind == yaml.AliasNode {
		n = n.Alias
	}
	return n
}

// field is a mapping's value for key, nil when absent.
func yField(n *yaml.Node, key string) *yaml.Node {
	n = yDeref(n)
	if n == nil || n.Kind != yaml.MappingNode {
		return nil
	}
	for i := 0; i+1 < len(n.Content); i += 2 {
		if n.Content[i].Value == key {
			return yDeref(n.Content[i+1])
		}
	}
	return nil
}

func yStr(n *yaml.Node, key string) string {
	if v := yField(n, key); v != nil && v.Kind == yaml.ScalarNode {
		return v.Value
	}
	return ""
}

// resolve follows local $refs; name is the last one's target, "" when n
// was inline.
func (d *apiDoc) resolve(n *yaml.Node) (*yaml.Node, string) {
	n, name := yDeref(n), ""
	for range 10 {
		ref := yStr(n, "$ref")
		if !strings.HasPrefix(ref, "#/") {
			break
		}
		target := d.root
		for _, part := range strings.Split(ref[2:], "/") {
			target = yField(target, strings.NewReplacer("~1", "/", "~0", "~").Replace(part))
		}
		if target == nil {
			break
		}
		n, name = target, ref[strings.LastIndex(ref, "/")+1:]
	}
	return n, name
}

// envName is an environment variable's name in a description: operator
// configuration, never shown to a PR's commenters.
const envName = "`?\\b[A-Z][A-Z0-9]*_[A-Z0-9_]+\\b`?"

var (
	// envAside is a name in parentheses beside the prose naming the admin:
	// dropped whole.
	envAside = regexp.MustCompile(`\s*\(\s*` + envName + `\s*\)`)
	// envNamed is the name with its determiner, if any; group 1 is that
	// determiner, its case keeps a sentence start capitalized.
	envNamed = regexp.MustCompile(`(?:\b([Tt]he instance's|[Tt]he|[Aa]n?|[Ii]ts)\s+)?` + envName)
)

// redactEnv replaces env var names: "The instance's `X_Y` gates it" reads
// "An instance-wide admin setting gates it".
func redactEnv(s string) string {
	s = envAside.ReplaceAllString(s, "")
	return envNamed.ReplaceAllStringFunc(s, func(m string) string {
		if det := envNamed.FindStringSubmatch(m)[1]; det != "" && det[0] >= 'A' && det[0] <= 'Z' {
			return "An instance-wide admin setting"
		}
		return "an instance-wide admin setting"
	})
}

// flow is a description on one line: markdown headings become a label,
// soft breaks spaces; env var names are redacted (redactEnv).
func flow(s string) string {
	var parts []string
	for line := range strings.Lines(s) {
		line = strings.TrimSpace(line)
		if h, ok := strings.CutPrefix(line, "## "); ok {
			line = h + ":"
		}
		if line != "" {
			parts = append(parts, line)
		}
	}
	return redactEnv(strings.Join(parts, " "))
}

// specText writes indented lines; seen is the named schemas written whole
// once already in this part.
type specText struct {
	d    *apiDoc
	b    strings.Builder
	seen map[string]bool
}

func (w *specText) line(indent int, s string) {
	w.b.WriteString(strings.Repeat("  ", indent))
	w.b.WriteString(s)
	w.b.WriteByte('\n')
}

func (d *apiDoc) request(op apiOp) string {
	w := &specText{d: d, seen: map[string]bool{}}
	w.line(0, op.id+": "+op.summary)
	desc := yStr(op.node, "description")
	// A section of the API's introduction the operation points at comes
	// along: it is part of this operation's explanation.
	refs := seeSection.FindAllStringSubmatch(desc, -1)
	desc = seeSection.ReplaceAllString(desc, `See "$1" below`)
	if desc = flow(desc); desc != "" {
		w.line(0, desc)
	}
	for _, m := range refs {
		if text := introSection(yStr(yField(d.root, "info"), "description"), m[1]); text != "" {
			w.line(0, m[1]+": "+text)
		}
	}
	w.security(op)
	var params []*yaml.Node
	for _, list := range []*yaml.Node{op.pathParams, yField(op.node, "parameters")} {
		if list != nil {
			params = append(params, list.Content...)
		}
	}
	if len(params) > 0 {
		w.line(0, "Parameters:")
		for _, p := range params {
			p, _ = d.resolve(p)
			head := yStr(p, "name") + " (" + yStr(p, "in")
			if yStr(p, "required") == "true" {
				head += ", required"
			}
			head += ")"
			w.schema(1, head, yField(p, "schema"), flow(yStr(p, "description")), yField(p, "example"))
		}
	}
	body, _ := d.resolve(yField(op.node, "requestBody"))
	if body == nil {
		w.line(0, "Request body: none.")
		return strings.TrimSpace(w.b.String())
	}
	req := "optional"
	if yStr(body, "required") == "true" {
		req = "required"
	}
	w.content(0, "Request body", req, "", flow(yStr(body, "description")), yField(body, "content"))
	return strings.TrimSpace(w.b.String())
}

var seeSection = regexp.MustCompile(`See "([^"]+)" above`)

// introSection is the "## title" section of the spec's introduction,
// flowed; "" when there is none.
func introSection(intro, title string) string {
	_, rest, ok := strings.Cut(intro, "## "+title+"\n")
	if !ok {
		return ""
	}
	if i := strings.Index(rest, "\n## "); i >= 0 {
		rest = rest[:i]
	}
	return flow(rest)
}

func (d *apiDoc) responses(op apiOp) string {
	w := &specText{d: d, seen: map[string]bool{}}
	w.line(0, op.id+": "+op.summary)
	resps := yField(op.node, "responses")
	if resps == nil {
		w.line(0, "Responses: none.")
		return strings.TrimSpace(w.b.String())
	}
	// One media type for every body is said once, not per status.
	shared := ""
	for i := 0; i+1 < len(resps.Content); i += 2 {
		resp, _ := d.resolve(resps.Content[i+1])
		for _, t := range mediaTypes(yField(resp, "content")) {
			if shared == "" {
				shared = t
			} else if t != shared {
				shared = "-"
			}
		}
	}
	if shared == "-" {
		shared = ""
	}
	if shared != "" {
		w.line(0, "Responses (bodies "+shared+"):")
	} else {
		w.line(0, "Responses:")
	}
	for i := 0; i+1 < len(resps.Content); i += 2 {
		resp, _ := d.resolve(resps.Content[i+1])
		w.content(0, resps.Content[i].Value, "", shared, flow(yStr(resp, "description")), yField(resp, "content"))
		if hs := yField(resp, "headers"); hs != nil {
			for j := 0; j+1 < len(hs.Content); j += 2 {
				h, _ := d.resolve(hs.Content[j+1])
				w.schema(1, "header "+hs.Content[j].Value, yField(h, "schema"), flow(yStr(h, "description")), nil)
			}
		}
	}
	return strings.TrimSpace(w.b.String())
}

// security writes the operation's authentication: its own security list,
// else the document's; an empty list is none.
func (w *specText) security(op apiOp) {
	reqs := yField(op.node, "security")
	if reqs == nil {
		reqs = yField(w.d.root, "security")
	}
	var schemes []string
	if reqs != nil {
		for _, req := range reqs.Content {
			req = yDeref(req)
			for i := 0; i+1 < len(req.Content); i += 2 {
				name := req.Content[i].Value
				s := yField(yField(yField(w.d.root, "components"), "securitySchemes"), name)
				desc := strings.TrimSpace(yStr(s, "type") + " " + yStr(s, "scheme"))
				if yStr(s, "scheme") == "bearer" {
					desc = `bearer token, header "Authorization: Bearer <secret>"`
				}
				if d := flow(yStr(s, "description")); d != "" {
					desc += ". " + d
				}
				schemes = append(schemes, desc)
			}
		}
	}
	if len(schemes) == 0 {
		w.line(0, "Authentication: none.")
		return
	}
	w.line(0, "Authentication: "+strings.Join(schemes, "; or "))
}

func mediaTypes(content *yaml.Node) []string {
	var types []string
	if content != nil {
		for i := 0; i+1 < len(content.Content); i += 2 {
			types = append(types, content.Content[i].Value)
		}
	}
	return types
}

// content writes a request body or a response: its head line, then per
// media type the schema and the examples. A media type equal to known is
// left out; a body already written in full goes on the head line.
func (w *specText) content(indent int, label, required, known, desc string, content *yaml.Node) {
	types := slices.DeleteFunc(mediaTypes(content), func(t string) bool { return t == known })
	head := label
	if meta := strings.Join(slices.DeleteFunc([]string{strings.Join(types, ", "), required}, func(s string) bool { return s == "" }), ", "); meta != "" {
		head += " (" + meta + ")"
	}
	if desc != "" {
		head += ": " + desc
	}
	if content == nil {
		w.line(indent, head)
		return
	}
	if len(content.Content) == 2 {
		media := yDeref(content.Content[1])
		if _, name := w.d.resolve(yField(media, "schema")); name != "" && w.seen[name] &&
			yField(media, "examples") == nil && yField(media, "example") == nil {
			w.line(indent, head+" Body: "+name+" (as above).")
			return
		}
	}
	w.line(indent, head)
	for i := 0; i+1 < len(content.Content); i += 2 {
		media := yDeref(content.Content[i+1])
		if s := yField(media, "schema"); s != nil {
			w.schema(indent+1, "body", s, "", yField(media, "example"))
		}
		if ex := yField(media, "examples"); ex != nil && len(ex.Content) > 0 {
			w.line(indent+1, "Examples:")
			for j := 0; j+1 < len(ex.Content); j += 2 {
				e, _ := w.d.resolve(ex.Content[j+1])
				line := "- " + ex.Content[j].Value
				if s := flow(yStr(e, "summary")); s != "" {
					line += " (" + s + ")"
				}
				w.line(indent+1, line+": "+nodeJSON(yField(e, "value")))
			}
		}
	}
}

// schema writes one schema as "label: head. description" and its parts
// below it. A named schema already written in full reads "(as above)".
func (w *specText) schema(indent int, label string, n *yaml.Node, extraDesc string, example *yaml.Node) {
	n, name := w.d.resolve(n)
	if n == nil {
		w.line(indent, label+": any")
		return
	}
	if name != "" {
		if w.seen[name] {
			w.line(indent, label+": "+name+" (as above)")
			return
		}
		w.seen[name] = true
	}
	var facts []string
	types := typeOf(n)
	items, itemsName := w.d.resolve(yField(n, "items"))
	inlineItems := items != nil && itemsName == "" && simple(items)
	if inlineItems {
		types += " of " + typeOf(items) + strings.Join(facetsOf(items), "")
	}
	facts = append(facts, types)
	facts = append(facts, facetsOf(n)...)
	if name != "" {
		facts[0] = name + ", " + facts[0]
	}
	if example == nil {
		example = yField(n, "example")
	}
	if example != nil {
		facts = append(facts, ", example "+nodeJSON(example))
	}
	head := label + ": " + strings.Join(facts, "")
	head += requiredOf(n)
	if extraDesc == "" {
		extraDesc = flow(yStr(n, "description"))
	} else if d := flow(yStr(n, "description")); d != "" {
		extraDesc += " " + d
	}
	if extraDesc != "" {
		head += ". " + extraDesc
	}
	w.line(indent, head)
	if items != nil && !inlineItems {
		w.schema(indent+1, "items", yField(n, "items"), "", nil)
	}
	if props := yField(n, "properties"); props != nil {
		for i := 0; i+1 < len(props.Content); i += 2 {
			w.schema(indent+1, props.Content[i].Value, props.Content[i+1], "", nil)
		}
	}
	for _, c := range combinators {
		if alts := yField(n, c.key); alts != nil {
			for _, alt := range alts.Content {
				w.schema(indent+1, c.child, alt, "", nil)
			}
		}
	}
}

// combinators: a schema made of others, how its type and each part read.
var combinators = []struct{ key, typ, child string }{
	{"oneOf", "exactly one of", "variant"},
	{"anyOf", "any of", "variant"},
	{"allOf", "all of", "part"},
}

// requiredOf is the schema's required fields; "all but" when that is
// shorter.
func requiredOf(n *yaml.Node) string {
	req := yField(n, "required")
	if req == nil || len(req.Content) == 0 {
		return ""
	}
	var names, rest []string
	for _, r := range req.Content {
		names = append(names, r.Value)
	}
	if props := yField(n, "properties"); props != nil {
		for i := 0; i+1 < len(props.Content); i += 2 {
			if p := props.Content[i].Value; !slices.Contains(names, p) {
				rest = append(rest, p)
			}
		}
		// Only when every required name is a property.
		if len(names)+len(rest) == len(props.Content)/2 {
			switch {
			case len(rest) == 0:
				return ", every field required"
			case len(rest) < len(names):
				return ", every field required but " + strings.Join(rest, ", ")
			}
		}
	}
	return ", required: " + strings.Join(names, ", ")
}

// simple is a schema that fits on its parent's line: no parts, no prose.
func simple(n *yaml.Node) bool {
	for _, k := range []string{"properties", "items", "oneOf", "anyOf", "allOf", "description", "example"} {
		if yField(n, k) != nil {
			return false
		}
	}
	return true
}

func typeOf(n *yaml.Node) string {
	t := yField(n, "type")
	switch {
	case t == nil:
		for _, c := range combinators {
			if yField(n, c.key) != nil {
				return c.typ
			}
		}
		return "any"
	case t.Kind == yaml.SequenceNode:
		var parts []string
		for _, c := range t.Content {
			parts = append(parts, c.Value)
		}
		return strings.Join(parts, "|")
	}
	return t.Value
}

// facetsOf is the schema's constraints, each with its leading ", ".
func facetsOf(n *yaml.Node) []string {
	var out []string
	if f := yStr(n, "format"); f != "" {
		out = append(out, ", format "+f)
	}
	if e := yField(n, "enum"); e != nil {
		var vals []string
		for _, v := range e.Content {
			vals = append(vals, yDeref(v).Value)
		}
		out = append(out, ", one of: "+strings.Join(vals, ", "))
	}
	if d := yField(n, "default"); d != nil {
		out = append(out, ", default "+nodeJSON(d))
	}
	if p := yStr(n, "pattern"); p != "" {
		out = append(out, ", pattern "+p)
	}
	for _, k := range []string{"minItems", "maxItems", "minLength", "maxLength", "minimum", "maximum"} {
		if v := yStr(n, k); v != "" {
			out = append(out, ", "+k+" "+v)
		}
	}
	if yStr(n, "readOnly") == "true" {
		out = append(out, ", read-only")
	}
	if yStr(n, "writeOnly") == "true" {
		out = append(out, ", write-only")
	}
	if ap := yField(n, "additionalProperties"); ap != nil && ap.Value == "false" {
		out = append(out, ", no other fields")
	}
	return out
}

// nodeJSON is a YAML value as compact JSON.
func nodeJSON(n *yaml.Node) string {
	var v any
	if n == nil || n.Decode(&v) != nil {
		return ""
	}
	var b bytes.Buffer
	enc := json.NewEncoder(&b)
	enc.SetEscapeHTML(false)
	if enc.Encode(v) != nil {
		return ""
	}
	return strings.TrimSuffix(b.String(), "\n")
}
