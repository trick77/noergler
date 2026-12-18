package webhook

import (
	"encoding/json"
	"errors"
	"os"
	"testing"
)

// A complete pr:opened payload (testdata/sample_webhook.json).
func TestDecodeRealWebhookPayload(t *testing.T) {
	blob, err := os.ReadFile("testdata/sample_webhook.json")
	if err != nil {
		t.Fatalf("read fixture: %v", err)
	}
	p, err := Decode(blob)
	if err != nil {
		t.Fatalf("Decode: %v", err)
	}
	if p.EventKey != EventOpened || p.PullRequest.ID != 42 ||
		p.PullRequest.Description != "Adds the feature.\n\nThe retry is deliberate." ||
		p.PullRequest.Author.User.Name != "jan.username" ||
		p.PullRequest.FromRef.LatestCommit != "abc123def456" ||
		p.Actor == nil || p.Actor.Name != "jan.username" {
		t.Errorf("decoded = %+v", p)
	}
	if project, repo := p.ProjectRepo(); project != "PROJ" || repo != "my-repo" {
		t.Errorf("ProjectRepo() = (%q, %q), want (PROJ, my-repo)", project, repo)
	}
	// The fixture's actor has no id: 0.
	if p.Actor.ID != 0 {
		t.Errorf("Actor.ID = %d, want 0 without id", p.Actor.ID)
	}
	withID := `{"eventKey":"pr:opened","pullRequest":{"id":1,"title":"t","fromRef":{"id":"a","displayId":"a"},"toRef":{"id":"b","displayId":"b"},"author":{"user":{"name":"u"}}},
		"actor":{"name":"bob","id":4711,"slug":"bob","displayName":"Bob"}}`
	p, err = Decode([]byte(withID))
	if err != nil {
		t.Fatalf("Decode: %v", err)
	}
	if p.Actor == nil || p.Actor.ID != 4711 {
		t.Errorf("Actor = %+v, want ID 4711", p.Actor)
	}
}

// A payload missing a required field is refused at the edge. Without
// Validate the struct would accept these and fail deep in the review path.
func TestValidateRejectsMissingRequiredFields(t *testing.T) {
	cases := []struct {
		name string
		json string
	}{
		{"no eventKey", `{"pullRequest":{"id":1,"title":"t","fromRef":{"id":"a","displayId":"a"},"toRef":{"id":"b","displayId":"b"},"author":{"user":{"name":"u"}}}}`},
		{"no author name", `{"eventKey":"pr:opened","pullRequest":{"id":1,"title":"t","fromRef":{"id":"a","displayId":"a"},"toRef":{"id":"b","displayId":"b"},"author":{"user":{}}}}`},
		{"comment without author", `{"eventKey":"pr:comment:added","pullRequest":{"id":1,"title":"t","fromRef":{"id":"a","displayId":"a"},"toRef":{"id":"b","displayId":"b"},"author":{"user":{"name":"u"}}},"comment":{"id":7,"text":"hi","author":{}}}`},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			if _, err := Decode([]byte(c.json)); !errors.Is(err, ErrInvalidPayload) {
				t.Errorf("Decode accepted an invalid payload, err = %v", err)
			}
		})
	}
}

// Bitbucket adds fields across versions, so an unknown key must not refuse a
// delivery the service can handle. This is the opposite of teams.yaml, where
// an unknown key is an operator typo.
func TestUnknownFieldsAreAllowed(t *testing.T) {
	js := `{"eventKey":"pr:opened","somethingNew":{"a":1},"pullRequest":{"id":1,"title":"t","brandNew":true,
		"fromRef":{"id":"a","displayId":"a"},"toRef":{"id":"b","displayId":"b"},"author":{"user":{"name":"u"}}}}`
	if _, err := Decode([]byte(js)); err != nil {
		t.Errorf("unknown fields rejected: %v", err)
	}
}

// Either side may carry the repository; toRef wins when both do.
func TestProjectRepoFallsBackToFromRef(t *testing.T) {
	p := &Payload{}
	p.PullRequest.FromRef.Repository = &Repository{Slug: "from-repo", Project: Project{Key: "FROM"}}
	if project, repo := p.ProjectRepo(); project != "FROM" || repo != "from-repo" {
		t.Errorf("fallback to fromRef failed: (%q, %q)", project, repo)
	}
	p.PullRequest.ToRef.Repository = &Repository{Slug: "to-repo", Project: Project{Key: "TO"}}
	if project, repo := p.ProjectRepo(); project != "TO" || repo != "to-repo" {
		t.Errorf("toRef should win: (%q, %q)", project, repo)
	}
}

// An empty string is treated as missing: some deployments populate the field
// as "" rather than omitting it.
func TestMergeCommitSHA(t *testing.T) {
	p := &Payload{}
	p.PullRequest.Properties = &Properties{MergeCommit: &MergeCommit{ID: ""}}
	if got := p.MergeCommitSHA(); got != "" {
		t.Errorf("empty id = %q, want empty", got)
	}
	p.PullRequest.Properties.MergeCommit = &MergeCommit{ID: "deadbeef"}
	if got := p.MergeCommitSHA(); got != "deadbeef" {
		t.Errorf("= %q, want deadbeef", got)
	}
}

// json.Unmarshal accepts an explicit null into a pointer or map and leaves it
// nil, so every reader of these fields must be nil-safe.
func TestNullsDecodeSafely(t *testing.T) {
	js := `{"eventKey":"pr:merged","actor":null,"comment":null,
		"pullRequest":{"id":1,"title":"t","state":null,"properties":null,
		"fromRef":{"id":"a","displayId":"a","repository":null},
		"toRef":{"id":"b","displayId":"b","repository":null},
		"author":{"user":{"name":"u"}}}}`
	p, err := Decode([]byte(js))
	if err != nil {
		t.Fatalf("Decode: %v", err)
	}
	if project, repo := p.ProjectRepo(); project != "" || repo != "" {
		t.Errorf("null repositories = (%q, %q), want empty", project, repo)
	}
	if got := p.MergeCommitSHA(); got != "" {
		t.Errorf("null properties = %q, want empty", got)
	}
}

// An empty comment.text validates, so the route answers 200 "comment without
// mention"; rejecting it here would answer 400 instead.
func TestEmptyCommentTextIsAccepted(t *testing.T) {
	js := `{"eventKey":"pr:comment:added",
		"pullRequest":{"id":1,"title":"t",
		"fromRef":{"id":"a","displayId":"a"},
		"toRef":{"id":"b","displayId":"b"},
		"author":{"user":{"name":"u"}}},
		"comment":{"id":5,"text":"","author":{"name":"x"}}}`
	if _, err := Decode([]byte(js)); err != nil {
		t.Fatalf("Decode: %v", err)
	}
}

// The json.Unmarshal failure path carries ErrInvalidPayload too, with the
// json error kept as the reason; this one passes the eventKey peek in
// api/webhook.go, then fails on the type.
func TestDecodeWrapsSentinelOnMalformedJSON(t *testing.T) {
	_, err := Decode([]byte(`{"eventKey":"pr:opened","pullRequest":{"id":"abc"}}`))
	var typeErr *json.UnmarshalTypeError
	if !errors.Is(err, ErrInvalidPayload) || !errors.As(err, &typeErr) {
		t.Errorf("err = %v, want ErrInvalidPayload wrapping the json error", err)
	}
}

// pr:modified carries the PR's draft flag and, beside it, previousDraft
// (Bitbucket's event payload docs). Only draft -> ready is the handoff; a
// payload without previousDraft (every other event, any older server)
// never reads as one.
func TestLeftDraft(t *testing.T) {
	body := func(event, draft, previous string) []byte {
		prev := ""
		if previous != "" {
			prev = `,"previousDraft":` + previous
		}
		return []byte(`{"eventKey":"` + event + `","pullRequest":{"id":1,"title":"t","draft":` + draft + `,
			"fromRef":{"id":"refs/heads/f"},"toRef":{"id":"refs/heads/main"},
			"author":{"user":{"name":"alice"}}}` + prev + `}`)
	}
	cases := []struct {
		name                   string
		event, draft, previous string
		want                   bool
	}{
		{"draft -> ready", EventModified, "false", "true", true},
		{"ready -> draft", EventModified, "true", "false", false},
		{"draft stays draft", EventModified, "true", "true", false},
		{"ready stays ready", EventModified, "false", "false", false},
		{"title edit, no previousDraft", EventModified, "false", "", false},
		{"opened, not modified", EventOpened, "false", "true", false},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			p, err := Decode(body(c.event, c.draft, c.previous))
			if err != nil {
				t.Fatalf("Decode: %v", err)
			}
			if got := p.LeftDraft(); got != c.want {
				t.Errorf("LeftDraft() = %v, want %v", got, c.want)
			}
		})
	}
}
