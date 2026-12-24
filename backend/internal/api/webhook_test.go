package api

import (
	"bytes"
	"context"
	"crypto/hmac"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"io"
	"log/slog"
	"net/http"
	"net/http/httptest"
	"reflect"
	"strings"
	"testing"

	"github.com/trick77/noergler/internal/config"
	"github.com/trick77/noergler/internal/httpapi"
	"github.com/trick77/noergler/internal/queue"
	"github.com/trick77/noergler/internal/review"
	"github.com/trick77/noergler/internal/store"
	"github.com/trick77/noergler/internal/teams"
	"github.com/trick77/noergler/internal/webhook"
	"github.com/trick77/ship/kit/logging"
)

const (
	testSlug   = "platform"
	testSecret = "plat-secret"
	testBot    = "noergler"
)

// fakeReviewer records which handler the dispatch table picked.
type fakeReviewer struct {
	calls []string
	// replyHandled is what HandleFindingReply reports: true keeps an
	// @mention reply away from HandleMention.
	replyHandled bool
	// usePRDescription is the last value mirrored by a settings write.
	usePRDescription *bool
	// createTasks is the same for the task switch.
	createTasks *bool
	// agentsMDName is the same for the rules file name.
	agentsMDName *string
}

func (f *fakeReviewer) ReviewPullRequestStaged(context.Context, *webhook.Payload, string, bool, teams.Scheduler) bool {
	f.calls = append(f.calls, "review")
	return false
}
func (f *fakeReviewer) HandleMention(context.Context, *webhook.Payload, string, teams.Scheduler) bool {
	f.calls = append(f.calls, "mention")
	return false
}
func (f *fakeReviewer) HandleCommentDeleted(context.Context, *webhook.Payload) {
	f.calls = append(f.calls, "comment-deleted")
}
func (f *fakeReviewer) HandleFindingReply(context.Context, *webhook.Payload, string, teams.Scheduler) (bool, bool) {
	f.calls = append(f.calls, "finding-reply")
	return f.replyHandled, false
}
func (f *fakeReviewer) HandlePRMerged(context.Context, *webhook.Payload) {
	f.calls = append(f.calls, "merged")
}
func (f *fakeReviewer) HandlePRDeclined(context.Context, *webhook.Payload) {
	f.calls = append(f.calls, "declined")
}
func (f *fakeReviewer) HandlePRDeleted(context.Context, *webhook.Payload) {
	f.calls = append(f.calls, "deleted")
}
func (f *fakeReviewer) HandleReadyForReview(context.Context, *webhook.Payload) {
	f.calls = append(f.calls, "ready-for-review")
}
func (f *fakeReviewer) HandleRetargeted(context.Context, *webhook.Payload) {
	f.calls = append(f.calls, "retargeted")
}
func (f *fakeReviewer) IsAutoReviewAuthor(string) bool { return true }
func (f *fakeReviewer) SetAuthorLists(_, _ []string)   {}
func (f *fakeReviewer) SetUsePRDescription(on bool)    { f.usePRDescription = &on }
func (f *fakeReviewer) SetCreateTasks(on bool)         { f.createTasks = &on }
func (f *fakeReviewer) SetAgentsMDName(name string)    { f.agentsMDName = &name }
func (f *fakeReviewer) String() string                 { return strings.Join(f.calls, ",") }

// fakeQueue captures submissions without running a worker. Jobs are run on
// demand so a test can assert which reviewer method the closure calls.
type fakeQueue struct {
	keys    []store.PRKey
	tags    []string
	jobs    []queue.JobFunc
	outcome string
}

func (q *fakeQueue) Submit(key store.PRKey, _ *webhook.Payload, _ string) string {
	q.keys = append(q.keys, key)
	if q.outcome != "" {
		return q.outcome
	}
	return "queued"
}

func (q *fakeQueue) SubmitJob(key store.PRKey, _, _ string, fn queue.JobFunc) string {
	q.tags = append(q.tags, key.Tag())
	q.jobs = append(q.jobs, fn)
	return "queued"
}

func (q *fakeQueue) runAll() {
	for _, fn := range q.jobs {
		fn(context.Background(), nil)
	}
}

type harness struct {
	srv  *httpapi.Server
	q    *fakeQueue
	rv   *fakeReviewer
	rt   *teams.Runtime
	reg  *teams.Registry
	log  *slog.Logger
	logs *bytes.Buffer
}

// setStore re-registers the routes with a settings store. The mux refuses a
// duplicate pattern, so this builds a fresh server.
func (h *harness) setStore(t *testing.T, db SettingsStore) {
	t.Helper()
	h.srv = newServer(h)
	Register(h.srv, Deps{
		Teams: h.reg, Queue: h.q, Log: h.log, Store: db, BotUsername: testBot,
	})
}

func newServer(h *harness) *httpapi.Server { return httpapi.New(h.reg.Status, h.log) }

func newRequest(method, path, body string) *http.Request {
	return httptest.NewRequest(method, path, bytes.NewReader([]byte(body)))
}

// serve runs one request and returns the recorded response.
func (h *harness) serve(r *http.Request) *http.Response {
	w := httptest.NewRecorder()
	h.srv.Handler().ServeHTTP(w, r)
	return w.Result()
}

func (h *harness) body(w *http.Response) string {
	b, _ := io.ReadAll(w.Body)
	w.Body = io.NopCloser(bytes.NewReader(b))
	return string(b)
}

func (h *harness) decode(t *testing.T, w *http.Response) map[string]any {
	t.Helper()
	var got map[string]any
	if err := json.Unmarshal([]byte(h.body(w)), &got); err != nil {
		t.Fatalf("body: %v", err)
	}
	return got
}

// newHarness wires one enabled team owning PLAT and one disabled team.
func newHarness(t *testing.T, tweak func(*config.Team)) *harness {
	t.Helper()
	team := &config.Team{
		Slug:          testSlug,
		WebhookSecret: testSecret,
		Projects:      []config.ProjectScope{{Key: "PLAT"}},
		// The instance default, as LoadInstance sets it.
		Review: config.Review{UsePRDescription: true, CreateTasks: true},
	}
	if tweak != nil {
		tweak(team)
	}
	rv := &fakeReviewer{}
	rt := teams.NewRuntime(team, rv, nil, nil)

	var buf bytes.Buffer
	log := slog.New(logging.NewECSHandler(&buf, slog.LevelDebug, "noergler", "test", nil))
	reg := teams.NewRegistry(
		map[string]*teams.Runtime{testSlug: rt},
		map[string]string{"payments": "LLM check failed"},
		log,
	)
	q := &fakeQueue{}
	srv := httpapi.New(reg.Status, log)
	Register(srv, Deps{Teams: reg, Queue: q, Log: log, BotUsername: testBot, IgnoreAuthorGlobs: []string{"*renovate*"},
		IgnoreSourceBranchPrefixes: []string{"maloney/security-scan-"}})
	return &harness{srv: srv, q: q, rv: rv, rt: rt, reg: reg, log: log, logs: &buf}
}

func sign(body []byte, secret string) string {
	mac := hmac.New(sha256.New, []byte(secret))
	mac.Write(body)
	return "sha256=" + hex.EncodeToString(mac.Sum(nil))
}

// post sends a signed delivery unless headers override it.
func (h *harness) post(t *testing.T, slug string, body []byte, headers map[string]string) *httptest.ResponseRecorder {
	t.Helper()
	r := httptest.NewRequest(http.MethodPost, "/webhook/"+slug, bytes.NewReader(body))
	for k, v := range headers {
		if v == "" {
			continue
		}
		r.Header.Set(k, v)
	}
	w := httptest.NewRecorder()
	h.srv.Handler().ServeHTTP(w, r)
	return w
}

func (h *harness) signedPost(t *testing.T, body []byte) *httptest.ResponseRecorder {
	t.Helper()
	return h.post(t, testSlug, body, map[string]string{"X-Hub-Signature": sign(body, testSecret)})
}

// payloadJSON builds a delivery for one event on PLAT/svc.
func payloadJSON(event string, extra string) []byte {
	base := fmt.Sprintf(`{"eventKey":%q,
		"pullRequest":{"id":42,"title":"t","state":"OPEN",
		"fromRef":{"id":"refs/heads/f","displayId":"f","latestCommit":"src1",
			"repository":{"slug":"svc","project":{"key":"PLAT"}}},
		"toRef":{"id":"refs/heads/main","displayId":"main","latestCommit":"dst1",
			"repository":{"slug":"svc","project":{"key":"PLAT"}}},
		"author":{"user":{"name":"alice"}}}%s}`, event, extra)
	return []byte(base)
}

func decodeBody(t *testing.T, w *httptest.ResponseRecorder) map[string]any {
	t.Helper()
	var got map[string]any
	if err := json.Unmarshal(w.Body.Bytes(), &got); err != nil {
		t.Fatalf("body %q: %v", w.Body.String(), err)
	}
	return got
}

func wantBody(t *testing.T, w *httptest.ResponseRecorder, code int, want map[string]any) {
	t.Helper()
	if w.Code != code {
		t.Errorf("status = %d, want %d (body %s)", w.Code, code, w.Body.String())
	}
	if got := decodeBody(t, w); !reflect.DeepEqual(got, want) {
		t.Errorf("body = %#v, want %#v", got, want)
	}
}

// --- team routing -----------------------------------------------------------

func TestWebhook_UnknownTeamIs404AndDisabledIs503(t *testing.T) {
	h := newHarness(t, nil)
	body := payloadJSON(webhook.EventOpened, "")

	w := h.post(t, "nope", body, map[string]string{"X-Hub-Signature": sign(body, testSecret)})
	wantBody(t, w, http.StatusNotFound, map[string]any{"error": "unknown team"})

	w = h.post(t, "payments", body, map[string]string{"X-Hub-Signature": sign(body, testSecret)})
	wantBody(t, w, http.StatusServiceUnavailable, map[string]any{
		"error": "team payments is disabled, see the noergler startup log",
	})
}

// The team is bound from the path before anything else, so even the ping
// 503s for a disabled team.
func TestWebhook_DisabledTeamRejectsEvenTheDiagnosticsPing(t *testing.T) {
	h := newHarness(t, nil)
	w := h.post(t, "payments", nil, map[string]string{"X-Event-Key": "diagnostics:ping"})
	if w.Code != http.StatusServiceUnavailable {
		t.Errorf("status = %d, want 503", w.Code)
	}
}

// --- the signature-free paths -----------------------------------------------

func TestWebhook_DiagnosticsPingAnsweredBeforeTheBodyIsRead(t *testing.T) {
	h := newHarness(t, nil)
	w := h.post(t, testSlug, []byte("not even json"), map[string]string{"X-Event-Key": "diagnostics:ping"})
	wantBody(t, w, http.StatusOK, map[string]any{"status": "ok"})
}

func TestWebhook_TestConnectionWithoutSignatureOrEventKey(t *testing.T) {
	h := newHarness(t, nil)
	w := h.post(t, testSlug, []byte(`{"test": true}`), nil)
	wantBody(t, w, http.StatusOK, map[string]any{"status": "ok"})
}

// A body that mentions eventKey is a real delivery, so a missing signature
// is a 401 rather than the test-connection shortcut.
func TestWebhook_MissingSignatureIs401WhenTheBodyLooksLikeADelivery(t *testing.T) {
	h := newHarness(t, nil)
	w := h.post(t, testSlug, payloadJSON(webhook.EventOpened, ""), nil)
	wantBody(t, w, http.StatusUnauthorized, map[string]any{"error": "Missing signature"})
}

// --- signature verification -------------------------------------------------

func TestWebhook_SignatureVerification(t *testing.T) {
	body := payloadJSON(webhook.EventOpened, "")
	good := sign(body, testSecret)

	cases := []struct {
		name string
		sig  string
		want int
	}{
		{"valid", good, http.StatusOK},
		{"valid without the sha256 prefix", strings.TrimPrefix(good, "sha256="), http.StatusOK},
		{"another team's secret", sign(body, "pay-secret"), http.StatusUnauthorized},
		// The comparison is on the hex strings, so uppercase hex must fail
		// even though it decodes to the same bytes. Only the digest is
		// uppercased:
		// uppercasing the whole header would fail on the prefix instead and
		// the case would prove nothing.
		{"uppercase hex", "sha256=" + strings.ToUpper(strings.TrimPrefix(good, "sha256=")), http.StatusUnauthorized},
		// The HMAC covers the raw body.
		{"over other bytes", sign(payloadJSON(webhook.EventMerged, ""), testSecret), http.StatusUnauthorized},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			h := newHarness(t, nil)
			w := h.post(t, testSlug, body, map[string]string{"X-Hub-Signature": c.sig})
			if w.Code != c.want {
				t.Errorf("status = %d, want %d (body %s)", w.Code, c.want, w.Body.String())
			}
		})
	}
}

// --- payload handling -------------------------------------------------------

// A non-PR event is ignored with a 200 even though its shape would never
// satisfy the PR payload checks. The prefix test runs before validation.
func TestWebhook_NonPREventIsIgnoredNotRefused(t *testing.T) {
	h := newHarness(t, nil)
	body := []byte(`{"eventKey":"repo:refs_changed","changes":[{"ref":{"id":"x"}}]}`)
	w := h.signedPost(t, body)
	wantBody(t, w, http.StatusOK, map[string]any{
		"status": "ignored", "reason": "not a PR event: repo:refs_changed",
	})
}

func TestWebhook_UnparseablePRPayloadIs400(t *testing.T) {
	h := newHarness(t, nil)
	// A pr: event missing every required field.
	w := h.signedPost(t, []byte(`{"eventKey":"pr:opened"}`))
	wantBody(t, w, http.StatusBadRequest, map[string]any{"error": "Invalid payload"})
}

// A repository with a project and no slug is no repository: under a
// whole-project claim Owns(project, "") holds, and a PR key with an empty
// repo would reach the queue.
func TestWebhook_RepositoryWithoutSlugIsIgnored(t *testing.T) {
	h := newHarness(t, nil)
	body := []byte(`{"eventKey":"pr:opened",
		"pullRequest":{"id":42,"title":"t",
		"fromRef":{"id":"a","displayId":"a"},
		"toRef":{"id":"b","displayId":"b","repository":{"slug":"","project":{"key":"PLAT"}}},
		"author":{"user":{"name":"alice"}}}}`)
	w := h.signedPost(t, body)
	wantBody(t, w, http.StatusOK, map[string]any{"status": "ignored", "reason": "missing repository"})
	if len(h.q.keys) != 0 || len(h.q.tags) != 0 {
		t.Error("a payload without a whole repository must not reach the queue")
	}
}

// --- the ownership check ----------------------------------------------------

// The invariant: holding a team's secret does not make another team's repo
// yours. Without this a team signs a payload naming a repo it does not own
// and has it reviewed on its own key.
func TestWebhook_SignedPayloadForAnotherTeamsRepoIs403(t *testing.T) {
	h := newHarness(t, nil)
	body := []byte(`{"eventKey":"pr:opened",
		"pullRequest":{"id":42,"title":"t",
		"fromRef":{"id":"a","displayId":"a","repository":{"slug":"wallet","project":{"key":"PAY"}}},
		"toRef":{"id":"b","displayId":"b","repository":{"slug":"wallet","project":{"key":"PAY"}}},
		"author":{"user":{"name":"alice"}}}}`)

	w := h.signedPost(t, body)
	wantBody(t, w, http.StatusForbidden, map[string]any{
		"error": "repository PAY/wallet is not owned by team platform",
	})
	if len(h.q.keys) != 0 || len(h.q.tags) != 0 {
		t.Error("a rejected payload must not reach the queue")
	}
}

// --- exclude_repos ----------------------------------------------------------

func TestWebhook_ExcludedRepoGatesOnlyReviewStartingEvents(t *testing.T) {
	excluded := func(team *config.Team) { team.Review.ExcludeRepos = []string{"*-infra"} }

	// Review-starting events are ignored for an excluded repo.
	for _, event := range []string{webhook.EventOpened, webhook.EventCommentAdded} {
		t.Run("ignored "+event, func(t *testing.T) {
			h := newHarness(t, excluded)
			body := infraPayload(event)
			w := h.signedPost(t, body)
			wantBody(t, w, http.StatusOK, map[string]any{
				"status": "ignored", "reason": "repo excluded by the team's exclude_repos",
			})
		})
	}

	// Lifecycle events still pass: a PR reviewed before the pattern was set
	// must still be marked merged and get its rollup.
	for _, event := range []string{webhook.EventMerged, webhook.EventCommentDeleted} {
		t.Run("passes "+event, func(t *testing.T) {
			h := newHarness(t, excluded)
			w := h.signedPost(t, infraPayload(event))
			if w.Code != http.StatusOK {
				t.Fatalf("status = %d, want 200", w.Code)
			}
			if got := decodeBody(t, w)["status"]; got != "accepted" {
				t.Errorf("status = %v, want accepted (body %s)", got, w.Body.String())
			}
		})
	}
}

// An explicitly claimed repo beats the glob.
func TestWebhook_ExplicitRepoClaimBeatsExcludeRepos(t *testing.T) {
	h := newHarness(t, func(team *config.Team) {
		team.Projects = []config.ProjectScope{{Key: "PLAT", Repos: []string{"core-infra"}}}
		team.Review.ExcludeRepos = []string{"*-infra"}
	})
	w := h.signedPost(t, infraPayload(webhook.EventOpened))
	if w.Code != http.StatusOK || decodeBody(t, w)["status"] != "accepted" {
		t.Errorf("an explicitly claimed repo must be reviewed: %d %s", w.Code, w.Body.String())
	}
}

func infraPayload(event string) []byte {
	return []byte(fmt.Sprintf(`{"eventKey":%q,
		"pullRequest":{"id":42,"title":"t",
		"fromRef":{"id":"a","displayId":"a","repository":{"slug":"core-infra","project":{"key":"PLAT"}}},
		"toRef":{"id":"b","displayId":"b","repository":{"slug":"core-infra","project":{"key":"PLAT"}}},
		"author":{"user":{"name":"alice"}}},
		"comment":{"id":7,"text":"@noergler hi","author":{"name":"alice"}}}`, event))
}

// --- exclude_source_branches / exclude_target_branches -----------------------

func TestWebhook_ExcludedBranchGatesOnlyAutoReviews(t *testing.T) {
	excluded := func(team *config.Team) {
		team.Review.ExcludeSourceBranches = []string{"Dependabot/*"}
		team.Review.ExcludeTargetBranches = []string{"release/*"}
	}
	cases := []struct {
		name, from, to, reason string
	}{
		// Case-insensitive, and `*` crosses `/`.
		{"source", "dependabot/npm/lodash", "master", "branch excluded by the team's exclude_source_branches"},
		{"target", "feature/x", "release/2026.10", "branch excluded by the team's exclude_target_branches"},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			h := newHarness(t, excluded)
			w := h.signedPost(t, branchPayload(webhook.EventFromRefUpdated, c.from, c.to))
			wantBody(t, w, http.StatusOK, map[string]any{"status": "ignored", "reason": c.reason})
			if len(h.q.keys) != 0 {
				t.Error("an excluded branch must not reach the queue")
			}
		})
	}

	// A mention is still answered and lifecycle events still pass (user,
	// 2026-10-20: only auto-reviews are carved out).
	for _, event := range []string{webhook.EventCommentAdded, webhook.EventMerged} {
		t.Run("passes "+event, func(t *testing.T) {
			h := newHarness(t, excluded)
			w := h.signedPost(t, branchPayload(event, "dependabot/x", "release/1"))
			if w.Code != http.StatusOK || decodeBody(t, w)["status"] != "accepted" {
				t.Errorf("want accepted: %d %s", w.Code, w.Body.String())
			}
		})
	}
}

// An excluded repo wins over the branch lists (user, 2026-10-20).
func TestWebhook_ExcludedRepoBeforeExcludedBranch(t *testing.T) {
	h := newHarness(t, func(team *config.Team) {
		team.Review.ExcludeRepos = []string{"*-infra"}
		team.Review.ExcludeSourceBranches = []string{"*"}
	})
	w := h.signedPost(t, infraPayload(webhook.EventOpened))
	wantBody(t, w, http.StatusOK, map[string]any{
		"status": "ignored", "reason": "repo excluded by the team's exclude_repos",
	})
}

func branchPayload(event, from, to string) []byte {
	return []byte(fmt.Sprintf(`{"eventKey":%q,
		"pullRequest":{"id":42,"title":"t",
		"fromRef":{"id":"refs/heads/%s","displayId":%q,"repository":{"slug":"core","project":{"key":"PLAT"}}},
		"toRef":{"id":"refs/heads/%s","displayId":%q,"repository":{"slug":"core","project":{"key":"PLAT"}}},
		"author":{"user":{"name":"alice"}}},
		"comment":{"id":7,"text":"@noergler hi","author":{"name":"alice"}}}`, event, from, from, to, to))
}

// --- dispatch ---------------------------------------------------------------

func TestWebhook_DispatchTable(t *testing.T) {
	cases := []struct {
		event    string
		extra    string
		wantBody map[string]any
		wantCall string
	}{
		{webhook.EventOpened, "",
			map[string]any{"status": "accepted", "pr_id": float64(42), "queue": "queued"}, "review"},
		{webhook.EventFromRefUpdated, "",
			map[string]any{"status": "accepted", "pr_id": float64(42), "queue": "queued"}, "review"},
		{webhook.EventMerged, "",
			map[string]any{"status": "accepted", "reason": "merged-rollup", "queue": "queued"}, "merged"},
		{webhook.EventDeclined, "",
			map[string]any{"status": "accepted", "reason": "declined-rollup", "queue": "queued"}, "declined"},
		// These two keep their body shape: no queue key, even though both go
		// on the queue.
		{webhook.EventDeleted, "",
			map[string]any{"status": "accepted", "reason": "deleted-purge"}, "deleted"},
		{webhook.EventCommentDeleted, `,"comment":{"id":7,"text":"x","author":{"name":"bob"}}`,
			map[string]any{"status": "accepted", "reason": "comment-deleted"}, "comment-deleted"},
		{webhook.EventCommentAdded, `,"comment":{"id":7,"text":"@noergler please look","author":{"name":"bob"}}`,
			map[string]any{"status": "accepted", "reason": "mention", "queue": "queued"}, "mention"},
		// The PR in payloadJSON is not a draft: previousDraft true is the flip.
		{webhook.EventModified, `,"previousDraft":true`,
			map[string]any{"status": "accepted", "reason": "ready-for-review", "queue": "queued"}, "ready-for-review"},
		// A new target runs the SNAPSHOT task alone.
		{webhook.EventModified, `,"previousTarget":{"id":"refs/heads/develop","displayId":"develop"}`,
			map[string]any{"status": "accepted", "reason": "retargeted", "queue": "queued"}, "retargeted"},
	}
	for _, c := range cases {
		t.Run(c.event, func(t *testing.T) {
			h := newHarness(t, nil)
			w := h.signedPost(t, payloadJSON(c.event, c.extra))
			wantBody(t, w, http.StatusOK, c.wantBody)

			if c.wantCall == "review" {
				want := store.PRKey{Project: "PLAT", Repo: "svc", PRID: 42}
				if len(h.q.keys) != 1 || h.q.keys[0] != want {
					t.Fatalf("Submit keys = %+v, want one %+v", h.q.keys, want)
				}
				return
			}
			if len(h.q.tags) != 1 || h.q.tags[0] != "PLAT/svc#42" {
				t.Fatalf("SubmitJob tags = %v, want one PLAT/svc#42", h.q.tags)
			}
			h.q.runAll()
			if got := h.rv.String(); got != c.wantCall {
				t.Errorf("reviewer calls = %q, want %q", got, c.wantCall)
			}
		})
	}
}

// Submit's outcome is passed through, so a superseded push reports it.
func TestWebhook_SupersededOutcomeIsReported(t *testing.T) {
	h := newHarness(t, nil)
	h.q.outcome = "superseded"
	w := h.signedPost(t, payloadJSON(webhook.EventFromRefUpdated, ""))
	wantBody(t, w, http.StatusOK, map[string]any{
		"status": "accepted", "pr_id": float64(42), "queue": "superseded",
	})
}

func TestWebhook_UnhandledPREventIsIgnoredAndWarns(t *testing.T) {
	h := newHarness(t, nil)
	w := h.signedPost(t, payloadJSON("pr:reviewer:approved", ""))
	wantBody(t, w, http.StatusOK, map[string]any{
		"status": "ignored", "reason": "unhandled event: pr:reviewer:approved",
	})
	// The signal that a Bitbucket hook is configured with events we ignore.
	for _, want := range []string{`"log.level":"warn","message":"unhandled event, check your Bitbucket webhook configuration"`,
		`"event":"pr:reviewer:approved"`} {
		if !strings.Contains(h.logs.String(), want) {
			t.Errorf("the unhandled-event warning lacks %s: %s", want, h.logs.String())
		}
	}
	if len(h.q.tags) != 0 || len(h.q.keys) != 0 {
		t.Error("an unhandled event must not reach the queue")
	}
}

// pr:modified also carries title, description, reviewer and target edits,
// and the flip back to draft: none of them is ours, none warns, none queues.
func TestWebhook_ModifiedOtherThanLeavingDraftIsIgnoredQuietly(t *testing.T) {
	cases := map[string][]byte{
		"title edit, no previousDraft": payloadJSON(webhook.EventModified, ""),
		"ready -> draft": []byte(strings.Replace(string(payloadJSON(webhook.EventModified, `,"previousDraft":false`)),
			`"state":"OPEN"`, `"state":"OPEN","draft":true`, 1)),
		"target unchanged": payloadJSON(webhook.EventModified, `,"previousTarget":{"id":"refs/heads/main","displayId":"main"}`),
	}
	for name, body := range cases {
		t.Run(name, func(t *testing.T) {
			h := newHarness(t, nil)
			w := h.signedPost(t, body)
			wantBody(t, w, http.StatusOK, map[string]any{
				"status": "ignored", "reason": "pr modified, not draft -> ready",
			})
			if len(h.q.tags) != 0 || len(h.q.keys) != 0 {
				t.Error("a pr:modified that is not draft -> ready must not reach the queue")
			}
			if strings.Contains(h.logs.String(), "unhandled event") {
				t.Errorf("pr:modified is subscribed, it must not warn: %s", h.logs.String())
			}
		})
	}
}

// A retarget passes the review's exclusions: an excluded branch or repo
// gets no SNAPSHOT task it could never have resolved.
func TestWebhook_RetargetHonoursTheExclusions(t *testing.T) {
	for name, tweak := range map[string]func(*config.Team){
		"target branch": func(team *config.Team) { team.Review.ExcludeTargetBranches = []string{"main"} },
		"repo":          func(team *config.Team) { team.Review.ExcludeRepos = []string{"svc"} },
	} {
		h := newHarness(t, tweak)
		w := h.signedPost(t, payloadJSON(webhook.EventModified, `,"previousTarget":{"id":"refs/heads/develop","displayId":"develop"}`))
		wantBody(t, w, http.StatusOK, map[string]any{"status": "ignored", "reason": "pr modified, not draft -> ready"})
		if len(h.q.tags) != 0 {
			t.Errorf("%s: queued %v", name, h.q.tags)
		}
	}
}

// The handoff is no review: the branch globs carve out reviews only, so a
// draft flip on an excluded branch still reaches the handler.
func TestWebhook_LeavingDraftPassesTheBranchGlobs(t *testing.T) {
	h := newHarness(t, func(team *config.Team) { team.Review.ExcludeSourceBranches = []string{"*"} })
	w := h.signedPost(t, payloadJSON(webhook.EventModified, `,"previousDraft":true`))
	wantBody(t, w, http.StatusOK, map[string]any{
		"status": "accepted", "reason": "ready-for-review", "queue": "queued",
	})
}

// --- the mention gate -------------------------------------------------------

// HandleMention does not check that the comment names the bot, so this gate
// is what stops every comment on every PR becoming an inference call.
func TestWebhook_MentionGate(t *testing.T) {
	cases := []struct {
		name   string
		text   string
		accept bool
	}{
		// The whole name, any case: a longer name is not it.
		{"uppercase", "@NOERGLER please review", true},
		{"another team's bot", "@noergler-teamb hi", false},
		{"no mention", "looks good to me", false},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			h := newHarness(t, nil)
			extra := fmt.Sprintf(`,"comment":{"id":7,"text":%q,"author":{"name":"bob"}}`, c.text)
			w := h.signedPost(t, payloadJSON(webhook.EventCommentAdded, extra))
			got := decodeBody(t, w)
			if c.accept {
				if got["status"] != "accepted" || got["reason"] != "mention" {
					t.Errorf("body = %v, want an accepted mention", got)
				}
				return
			}
			if got["status"] != "ignored" || got["reason"] != "comment without mention" {
				t.Errorf("body = %v, want ignored", got)
			}
			if len(h.q.tags) != 0 {
				t.Error("a comment without a mention must not reach the queue")
			}
		})
	}
}

// A reply without a mention may be on a finding thread: it is queued for the
// worker to check, and the route itself touches no store. A top-level
// comment, or an empty reply, stays "comment without mention"; a mention in
// a reply is still a mention.
func TestWebhook_ReplyWithoutMentionIsQueuedForTheFindingCheck(t *testing.T) {
	cases := []struct {
		name, extra, reason string
		call                string
	}{
		{"reply", `,"commentParentId":501,"comment":{"id":7,"text":"we do this in the UI","author":{"name":"bob"}}`, "reply", "finding-reply"},
		{"top-level", `,"comment":{"id":7,"text":"we do this in the UI","author":{"name":"bob"}}`, "comment without mention", ""},
		// Tried as a finding reply first; not one (the fake says so), so a
		// mention after all.
		{"reply with a mention", `,"commentParentId":501,"comment":{"id":7,"text":"@noergler why?","author":{"name":"bob"}}`, "mention", "finding-reply,mention"},
		// The bot's own "Fixed in" reply never becomes a job.
		{"the bot's own reply", `,"commentParentId":501,"comment":{"id":7,"text":"Fixed in abc.","author":{"name":"noergler"}}`, "comment without mention", ""},
		// Tagging someone else addresses them, on any thread (user,
		// 2026-11-16); with the bot tagged too it is the bot's again.
		{"reply tagging someone else", `,"commentParentId":501,"comment":{"id":7,"text":"@SJH , damit das funktioniert","author":{"name":"bob"}}`, "reply to someone else", ""},
		{"reply tagging the bot and someone else", `,"commentParentId":501,"comment":{"id":7,"text":"@sjh @noergler stimmt das?","author":{"name":"bob"}}`, "mention", "finding-reply,mention"},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			h := newHarness(t, nil)
			got := decodeBody(t, h.signedPost(t, payloadJSON(webhook.EventCommentAdded, c.extra)))
			if got["reason"] != c.reason {
				t.Fatalf("body = %v, want reason %q", got, c.reason)
			}
			h.q.runAll()
			if call := h.rv.String(); call != c.call {
				t.Errorf("handler = %q, want %q", call, c.call)
			}
		})
	}
}

// An @mention on a finding thread that the finding handler takes never
// reaches the Q&A.
func TestWebhook_MentionReplyOnAFindingStaysWithTheFinding(t *testing.T) {
	h := newHarness(t, nil)
	h.rv.replyHandled = true
	extra := `,"commentParentId":501,"comment":{"id":7,"text":"@noergler we do this in the UI","author":{"name":"bob"}}`
	_ = h.signedPost(t, payloadJSON(webhook.EventCommentAdded, extra))
	h.q.runAll()
	if got := h.rv.String(); got != "finding-reply" {
		t.Errorf("handlers = %q, want the finding reply alone", got)
	}
}

// A comment event with no comment object must not panic.
func TestWebhook_CommentEventWithoutACommentObject(t *testing.T) {
	h := newHarness(t, nil)
	w := h.signedPost(t, payloadJSON(webhook.EventCommentAdded, ""))
	wantBody(t, w, http.StatusOK, map[string]any{
		"status": "ignored", "reason": "comment without mention",
	})
}

// --- REVIEW_IGNORE_SOURCE_BRANCH_PREFIXES ------------------------------------

// withPrefixes re-registers the routes with other instance prefixes.
func (h *harness) withPrefixes(prefixes []string) {
	h.srv = newServer(h)
	Register(h.srv, Deps{Teams: h.reg, Queue: h.q, Log: h.log, BotUsername: testBot, IgnoreSourceBranchPrefixes: prefixes})
}

// fromPayload is payloadJSON with another source ref on PLAT/svc; an empty
// displayID leaves the ref id alone to name the branch.
func fromPayload(event, id, displayID, extra string) []byte {
	ref := fmt.Sprintf(`"fromRef":{"id":%q,`, id)
	if displayID != "" {
		ref += fmt.Sprintf(`"displayId":%q,`, displayID)
	}
	return []byte(strings.Replace(string(payloadJSON(event, extra)),
		`"fromRef":{"id":"refs/heads/f","displayId":"f",`, ref, 1))
}

func scanPayload(event, extra string) []byte {
	return fromPayload(event, "refs/heads/maloney/security-scan-2026-12-14", "maloney/security-scan-2026-12-14", extra)
}

func wantIgnoredSourceBranch(t *testing.T, h *harness, w *httptest.ResponseRecorder) {
	t.Helper()
	wantBody(t, w, http.StatusOK, map[string]any{"status": "ignored", "reason": "source branch ignored by the instance"})
	if len(h.q.keys)+len(h.q.tags) != 0 {
		t.Errorf("queued %v %v", h.q.keys, h.q.tags)
	}
	if got := h.rv.String(); got != "" {
		t.Errorf("reviewer calls = %q", got)
	}
}

// Another service's PRs are left alone on every event, each of which would
// otherwise be queued: no review, no rollup, no purge, no answer.
func TestWebhook_IgnoredSourceBranchPrefixDropsEveryEvent(t *testing.T) {
	cases := []struct{ name, event, extra string }{
		{"opened", webhook.EventOpened, ""},
		{"push", webhook.EventFromRefUpdated, ""},
		{"merged", webhook.EventMerged, ""},
		{"declined", webhook.EventDeclined, ""},
		{"deleted", webhook.EventDeleted, ""},
		{"draft -> ready", webhook.EventModified, `,"previousDraft":true`},
		{"retarget", webhook.EventModified, `,"previousTarget":{"id":"refs/heads/develop","displayId":"develop"}`},
		{"mention", webhook.EventCommentAdded, `,"comment":{"id":7,"text":"@noergler please look","author":{"name":"bob"}}`},
		{"reply", webhook.EventCommentAdded, `,"commentParentId":501,"comment":{"id":7,"text":"why?","author":{"name":"bob"}}`},
		{"comment deleted", webhook.EventCommentDeleted, `,"comment":{"id":7,"text":"x","author":{"name":"bob"}}`},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			h := newHarness(t, nil)
			wantIgnoredSourceBranch(t, h, h.signedPost(t, scanPayload(c.event, c.extra)))
			logs := h.logs.String()
			for _, want := range []string{"source branch has an ignored prefix", `"team":"platform"`,
				`"prefix":"maloney/security-scan-"`, `"pr_id":42`, `"event":"` + c.event + `"`} {
				if !strings.Contains(logs, want) {
					t.Errorf("log lacks %s: %s", want, logs)
				}
			}
		})
	}
}

// A bare ref id is matched without refs/heads/, and only the source branch,
// case-sensitively, as a plain prefix, counts: a person's branch under
// maloney/ is still reviewed.
func TestWebhook_IgnoredSourceBranchPrefixMatching(t *testing.T) {
	ignored := map[string][]byte{
		"ref id only": fromPayload(webhook.EventOpened, "refs/heads/maloney/security-scan-x", "", ""),
	}
	for name, body := range ignored {
		t.Run(name, func(t *testing.T) {
			h := newHarness(t, nil)
			wantIgnoredSourceBranch(t, h, h.signedPost(t, body))
		})
	}
	reviewed := map[string][]byte{
		"a person's branch": fromPayload(webhook.EventOpened, "refs/heads/maloney/feature-x", "maloney/feature-x", ""),
		"other case":        fromPayload(webhook.EventOpened, "refs/heads/Maloney/security-scan-x", "Maloney/security-scan-x", ""),
		"not a prefix":      fromPayload(webhook.EventOpened, "refs/heads/x/maloney/security-scan-x", "x/maloney/security-scan-x", ""),
		"target branch": []byte(strings.Replace(string(payloadJSON(webhook.EventOpened, "")),
			`"toRef":{"id":"refs/heads/main","displayId":"main"`,
			`"toRef":{"id":"refs/heads/maloney/security-scan-x","displayId":"maloney/security-scan-x"`, 1)),
	}
	for name, body := range reviewed {
		t.Run(name, func(t *testing.T) {
			h := newHarness(t, nil)
			w := h.signedPost(t, body)
			wantBody(t, w, http.StatusOK, map[string]any{"status": "accepted", "pr_id": float64(42), "queue": "queued"})
			if len(h.q.keys) != 1 {
				t.Errorf("Submit keys = %v, want one", h.q.keys)
			}
		})
	}
}

// Several prefixes each match; none configured (blank) ignores nothing.
func TestWebhook_IgnoredSourceBranchPrefixList(t *testing.T) {
	h := newHarness(t, nil)
	h.withPrefixes([]string{"bot/", "maloney/security-scan-"})
	for _, from := range []string{"bot/x", "maloney/security-scan-y"} {
		wantIgnoredSourceBranch(t, h, h.signedPost(t, fromPayload(webhook.EventOpened, "refs/heads/"+from, from, "")))
	}

	h = newHarness(t, nil)
	h.withPrefixes([]string{})
	w := h.signedPost(t, scanPayload(webhook.EventOpened, ""))
	wantBody(t, w, http.StatusOK, map[string]any{"status": "accepted", "pr_id": float64(42), "queue": "queued"})
}

// Last before dispatch: an excluded repo and a blocked own account still
// answer with their own reason.
func TestWebhook_IgnoredSourceBranchPrefixComesLast(t *testing.T) {
	t.Run("exclude_repos", func(t *testing.T) {
		h := newHarness(t, func(team *config.Team) { team.Review.ExcludeRepos = []string{"svc"} })
		w := h.signedPost(t, scanPayload(webhook.EventOpened, ""))
		wantBody(t, w, http.StatusOK, map[string]any{
			"status": "ignored", "reason": "repo excluded by the team's exclude_repos",
		})
	})
	t.Run("exclude_source_branches", func(t *testing.T) {
		h := newHarness(t, func(team *config.Team) { team.Review.ExcludeSourceBranches = []string{"maloney/*"} })
		w := h.signedPost(t, scanPayload(webhook.EventOpened, ""))
		wantBody(t, w, http.StatusOK, map[string]any{
			"status": "ignored", "reason": "branch excluded by the team's exclude_source_branches",
		})
	})
	t.Run("blocked account", func(t *testing.T) {
		h := newHarness(t, nil)
		h.withAccounts(t, map[teams.Kind]teams.Opened{teams.KindBitbucket: {Username: "plat-bot", Undecryptable: true}})
		got := decodeBody(t, h.signedPost(t, scanPayload(webhook.EventOpened, "")))
		if got["status"] != "ignored" || !strings.Contains(fmt.Sprint(got["reason"]), "undecryptable") {
			t.Errorf("= %v, want the blocked account's reason", got)
		}
	})
}

// The real Reviewer must satisfy the interface the fake stands in for.
var _ teams.Reviewer = (*review.Reviewer)(nil)
