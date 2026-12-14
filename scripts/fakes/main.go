// Command fakes serves stand-ins for the services noergler talks to, so the
// smoke script and a local `serve` can boot without the real ones.
//
// Covers what startup and one replayed webhook touch: the Bitbucket and Jira
// probes, the riptide ping, and the gateway (model listing plus completions).
// Also one day of the security scan: a project with a vulnerable repo and an
// archived one, the branch, marker commit and PR the report writes, and the
// scan and judge answers.
//
// Usage: fakes [-addr :18099]
package main

import (
	"bytes"
	"encoding/json"
	"flag"
	"fmt"
	"image"
	"image/color"
	"image/png"
	"io"
	"log"
	"maps"
	"net/http"
	"slices"
	"strconv"
	"strings"
	"sync"
)

// readBody drains r.Body for decoding; a read failure logs and yields nil.
func readBody(kind string, r *http.Request) []byte {
	body, err := io.ReadAll(r.Body)
	if err != nil {
		log.Printf("read %s body: %v", kind, err)
		return nil
	}
	return body
}

// posted holds the comment bodies this process accepted, keyed by the id it
// handed out, so a GET of one can answer with the text instead of a 404.
// taskState holds the state (OPEN, RESOLVED) of the ones posted as tasks
// (blocker-comments), so a GET reports them as Bitbucket does: severity
// BLOCKER and the state a resolve set.
var (
	postedMu  sync.Mutex
	posted    = map[string]string{}
	taskState = map[string]string{}
)

// Onboarding state. The webhooks have to survive between requests: onboarding
// is a write followed by a read, and a stateless fake would answer the status
// call with "missing" no matter what the onboard call did, so the smoke check
// would pass without proving anything.
//
// Keyed by the target path ("PROJ" or "PROJ/repo"), which is what the client
// addresses; the values are the bodies as Bitbucket would hand them back.
var (
	hooksMu  sync.Mutex
	hooks    = map[string][]map[string]any{}
	hookSeq  = 5000
	projRepo = map[string][]string{}
)

// adminToken is the token scripts/smoke.sh sends for the calls that are supposed
// to succeed. Onboarding proves admin rights by listing webhooks, so the
// listing has to refuse a non-admin token too, not just the writes: were only
// the writes gated, a non-admin `status` would read "ok" and the negative case
// in the smoke run would prove nothing.
const adminToken = "admin-token"

// accounts is who each token the smoke run uses belongs to: the shared bot
// ("t", as BITBUCKET_TOKEN), the admin, and a team's own bot that the run
// pushes through PUT /teams/{team}/credentials. revokedToken is refused by
// Bitbucket and Jira alike.
var accounts = map[string]string{"t": "bot", adminToken: "admin", "team-bot-token": "team-bot"}

const revokedToken = "revoked-token"

// isAdmin reports whether this request carries the admin token.
func isAdmin(r *http.Request) bool {
	return strings.TrimSpace(r.Header.Get("Authorization")) == "Bearer "+adminToken
}

// denyNonAdmin answers 401 the way Bitbucket does when a token lacks the
// rights, and reports whether it handled the request.
func denyNonAdmin(w http.ResponseWriter, r *http.Request) bool {
	if isAdmin(r) {
		return false
	}
	log.Printf("onboarding: refused %s %s (non-admin token)", r.Method, r.URL.Path)
	w.WriteHeader(http.StatusUnauthorized)
	writeJSON(w, r, map[string]any{"errors": []any{map[string]any{
		"message": "You are not permitted to access this resource"}}})
	return true
}

// storedConfiguration is what a listing reports for a hook's configuration.
// Bitbucket never hands the stored secret back, but it does return the object,
// and onboarding's diff only asks whether it is non-empty: an empty map reads
// as "secret unset" and every status call would then report the hook stale.
func storedConfiguration() map[string]any {
	return map[string]any{"secret": "***"}
}

// hookIDOf reads a stored hook's id. It went in as an int and comes back out
// as one, but a decoded body would carry a float64, so both are accepted.
func hookIDOf(h map[string]any) int {
	switch v := h["id"].(type) {
	case int:
		return v
	case float64:
		return int(v)
	}
	return 0
}

// target is the key both webhook paths share: a project, or a repo under it.
func target(r *http.Request) string {
	if repo := r.PathValue("repo"); repo != "" {
		return r.PathValue("project") + "/" + repo
	}
	return r.PathValue("project")
}

// writePage answers with one full page. The client's paged() stops on
// isLastPage, so a single page is all any of these listings needs.
func writePage(w http.ResponseWriter, r *http.Request, values []map[string]any) {
	if values == nil {
		values = []map[string]any{}
	}
	writeJSON(w, r, map[string]any{
		"values": values, "size": len(values), "start": 0,
		"limit": len(values), "isLastPage": true,
	})
}

func main() {
	addr := flag.String("addr", ":18099", "listen address")
	flag.Parse()

	mux := http.NewServeMux()

	// Bitbucket: the startup connectivity probe, and the identity proof of a
	// team's own bot. Like Bitbucket, it names the token's account in
	// X-AUSERNAME; the revoked token is refused.
	mux.HandleFunc("GET /rest/api/1.0/application-properties", func(w http.ResponseWriter, r *http.Request) {
		token := strings.TrimPrefix(r.Header.Get("Authorization"), "Bearer ")
		if token == revokedToken {
			w.WriteHeader(http.StatusUnauthorized)
			writeJSON(w, r, map[string]any{"errors": []any{map[string]any{"message": "Authentication failed"}}})
			return
		}
		if who, ok := accounts[token]; ok {
			w.Header().Set("X-AUSERNAME", who)
		}
		writeJSON(w, r, map[string]any{"version": "8.19.2", "displayName": "Bitbucket"})
	})

	// Jira: the startup identity probe, and a team token's proof.
	mux.HandleFunc("GET /rest/api/2/myself", func(w http.ResponseWriter, r *http.Request) {
		if strings.TrimPrefix(r.Header.Get("Authorization"), "Bearer ") == revokedToken {
			w.WriteHeader(http.StatusUnauthorized)
			return
		}
		writeJSON(w, r, map[string]any{"name": "noergler", "displayName": "Noergler Bot"})
	})

	// Riptide: the per-team startup ping. A request without a bearer token gets
	// the 401 that disables a team, so that path can be exercised too.
	mux.HandleFunc("GET /auth/ping", func(w http.ResponseWriter, r *http.Request) {
		if !strings.HasPrefix(r.Header.Get("Authorization"), "Bearer ") {
			w.WriteHeader(http.StatusUnauthorized)
			writeJSON(w, r, map[string]any{"detail": "missing token"})
			return
		}
		writeJSON(w, r, map[string]any{"status": "ok", "team": "smoke"})
	})

	// Riptide: swallow rollups so a local run does not error on them.
	mux.HandleFunc("POST /webhooks/noergler", func(w http.ResponseWriter, r *http.Request) {
		log.Printf("riptide rollup received")
		w.WriteHeader(http.StatusAccepted)
	})

	// Bitbucket: the PR diff the review path fetches.
	mux.HandleFunc("GET /rest/api/1.0/projects/{project}/repos/{repo}/pull-requests/{id}/diff",
		func(w http.ResponseWriter, r *http.Request) {
			// A scan PR is never reviewed: its diff fetched is the tripwire.
			if id, _ := strconv.Atoi(r.PathValue("id")); isScanPR(id) {
				log.Printf("scan: PR diff fetched #%d (a review started)", id)
			}
			w.Header().Set("Content-Type", "text/plain")
			_, _ = w.Write([]byte(sampleDiff))
		})

	// Bitbucket: the PR's file list. Only the too-large log path asks for it,
	// to name the files a diff too big to fetch would have touched. Paths
	// match sampleDiff, plus one the diff does not carry: past the byte cap is
	// exactly where this endpoint earns its keep.
	mux.HandleFunc("GET /rest/api/1.0/projects/{project}/repos/{repo}/pull-requests/{id}/changes",
		func(w http.ResponseWriter, r *http.Request) {
			// The base is targetCommit, the head the webhook's fromRef: the
			// screenshot's before and after are served at those two.
			writeJSON(w, r, map[string]any{
				"fromHash": targetCommit,
				"toHash":   "abc123def456",
				"values": []any{
					map[string]any{"nodeType": "FILE", "type": "MODIFY", "path": map[string]any{"toString": "a.go"}},
					map[string]any{"nodeType": "FILE", "type": "MODIFY", "path": map[string]any{"toString": "util.py"}},
					map[string]any{"nodeType": "FILE", "type": "ADD", "path": map[string]any{"toString": "fixtures/big.json"}},
					map[string]any{"nodeType": "FILE", "type": "MODIFY", "fromContentId": "5555555", "contentId": "6666666",
						"path": map[string]any{"toString": sampleScreenshot}},
				},
				"isLastPage": true,
			})
		})

	// Bitbucket: the repo's default branch, which the SNAPSHOT task compares
	// the PR's target with. sampleDiff touches no build file, so no task.
	mux.HandleFunc("GET /rest/api/1.0/projects/{project}/repos/{repo}/default-branch",
		func(w http.ResponseWriter, r *http.Request) {
			writeJSON(w, r, map[string]any{"id": "refs/heads/master", "displayId": "master", "type": "BRANCH"})
		})

	// Bitbucket: raw file bodies. AGENTS.md is the repo instructions the
	// reviewer requires; anything else is a file it wants to expand context
	// from. A 404 here is a real answer, not a gap in the fake.
	mux.HandleFunc("GET /rest/api/1.0/projects/{project}/repos/{repo}/raw/{path...}",
		func(w http.ResponseWriter, r *http.Request) {
			path := r.PathValue("path")
			// The scanned repo serves its own files, and only at a commit
			// it has: a read at any other is the 404 Bitbucket gives.
			if r.PathValue("repo") == scanRepo {
				body, ok := scanFiles[path]
				if !ok || !scanCommitKnown(r.PathValue("project"), r.URL.Query().Get("at")) {
					w.WriteHeader(http.StatusNotFound)
					writeJSON(w, r, map[string]any{"errors": []any{map[string]any{"message": "no such file"}}})
					return
				}
				w.Header().Set("Content-Type", "text/plain")
				_, _ = w.Write([]byte(body))
				return
			}
			if path == "AGENTS.md" {
				w.Header().Set("Content-Type", "text/plain")
				_, _ = w.Write([]byte("# Rules\n\nBe terse.\n"))
				return
			}
			// A nested one above the screenshot: the review carries it after
			// the root's, and the summary and run page name it.
			if path == "e2e/AGENTS.md" {
				w.Header().Set("Content-Type", "text/plain")
				_, _ = w.Write([]byte("# E2E\n\n- [blocking] Snapshots are regenerated, never edited.\n"))
				return
			}
			if body, ok := sampleFiles[path]; ok {
				w.Header().Set("Content-Type", "text/plain")
				_, _ = w.Write([]byte(body))
				return
			}
			if path == sampleScreenshot {
				w.Header().Set("Content-Type", "image/png")
				_, _ = w.Write(screenshotPNG(r.URL.Query().Get("at")))
				return
			}
			w.WriteHeader(http.StatusNotFound)
			writeJSON(w, r, map[string]any{"errors": []any{map[string]any{"message": "no such file"}}})
		})

	// Bitbucket: the comments the review posts. Both the inline comments and
	// the summary land here, and a blocking finding's task on
	// blocker-comments (a task is a comment, one id space); the id lets the
	// store record them.
	commentID := 1000
	postComment := func(w http.ResponseWriter, r *http.Request) {
		body := readBody("comment", r)
		// Keep the text so a later GET of this id can return it rather
		// than 404, which both implementations read as "deleted".
		//
		// The id is handed out under the same lock that stores the text:
		// two concurrent posts reading the counter would otherwise get the
		// same id, and the second would overwrite the first, so a GET
		// would answer with the wrong comment. The posts are interleaved,
		// so this is reachable.
		var c struct {
			Text   string
			Anchor json.RawMessage `json:"anchor"`
		}
		_ = json.Unmarshal(body, &c)
		postedMu.Lock()
		commentID++
		id := commentID
		posted[strconv.Itoa(id)] = c.Text
		if strings.HasSuffix(r.URL.Path, "/blocker-comments") {
			taskState[strconv.Itoa(id)] = "OPEN"
		}
		postedMu.Unlock()
		log.Printf("comment posted id=%d", id)
		if pr, _ := strconv.Atoi(r.PathValue("id")); isScanPR(pr) {
			// Not "comment posted": smoke.sh counts those lines as is.
			log.Printf("scan: finding comment on PR #%d id=%d", pr, id)
		}
		w.WriteHeader(http.StatusCreated)
		// The anchor is echoed as received, as Bitbucket does: a range post
		// finds its multilineMarker and takes the success path.
		created := map[string]any{"id": id, "version": 0}
		if len(c.Anchor) > 0 {
			created["anchor"] = c.Anchor
		}
		writeJSON(w, r, created)
	}
	mux.HandleFunc("POST /rest/api/1.0/projects/{project}/repos/{repo}/pull-requests/{id}/comments", postComment)
	mux.HandleFunc("POST /rest/api/1.0/projects/{project}/repos/{repo}/pull-requests/{id}/blocker-comments", postComment)

	// Bitbucket: reading one comment back. Both implementations fetch the
	// summary they recorded to see whether a human deleted it, and a 404 here
	// means "deleted", which makes the PR ignored from then on. Serving the
	// bodies posted in this process keeps a second replay on the review path
	// instead of that branch.
	mux.HandleFunc("GET /rest/api/1.0/projects/{project}/repos/{repo}/pull-requests/{id}/comments/{commentID}",
		func(w http.ResponseWriter, r *http.Request) {
			id := r.PathValue("commentID")
			postedMu.Lock()
			text, ok := posted[id]
			state, task := taskState[id]
			postedMu.Unlock()
			if !ok {
				w.WriteHeader(http.StatusNotFound)
				writeJSON(w, r, map[string]any{"errors": []any{map[string]any{"message": "no such comment"}}})
				return
			}
			n, _ := strconv.Atoi(id)
			c := map[string]any{"id": n, "text": text, "version": 0}
			if task {
				c["severity"], c["state"] = "BLOCKER", state
			}
			writeJSON(w, r, c)
		})

	// Bitbucket: editing a comment in place. A re-review updates its summary
	// rather than posting a second one, so without this the two sides diverge
	// on comment count for a reason that is the fake's, not theirs.
	mux.HandleFunc("PUT /rest/api/1.0/projects/{project}/repos/{repo}/pull-requests/{id}/comments/{commentID}",
		func(w http.ResponseWriter, r *http.Request) {
			id := r.PathValue("commentID")
			body := readBody("comment-update", r)
			var c struct {
				Text           *string `json:"text"`
				Version        int     `json:"version"`
				ThreadResolved bool    `json:"threadResolved"`
				State          string  `json:"state"`
			}
			_ = json.Unmarshal(body, &c)
			postedMu.Lock()
			text, known := posted[id]
			// A resolve sends no text: the comment keeps the one it had.
			if known && c.Text != nil {
				text = *c.Text
				posted[id] = text
			}
			// A task's resolve (ResolveTask) sends its state.
			if _, task := taskState[id]; task && c.State != "" {
				taskState[id] = c.State
			}
			postedMu.Unlock()
			if !known {
				w.WriteHeader(http.StatusNotFound)
				writeJSON(w, r, map[string]any{"errors": []any{map[string]any{"message": "no such comment"}}})
				return
			}
			log.Printf("comment updated id=%s resolved=%t", id, c.ThreadResolved)
			n, _ := strconv.Atoi(id)
			writeJSON(w, r, map[string]any{"id": n, "text": text, "version": c.Version + 1})
		})

	// Gateway: the model listing per-team startup reads the context window
	// from. The id is the gateway alias, not the llmwire profile id, and
	// max_input_tokens must clear the 900K floor or the team is disabled.
	mux.HandleFunc("GET /models", func(w http.ResponseWriter, r *http.Request) {
		writeJSON(w, r, map[string]any{"object": "list", "data": []any{
			map[string]any{
				"id":                gatewayAlias,
				"object":            "model",
				"max_input_tokens":  1_000_000,
				"max_output_tokens": 128_000,
			},
		}})
	})

	// Gateway: completions. Two callers share this endpoint. The startup ping
	// wants any non-empty reply; a review wants a schema-valid object. They
	// are told apart by response_format, which only the review sends.
	mux.HandleFunc("POST /chat/completions", func(w http.ResponseWriter, r *http.Request) {
		body, err := io.ReadAll(r.Body)
		if err != nil {
			log.Printf("read completions body: %v", err)
		}
		var req struct {
			ResponseFormat json.RawMessage `json:"response_format"`
			Tools          []json.RawMessage
			Messages       []struct {
				Role    string `json:"role"`
				Content any    `json:"content"`
			} `json:"messages"`
		}
		_ = json.Unmarshal(body, &req)

		content := "ok"
		if len(req.ResponseFormat) > 0 {
			content = cannedReview
			// The security scan's two calls are told apart by their
			// schema name; every other schema keeps the canned review.
			var rf struct {
				JSONSchema struct {
					Name string `json:"name"`
				} `json:"json_schema"`
			}
			_ = json.Unmarshal(req.ResponseFormat, &rf)
			switch rf.JSONSchema.Name {
			case "security_scan":
				content = cannedScan()
				log.Printf("gateway: security_scan answered")
			case "security_judge":
				var critical, total int
				content, critical, total = cannedJudge(userText(req.Messages))
				log.Printf("gateway: security_judge answered: %d critical of %d", critical, total)
			}
		}
		// Every call streams. LiteLLM writes its cost header as 0 on a
		// stream; the price rides usage.cost, as with
		// include_cost_in_streaming_usage, so the run stores a cost instead of
		// falling open to NULL.
		w.Header().Set("x-litellm-response-cost", "0")
		message := map[string]any{"role": "assistant", "content": content}
		finish := "stop"
		// A Q&A with tools on offer: one round asking for pr_status, then the
		// answer quoting what the tool returned, so the log shows the loop.
		if len(req.Tools) > 0 || hasToolResult(req.Messages) {
			if result, ok := lastToolResult(req.Messages); ok {
				answer, _ := json.Marshal(map[string]any{"answer": "pr_status said: " + result})
				message["content"] = string(answer)
			} else {
				message["content"] = ""
				message["tool_calls"] = []any{map[string]any{"id": "call_1", "type": "function",
					"function": map[string]any{"name": "pr_status", "arguments": "{}"}}}
				finish = "tool_calls"
			}
		}
		if tc, ok := message["tool_calls"].([]any); ok {
			for i, c := range tc {
				c.(map[string]any)["index"] = i
			}
		}
		writeSSE(w, r,
			map[string]any{"id": "chatcmpl-fake", "object": "chat.completion.chunk", "model": gatewayAlias,
				"choices": []any{map[string]any{"index": 0, "finish_reason": finish, "delta": message}}},
			map[string]any{"id": "chatcmpl-fake", "object": "chat.completion.chunk", "model": gatewayAlias,
				"choices": []any{}, "usage": map[string]any{"prompt_tokens": 1200, "completion_tokens": 300,
					"total_tokens": 1500, "cost": 0.0123}})
	})

	// -- Bitbucket: the onboarding surface -- //
	//
	// Everything below exists for the /onboard route, which writes webhooks
	// into a customer's Bitbucket with a human's admin token. It is the
	// riskiest thing this service does and the smoke run had no coverage of
	// it at all; these eight handlers are what backend/internal/onboarding's
	// AdminClient and BotClient need to run end to end.

	// The bot proving it can read a project. On the bot's own token, so it is
	// deliberately not gated on the admin one.
	//
	// A project whose key ends in NOREAD is refused, so the smoke run has a
	// target the bot cannot read. Without one the grant-bot path is
	// unreachable: onboarding only grants when the bot's own read fails, so
	// against a fake that answers every read the grant is correctly skipped
	// and the call proves nothing.
	mux.HandleFunc("GET /rest/api/1.0/projects/{project}", func(w http.ResponseWriter, r *http.Request) {
		project := r.PathValue("project")
		if strings.HasSuffix(project, "NOREAD") && !isAdmin(r) {
			w.WriteHeader(http.StatusNotFound)
			writeJSON(w, r, map[string]any{"errors": []any{map[string]any{
				"message": "Project " + project + " does not exist or you do not have permission"}}})
			return
		}
		writeJSON(w, r, map[string]any{"key": project, "id": 1, "name": project, "public": false})
	})

	// The bot proving it can read a repo, and the scan reading one (its id
	// for the default reviewers, its archived flag).
	mux.HandleFunc("GET /rest/api/1.0/projects/{project}/repos/{repo}", func(w http.ResponseWriter, r *http.Request) {
		writeJSON(w, r, repoJSON(r.PathValue("project"), r.PathValue("repo")))
	})

	// Every repo in a project, which the stray-hook sweep walks on the
	// admin's token. The scan's inventory lists with archived=ALL on the
	// bot's: it gets the scan repos, and the NOREAD project the 404 the bot
	// gets for the project itself.
	mux.HandleFunc("GET /rest/api/1.0/projects/{project}/repos", func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Query().Has("archived") {
			project := r.PathValue("project")
			if strings.HasSuffix(project, "NOREAD") && !isAdmin(r) {
				w.WriteHeader(http.StatusNotFound)
				writeJSON(w, r, map[string]any{"errors": []any{map[string]any{
					"message": "Project " + project + " does not exist or you do not have permission"}}})
				return
			}
			log.Printf("scan: repos listed %s archived=%s", project, r.URL.Query().Get("archived"))
			writePage(w, r, []map[string]any{repoJSON(project, scanRepo), repoJSON(project, archivedRepo)})
			return
		}
		if denyNonAdmin(w, r) {
			return
		}
		project := r.PathValue("project")
		hooksMu.Lock()
		slugs := append([]string(nil), projRepo[project]...)
		hooksMu.Unlock()
		values := make([]map[string]any, 0, len(slugs))
		for _, slug := range slugs {
			values = append(values, map[string]any{
				"slug": slug, "name": slug,
				"project": map[string]any{"key": project},
			})
		}
		writePage(w, r, values)
	})

	// Listing the hooks on a project or a repo. This doubles as onboarding's
	// admin-rights proof, hence the gate.
	listHooks := func(w http.ResponseWriter, r *http.Request) {
		if denyNonAdmin(w, r) {
			return
		}
		hooksMu.Lock()
		got := append([]map[string]any(nil), hooks[target(r)]...)
		hooksMu.Unlock()
		writePage(w, r, got)
	}
	mux.HandleFunc("GET /rest/api/1.0/projects/{project}/webhooks", listHooks)
	mux.HandleFunc("GET /rest/api/1.0/projects/{project}/repos/{repo}/webhooks", listHooks)

	// Creating a hook. The stored body is what a later listing returns, minus
	// the secret: Bitbucket never hands that back, and onboarding's diff only
	// checks that `configuration` is non-empty.
	createHook := func(w http.ResponseWriter, r *http.Request) {
		if denyNonAdmin(w, r) {
			return
		}
		var body map[string]any
		if err := json.NewDecoder(r.Body).Decode(&body); err != nil {
			w.WriteHeader(http.StatusBadRequest)
			writeJSON(w, r, map[string]any{"errors": []any{map[string]any{"message": "bad body"}}})
			return
		}
		key := target(r)
		hooksMu.Lock()
		hookSeq++
		id := hookSeq
		body["id"] = id
		body["configuration"] = storedConfiguration()
		hooks[key] = append(hooks[key], body)
		if repo := r.PathValue("repo"); repo != "" {
			project := r.PathValue("project")
			if !slices.Contains(projRepo[project], repo) {
				projRepo[project] = append(projRepo[project], repo)
			}
		}
		hooksMu.Unlock()
		log.Printf("onboarding: webhook created target=%s id=%d", key, id)
		w.WriteHeader(http.StatusCreated)
		writeJSON(w, r, body)
	}
	mux.HandleFunc("POST /rest/api/1.0/projects/{project}/webhooks", createHook)
	mux.HandleFunc("POST /rest/api/1.0/projects/{project}/repos/{repo}/webhooks", createHook)

	// Replacing a hook's settings.
	updateHook := func(w http.ResponseWriter, r *http.Request) {
		if denyNonAdmin(w, r) {
			return
		}
		var body map[string]any
		if err := json.NewDecoder(r.Body).Decode(&body); err != nil {
			w.WriteHeader(http.StatusBadRequest)
			writeJSON(w, r, map[string]any{"errors": []any{map[string]any{"message": "bad body"}}})
			return
		}
		id, _ := strconv.Atoi(r.PathValue("webhookID"))
		key := target(r)
		hooksMu.Lock()
		found := false
		for i, h := range hooks[key] {
			if hookIDOf(h) == id {
				body["id"] = id
				body["configuration"] = storedConfiguration()
				hooks[key][i] = body
				found = true
				break
			}
		}
		hooksMu.Unlock()
		if !found {
			w.WriteHeader(http.StatusNotFound)
			writeJSON(w, r, map[string]any{"errors": []any{map[string]any{"message": "no such webhook"}}})
			return
		}
		log.Printf("onboarding: webhook updated target=%s id=%d", key, id)
		writeJSON(w, r, body)
	}
	mux.HandleFunc("PUT /rest/api/1.0/projects/{project}/webhooks/{webhookID}", updateHook)
	mux.HandleFunc("PUT /rest/api/1.0/projects/{project}/repos/{repo}/webhooks/{webhookID}", updateHook)

	// Removing a hook, which is what `remove` does once its checks pass.
	deleteHook := func(w http.ResponseWriter, r *http.Request) {
		if denyNonAdmin(w, r) {
			return
		}
		id, _ := strconv.Atoi(r.PathValue("webhookID"))
		key := target(r)
		hooksMu.Lock()
		kept := hooks[key][:0]
		for _, h := range hooks[key] {
			if hookIDOf(h) != id {
				kept = append(kept, h)
			}
		}
		hooks[key] = kept
		hooksMu.Unlock()
		log.Printf("onboarding: webhook deleted target=%s id=%d", key, id)
		w.WriteHeader(http.StatusNoContent)
	}
	mux.HandleFunc("DELETE /rest/api/1.0/projects/{project}/webhooks/{webhookID}", deleteHook)
	mux.HandleFunc("DELETE /rest/api/1.0/projects/{project}/repos/{repo}/webhooks/{webhookID}", deleteHook)

	// Granting the bot write access. Bitbucket takes this as query parameters,
	// not a body, so the log line records them for the smoke run to assert on.
	//
	// The grant is also REMEMBERED, because the status check reads it back:
	// answering a canned permission would let the onboarder claim the bot can
	// comment on a target nothing ever granted.
	var permMu sync.Mutex
	granted := map[string]string{}
	grantPerm := func(w http.ResponseWriter, r *http.Request) {
		if denyNonAdmin(w, r) {
			return
		}
		name, perm := r.URL.Query().Get("name"), r.URL.Query().Get("permission")
		permMu.Lock()
		granted[target(r)+"\x00"+name] = perm
		permMu.Unlock()
		log.Printf("onboarding: permission granted target=%s name=%s permission=%s",
			target(r), name, perm)
		w.WriteHeader(http.StatusNoContent)
	}
	mux.HandleFunc("PUT /rest/api/1.0/projects/{project}/permissions/users", grantPerm)
	mux.HandleFunc("PUT /rest/api/1.0/projects/{project}/repos/{repo}/permissions/users", grantPerm)

	// Reading a user's effective permission, which is how the status check
	// proves the bot can post a review comment. Bitbucket's `filter` is a
	// substring match, so this answers with a page of users rather than one.
	readPerm := func(w http.ResponseWriter, r *http.Request) {
		if denyNonAdmin(w, r) {
			return
		}
		filter := r.URL.Query().Get("filter")
		permMu.Lock()
		// Only what was granted on THIS target, as Bitbucket does: a
		// project-level grant does not appear in a repository's listing.
		// The client is the one that falls back to the project, and a fake
		// that answered for both would hide it if that stopped working.
		perm, ok := granted[target(r)+"\x00"+filter]
		permMu.Unlock()
		values := []any{}
		if ok {
			values = append(values, map[string]any{
				"user":       map[string]any{"name": filter},
				"permission": perm,
			})
		}
		writeJSON(w, r, map[string]any{"values": values, "size": len(values), "isLastPage": true})
	}
	mux.HandleFunc("GET /rest/api/1.0/projects/{project}/permissions/users", readPerm)
	mux.HandleFunc("GET /rest/api/1.0/projects/{project}/repos/{repo}/permissions/users", readPerm)

	unhandled := func(w http.ResponseWriter, r *http.Request) {
		log.Printf("unhandled: %s %s", r.Method, r.URL.Path)
		w.WriteHeader(http.StatusNotFound)
		writeJSON(w, r, map[string]any{"errors": []any{map[string]any{"message": "not implemented by scripts/fakes"}}})
	}

	registerScan(mux, unhandled)

	mux.HandleFunc("/", unhandled)

	log.Printf("fakes listening on %s (bitbucket, jira, riptide, gateway)", *addr)
	// The archived repo is listed and must never be read: any request that
	// names it below the listing trips this line, whatever it asks for.
	tripwire := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if seg := "/repos/" + archivedRepo; strings.Contains(r.URL.Path, seg+"/") || strings.HasSuffix(r.URL.Path, seg) {
			log.Printf("scan: ARCHIVED repo read: %s %s", r.Method, r.URL.Path)
		}
		mux.ServeHTTP(w, r)
	})
	srv := &http.Server{Addr: *addr, Handler: tripwire}
	if err := srv.ListenAndServe(); err != nil {
		log.Fatal(err)
	}
}

// sampleDiff is one reviewable file, enough for the pipeline to produce a
// finding and a summary.
// Two files in different languages, each with a hunk in the middle of a longer
// file. The languages make file ordering (group, language, path) observable,
// and the surrounding lines give context expansion something to expand: with a
// 404 on the file body the reviewer falls back to diff-only and neither path
// runs, which is what the first recorded run silently did.
const sampleDiff = `diff --git a/a.go b/a.go
index 1111111..2222222 100644
--- a/a.go
+++ b/a.go
@@ -6,3 +6,4 @@ func helper() string {
 	return "helper"
 }

-func old() {}
+func newThing() int { return 42 }
+func other() {}
diff --git a/util.py b/util.py
index 3333333..4444444 100644
--- a/util.py
+++ b/util.py
@@ -5,3 +5,3 @@ def existing():
     return 1


-def removed():
+def renamed():
     return 2
diff --git a/` + sampleScreenshot + ` b/` + sampleScreenshot + `
index 5555555..6666666 100644
Binary files a/` + sampleScreenshot + ` and b/` + sampleScreenshot + ` differ
`

// sampleScreenshot is a Playwright baseline the sample PR changed, so a smoke
// run sends one image pair and posts a Visual changes section.
const sampleScreenshot = "e2e/login.spec.ts-snapshots/form-chromium-linux.png"

// targetCommit is the toRef of backend/internal/webhook/testdata/
// sample_webhook.json: the before side of sampleScreenshot.
const targetCommit = "789xyz000111"

// screenshotPNG is sampleScreenshot at a commit: blank on the target branch,
// with a red bar on the PR's head.
func screenshotPNG(commit string) []byte {
	img := image.NewRGBA(image.Rect(0, 0, 640, 400))
	for i := range img.Pix {
		img.Pix[i] = 255
	}
	if commit != targetCommit {
		for x := 200; x < 440; x++ {
			for y := 180; y < 220; y++ {
				img.Set(x, y, color.RGBA{200, 0, 0, 255})
			}
		}
	}
	var buf bytes.Buffer
	_ = png.Encode(&buf, img)
	return buf.Bytes()
}

// sampleFiles are the post-change bodies of the files in sampleDiff, served
// from the raw endpoint so the reviewer can expand context around the hunks.
// The hunk line numbers above index into these.
var sampleFiles = map[string]string{
	"a.go": `package a

import "fmt"

// helper is here to give the hunk some context above it.
func helper() string {
	return "helper"
}

func newThing() int { return 42 }
func other() {}

func trailing() { fmt.Println("after") }
`,
	"util.py": `"""Module docstring, context above the hunk."""


def existing():
    return 1


def renamed():
    return 2


def trailing():
    return 3
`,
}

// gatewayAlias is what LLMWIRE_LITELLM_MODELS maps the profile id onto in
// scripts/smoke.sh. The listing is keyed by the alias, not the profile.
const gatewayAlias = "ai-gateway-gpt-5.5"

// cannedReview is one schema-valid review, so a replayed webhook produces an
// inline comment and a summary rather than an unparseable-response notice. It
// is what smoke.sh gets, and one finding is all smoke.sh asserts on.
const cannedReview = `{
  "overview": "A small change to the smoke fixture.",
  "latest_push": null,
  "strengths": ["Focused diff"],
  "security_performance": "No security or performance impact.",
  "test_coverage": "Covered by the smoke run.",
  "verdict": {"decision": "approve_with_followups", "rationale": "One open suggestion: name the constant."},
  "review_focus": [],
  "findings": [{"file": "a.go", "line": 9,
    "evidence": ["func newThing() int { return 42 }"], "severity": "suggestion",
    "category": "guideline", "confidence": 90, "headline": "Name the constant",
    "comment": "A literal here would read better as a named constant.",
    "suggestion": null, "blocking_rule": null}],
  "fixed": [],
  "pre_existing": [],
  "compliance_requirements": null,
  "visual_changes": [{"ids": ["V1"], "change": "A red bar appears mid-form; nothing in the PR explains it.", "visible": true}]
}`

type chatMessage = struct {
	Role    string `json:"role"`
	Content any    `json:"content"`
}

func hasToolResult(msgs []chatMessage) bool {
	_, ok := lastToolResult(msgs)
	return ok
}

// lastToolResult is the content of the last tool message, if the history
// has one: the fake answers a Q&A once its tool has run.
func lastToolResult(msgs []chatMessage) (string, bool) {
	for i := len(msgs) - 1; i >= 0; i-- {
		if msgs[i].Role == "tool" {
			s, _ := msgs[i].Content.(string)
			return s, true
		}
	}
	return "", false
}

// writeSSE answers as a stream: one data frame per chunk, then [DONE].
func writeSSE(w http.ResponseWriter, r *http.Request, chunks ...any) {
	w.Header().Set("Content-Type", "text/event-stream")
	for _, c := range chunks {
		b, err := json.Marshal(c)
		if err != nil {
			log.Printf("encode %s %s: %v", r.Method, r.URL.Path, err)
			return
		}
		_, _ = fmt.Fprintf(w, "data: %s\n\n", b)
	}
	_, _ = io.WriteString(w, "data: [DONE]\n\n")
}

func writeJSON(w http.ResponseWriter, r *http.Request, body any) {
	w.Header().Set("Content-Type", "application/json")
	if err := json.NewEncoder(w).Encode(body); err != nil {
		log.Printf("encode %s %s: %v", r.Method, r.URL.Path, err)
	}
}

// -- Security scan -- //
//
// Every project the bot lists with archived=ALL holds the same two repos:
// scanRepo, small and vulnerable, and archivedRepo, which the scan must
// never read (the tripwire in main logs any request naming it). Branches,
// commits and PRs are kept, so "branch exists" and "PR exists" answer
// truthfully across the report's steps and a restart of serve.

const (
	scanRepo       = "webapp"
	scanRepoID     = 101
	archivedRepo   = "legacy-archived"
	archivedRepoID = 102
	// scanCommit is master's head in scanRepo.
	scanCommit = "5ca9c0de5ca9c0de5ca9c0de5ca9c0de5ca9c0de"
)

// scanFiles is scanRepo at scanCommit. users.py builds SQL from a request
// parameter; settings.py has a debug switch on.
var scanFiles = map[string]string{
	"app/__init__.py": `from .users import app  # noqa: F401
`,
	"app/settings.py": `"""Runtime settings."""

DEBUG = True
ALLOWED_HOSTS = ["*"]
`,
	"app/users.py": `"""User lookup endpoint."""
import sqlite3

from flask import Flask, request

app = Flask(__name__)


@app.route("/users")
def users():
    name = request.args.get("name", "")
    db = sqlite3.connect("app.db")
    query = "SELECT id, email FROM users WHERE name = '" + name + "'"
    return {"rows": db.execute(query).fetchall()}
`,
}

// fakeReviewers is what the default-reviewers plugin answers for scanRepo:
// the bot itself and an inactive user, which Bitbucket refuses as
// reviewers, beside two that may review.
var fakeReviewers = []map[string]any{
	{"name": "bot", "displayName": "Noergler Bot", "active": true},
	{"name": "alice", "displayName": "Alice", "active": true},
	{"name": "bob.gone", "displayName": "Bob", "active": false},
	{"name": "carol", "displayName": "Carol", "active": true},
}

type fakePR struct {
	id                   int
	project, repo        string
	fromBranch, toBranch string
	state                string
}

var (
	scanMu       sync.Mutex
	scanBranches = map[string]map[string]string{} // "PROJ/repo" -> branch -> head
	scanPRs      = map[int]*fakePR{}
	scanPRSeq    = 700
	commitSeq    = 0
)

// branchesOf is a repo's branches, created on first use; scanMu held.
func branchesOf(project, repo string) map[string]string {
	key := project + "/" + repo
	b, ok := scanBranches[key]
	if !ok {
		b = map[string]string{"master": scanCommit}
		scanBranches[key] = b
	}
	return b
}

// scanCommitKnown: at is scanCommit or a branch head of the project's
// scanRepo.
func scanCommitKnown(project, at string) bool {
	if at == scanCommit {
		return true
	}
	scanMu.Lock()
	defer scanMu.Unlock()
	for _, head := range branchesOf(project, scanRepo) {
		if head == at {
			return true
		}
	}
	return false
}

func isScanPR(id int) bool {
	scanMu.Lock()
	defer scanMu.Unlock()
	_, ok := scanPRs[id]
	return ok
}

// repoJSON is a repo as Bitbucket returns it; the scan repos carry their
// own ids, every other repo id 1 as before.
func repoJSON(project, repo string) map[string]any {
	id, archived := 1, false
	switch repo {
	case scanRepo:
		id = scanRepoID
	case archivedRepo:
		id, archived = archivedRepoID, true
	}
	return map[string]any{
		"slug": repo, "id": id, "name": repo, "archived": archived,
		"project": map[string]any{"key": project},
	}
}

func fail(w http.ResponseWriter, r *http.Request, status int, msg string) {
	w.WriteHeader(status)
	writeJSON(w, r, map[string]any{"errors": []any{map[string]any{"message": msg}}})
}

// registerScan adds the Bitbucket endpoints the scan and its report use.
// Requests for other repos fall to unhandled, as before these existed.
func registerScan(mux *http.ServeMux, unhandled http.HandlerFunc) {
	const repoBase = "/rest/api/1.0/projects/{project}/repos/{repo}"

	// Every file path at a commit (one page).
	mux.HandleFunc("GET "+repoBase+"/files", func(w http.ResponseWriter, r *http.Request) {
		project, repo, at := r.PathValue("project"), r.PathValue("repo"), r.URL.Query().Get("at")
		if repo != scanRepo || !scanCommitKnown(project, at) {
			fail(w, r, http.StatusNotFound, "Commit '"+at+"' does not exist in repository '"+repo+"'.")
			return
		}
		paths := slices.Sorted(maps.Keys(scanFiles))
		log.Printf("scan: files listed %s/%s at %s (%d files)", project, repo, at, len(paths))
		writeJSON(w, r, map[string]any{"values": paths, "size": len(paths), "start": 0,
			"limit": len(paths), "isLastPage": true})
	})

	// Branches by filterText, a substring match as in Bitbucket.
	mux.HandleFunc("GET "+repoBase+"/branches", func(w http.ResponseWriter, r *http.Request) {
		project, repo := r.PathValue("project"), r.PathValue("repo")
		filter := r.URL.Query().Get("filterText")
		scanMu.Lock()
		var values []map[string]any
		for name, head := range branchesOf(project, repo) {
			if strings.Contains(name, filter) {
				values = append(values, map[string]any{"id": "refs/heads/" + name, "displayId": name,
					"type": "BRANCH", "latestCommit": head})
			}
		}
		scanMu.Unlock()
		writePage(w, r, values)
	})

	// Creating a branch at a commit.
	mux.HandleFunc("POST "+repoBase+"/branches", func(w http.ResponseWriter, r *http.Request) {
		project, repo := r.PathValue("project"), r.PathValue("repo")
		var body struct{ Name, StartPoint string }
		if json.Unmarshal(readBody("branch", r), &body) != nil || body.Name == "" {
			fail(w, r, http.StatusBadRequest, "bad body")
			return
		}
		if !scanCommitKnown(project, body.StartPoint) {
			fail(w, r, http.StatusBadRequest, "start point "+body.StartPoint+" does not exist")
			return
		}
		scanMu.Lock()
		b := branchesOf(project, repo)
		_, exists := b[body.Name]
		if !exists {
			b[body.Name] = body.StartPoint
		}
		scanMu.Unlock()
		if exists {
			fail(w, r, http.StatusConflict, "Branch "+body.Name+" already exists")
			return
		}
		log.Printf("scan: branch created %s/%s %s at %s", project, repo, body.Name, body.StartPoint)
		writeJSON(w, r, map[string]any{"id": "refs/heads/" + body.Name, "displayId": body.Name,
			"type": "BRANCH", "latestCommit": body.StartPoint})
	})

	// Deleting a branch (branch-utils).
	mux.HandleFunc("DELETE /rest/branch-utils/1.0/projects/{project}/repos/{repo}/branches",
		func(w http.ResponseWriter, r *http.Request) {
			project, repo := r.PathValue("project"), r.PathValue("repo")
			var body struct {
				Name   string `json:"name"`
				DryRun bool   `json:"dryRun"`
			}
			_ = json.Unmarshal(readBody("branch-delete", r), &body)
			name := strings.TrimPrefix(body.Name, "refs/heads/")
			scanMu.Lock()
			b := branchesOf(project, repo)
			_, ok := b[name]
			if ok && !body.DryRun {
				delete(b, name)
			}
			scanMu.Unlock()
			if !ok {
				fail(w, r, http.StatusNotFound, "Branch "+name+" does not exist")
				return
			}
			log.Printf("scan: branch deleted %s/%s %s dryRun=%t", project, repo, name, body.DryRun)
			w.WriteHeader(http.StatusNoContent)
		})

	// Committing a file through the browse endpoint: multipart, the XSRF
	// header, and sourceCommitId only for an edit of an existing file.
	mux.HandleFunc("PUT "+repoBase+"/browse/{path...}", func(w http.ResponseWriter, r *http.Request) {
		project, repo, path := r.PathValue("project"), r.PathValue("repo"), r.PathValue("path")
		if r.Header.Get("X-Atlassian-Token") != "no-check" {
			fail(w, r, http.StatusForbidden, "XSRF check failed")
			return
		}
		if err := r.ParseMultipartForm(1 << 20); err != nil {
			fail(w, r, http.StatusBadRequest, "not a multipart body: "+err.Error())
			return
		}
		branch, source := r.FormValue("branch"), r.FormValue("sourceCommitId")
		f, _, err := r.FormFile("content")
		if err != nil {
			fail(w, r, http.StatusBadRequest, "no content part")
			return
		}
		content, _ := io.ReadAll(f)
		_ = f.Close()
		scanMu.Lock()
		b := branchesOf(project, repo)
		head, ok := b[branch]
		status, msg := 0, ""
		switch {
		case !ok:
			status, msg = http.StatusNotFound, "branch "+branch+" does not exist"
		case source != "" && source != head:
			status, msg = http.StatusConflict, "branch "+branch+" has moved past "+source
		}
		commit := ""
		if status == 0 {
			commitSeq++
			commit = fmt.Sprintf("c0ffee%034x", commitSeq)
			b[branch] = commit
		}
		scanMu.Unlock()
		if status != 0 {
			fail(w, r, status, msg)
			return
		}
		log.Printf("scan: marker committed %s/%s %s on %s (%d bytes, sourceCommitId=%q) -> %s",
			project, repo, path, branch, len(content), source, commit)
		writeJSON(w, r, map[string]any{"id": commit, "displayId": commit[:11], "message": r.FormValue("message")})
	})

	// The default-reviewers plugin: a plain array, not a page.
	mux.HandleFunc("GET /rest/default-reviewers/1.0/projects/{project}/repos/{repo}/reviewers",
		func(w http.ResponseWriter, r *http.Request) {
			project, repo, q := r.PathValue("project"), r.PathValue("repo"), r.URL.Query()
			id := strconv.Itoa(repoJSON(project, repo)["id"].(int))
			if q.Get("sourceRepoId") != id || q.Get("targetRepoId") != id ||
				!strings.HasPrefix(q.Get("sourceRefId"), "refs/heads/") || !strings.HasPrefix(q.Get("targetRefId"), "refs/heads/") {
				log.Printf("scan: default reviewers asked wrong: %s", r.URL.RawQuery)
				fail(w, r, http.StatusBadRequest, "bad query")
				return
			}
			log.Printf("scan: default reviewers read %s/%s %s -> %s", project, repo, q.Get("sourceRefId"), q.Get("targetRefId"))
			writeJSON(w, r, fakeReviewers)
		})

	// Opening a PR. Refused as Bitbucket does: a source branch that does
	// not exist, an open PR from it already, the author or an inactive
	// user as a reviewer.
	mux.HandleFunc("POST "+repoBase+"/pull-requests", func(w http.ResponseWriter, r *http.Request) {
		project, repo := r.PathValue("project"), r.PathValue("repo")
		var body struct {
			Title       string
			Description string
			FromRef     struct{ ID string } `json:"fromRef"`
			ToRef       struct{ ID string } `json:"toRef"`
			Reviewers   []struct {
				User struct{ Name string } `json:"user"`
			} `json:"reviewers"`
		}
		if json.Unmarshal(readBody("pull-request", r), &body) != nil {
			fail(w, r, http.StatusBadRequest, "bad body")
			return
		}
		from := strings.TrimPrefix(body.FromRef.ID, "refs/heads/")
		to := strings.TrimPrefix(body.ToRef.ID, "refs/heads/")
		author := accounts[strings.TrimPrefix(r.Header.Get("Authorization"), "Bearer ")]
		var names []string
		for _, rv := range body.Reviewers {
			names = append(names, rv.User.Name)
		}
		for _, n := range names {
			if strings.EqualFold(n, author) {
				fail(w, r, http.StatusBadRequest, "The author of a pull request cannot be a reviewer")
				return
			}
			for _, u := range fakeReviewers {
				if u["name"] == n && u["active"] == false {
					fail(w, r, http.StatusBadRequest, n+" is not an active user")
					return
				}
			}
		}
		scanMu.Lock()
		b := branchesOf(project, repo)
		_, fromOK := b[from]
		_, toOK := b[to]
		dup := false
		for _, pr := range scanPRs {
			if pr.project == project && pr.repo == repo && pr.fromBranch == from && pr.state == "OPEN" {
				dup = true
			}
		}
		var pr *fakePR
		if fromOK && toOK && !dup {
			scanPRSeq++
			pr = &fakePR{id: scanPRSeq, project: project, repo: repo, fromBranch: from, toBranch: to, state: "OPEN"}
			scanPRs[pr.id] = pr
		}
		scanMu.Unlock()
		switch {
		case !fromOK || !toOK:
			fail(w, r, http.StatusBadRequest, "branch "+from+" or "+to+" does not exist")
			return
		case dup:
			fail(w, r, http.StatusConflict, "Only one pull request may be open for a given source and target branch")
			return
		}
		log.Printf("scan: PR created #%d %s/%s from=%s to=%s reviewers=[%s] title=%q",
			pr.id, project, repo, from, to, strings.Join(names, " "), body.Title)
		w.WriteHeader(http.StatusCreated)
		writeJSON(w, r, map[string]any{"id": pr.id, "version": 0, "state": pr.state})
	})

	// PRs by source branch, newest first.
	mux.HandleFunc("GET "+repoBase+"/pull-requests", func(w http.ResponseWriter, r *http.Request) {
		project, repo, q := r.PathValue("project"), r.PathValue("repo"), r.URL.Query()
		if q.Get("direction") != "OUTGOING" || q.Get("at") == "" {
			unhandled(w, r)
			return
		}
		branch := strings.TrimPrefix(q.Get("at"), "refs/heads/")
		scanMu.Lock()
		var values []map[string]any
		for id := scanPRSeq; id > 700; id-- {
			if pr, ok := scanPRs[id]; ok && pr.project == project && pr.repo == repo && pr.fromBranch == branch &&
				(q.Get("state") == "ALL" || q.Get("state") == pr.state || (q.Get("state") == "" && pr.state == "OPEN")) {
				values = append(values, map[string]any{"id": pr.id, "state": pr.state})
			}
		}
		scanMu.Unlock()
		writePage(w, r, values)
	})

	// One PR, for its state. Only the scan's PRs: any other id answers as
	// before these handlers existed.
	mux.HandleFunc("GET "+repoBase+"/pull-requests/{id}", func(w http.ResponseWriter, r *http.Request) {
		id, _ := strconv.Atoi(r.PathValue("id"))
		scanMu.Lock()
		pr, ok := scanPRs[id]
		var state string
		if ok {
			state = pr.state
		}
		scanMu.Unlock()
		if !ok || pr.project != r.PathValue("project") || pr.repo != r.PathValue("repo") {
			unhandled(w, r)
			return
		}
		writeJSON(w, r, map[string]any{"id": id, "state": state, "version": 0})
	})
}

// scanLine is line n (1-based) of a scanFiles file, verbatim.
func scanLine(path string, n int) string {
	return strings.Split(scanFiles[path], "\n")[n-1]
}

// cannedScan is the scan's answer: two findings whose evidence is quoted
// from scanFiles at their lines, and one whose evidence is in no file, which
// validation drops (evidence_not_found).
func cannedScan() string {
	finding := func(file string, line int, category, headline string, evidence ...string) map[string]any {
		return map[string]any{
			"file": file, "line": line, "end_line": line, "category": category, "headline": headline,
			"explanation": "The value reaches the sink unchanged.", "attack": "Send a crafted request.",
			"evidence": evidence,
		}
	}
	b, _ := json.Marshal(map[string]any{"findings": []any{
		finding("app/users.py", 13, "injection", "SQL query built from a request parameter",
			scanLine("app/users.py", 13)),
		finding("app/settings.py", 3, "unsafe_config", "Debug mode switched on",
			scanLine("app/settings.py", 3)),
		finding("app/users.py", 14, "injection", "Shell command from user input",
			"    os.system(\"rm -rf \" + name)"),
	}})
	return string(b)
}

// cannedJudge rates the candidates listed in the judge prompt (one JSON
// object per line, each with an id): an injection is critical, proven by
// the entry point and the sink in users.py; anything else not_critical.
func cannedJudge(prompt string) (content string, critical, total int) {
	var verdicts []any
	for _, line := range strings.Split(prompt, "\n") {
		if !strings.HasPrefix(line, `{"id":`) {
			continue
		}
		var c struct {
			ID       int    `json:"id"`
			Category string `json:"category"`
		}
		if json.Unmarshal([]byte(line), &c) != nil {
			continue
		}
		total++
		if c.Category == "injection" {
			critical++
			verdicts = append(verdicts, map[string]any{"id": c.ID, "verdict": "critical", "reason": "critical",
				"proof": []string{scanLine("app/users.py", 11), scanLine("app/users.py", 13), scanLine("app/users.py", 14)}})
			continue
		}
		verdicts = append(verdicts, map[string]any{"id": c.ID, "verdict": "not_critical", "reason": "local_only",
			"proof": []string{}})
	}
	if verdicts == nil {
		verdicts = []any{}
	}
	b, _ := json.Marshal(map[string]any{"verdicts": verdicts})
	return string(b), critical, total
}

// userText is the text of the request's user messages, joined.
func userText(msgs []chatMessage) string {
	var b strings.Builder
	for _, m := range msgs {
		if m.Role != "user" {
			continue
		}
		switch c := m.Content.(type) {
		case string:
			b.WriteString(c)
		case []any:
			for _, part := range c {
				if p, ok := part.(map[string]any); ok {
					if s, ok := p["text"].(string); ok {
						b.WriteString(s)
					}
				}
			}
		}
		b.WriteByte('\n')
	}
	return b.String()
}
