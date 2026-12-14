package api

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"strings"

	"github.com/trick77/noergler/internal/config"
	"github.com/trick77/noergler/internal/lang"
	"github.com/trick77/noergler/internal/store"
	"github.com/trick77/noergler/internal/teams"
	"github.com/trick77/noergler/internal/webhook"
	"github.com/trick77/ship/kit/httpx"
	"github.com/trick77/ship/kit/logging"
)

// maxWebhookBodyBytes bounds an unauthenticated read. A real delivery is well
// under a kilobyte; the headroom is for a comment event carrying a long
// comment body.
const maxWebhookBodyBytes = 1 << 20

// reviewEventKeys are the events that start a review. Every other pr: event
// is a rollup, a purge, a mention, or ignored.
var reviewEventKeys = map[string]bool{
	webhook.EventOpened:         true,
	webhook.EventFromRefUpdated: true,
}

// accepted and ignored are the webhook's response bodies. They are structs
// rather than maps because encoding/json sorts a map's keys, and the field
// order on the wire is status, reason, queue.
type accepted struct {
	Status string `json:"status"`
	Reason string `json:"reason,omitempty"`
	PRID   int    `json:"pr_id,omitempty"`
	Queue  string `json:"queue,omitempty"`
}

type ignored struct {
	Status string `json:"status"`
	Reason string `json:"reason"`
}

// webhook handles one Bitbucket delivery.
//
// The check order is security-critical and is not the order a Go author
// would write. It is in INVARIANTS.md; the comments name what each step is
// load-bearing for. Do not reorder.
func (d Deps) webhook(w http.ResponseWriter, r *http.Request) {
	slug := r.PathValue("team")
	ctx := logging.With(r.Context(), "team", slug)

	// 1. Team identity comes from the path. Never from the payload.
	rt, ok := d.runtimeFor(ctx, w, slug)
	if !ok {
		return
	}
	team := rt.Team() // one snapshot for every decision below

	// 2. The diagnostics ping is answered before the body is read: Bitbucket
	// sends it to check the endpoint is alive, without a signature.
	if r.Header.Get("X-Event-Key") == "diagnostics:ping" {
		httpx.WriteJSON(w, http.StatusOK, statusOK)
		return
	}

	// 3. Read the raw body. The HMAC covers these exact bytes.
	//
	// Capped, because this read happens BEFORE the signature is checked and
	// the team slug is not a secret: it is the path of the webhook URL every
	// project admin can see. Uncapped, one large POST from anyone who can see
	// that URL walks the pod past GOMEMLIMIT. The outbound diff fetch is a
	// different case: it is authenticated and its size is the repo's own
	// history, so it is uncapped by default.
	body, err := io.ReadAll(http.MaxBytesReader(w, r.Body, maxWebhookBodyBytes))
	if err != nil {
		var tooLarge *http.MaxBytesError
		if errors.As(err, &tooLarge) {
			d.Log.WarnContext(ctx, "webhook body over the cap", "limit", maxWebhookBodyBytes)
			httpx.WriteError(w, http.StatusRequestEntityTooLarge, "payload too large")
			return
		}
		httpx.WriteError(w, http.StatusBadRequest, "could not read body")
		return
	}

	signature := r.Header.Get("X-Hub-Signature")
	eventKeyHeader := r.Header.Get("X-Event-Key")

	// 4. Bitbucket's "Test connection" omits both the signature and the
	// event key and posts a body with no eventKey in it. Anything else
	// without a signature is refused.
	if signature == "" {
		if eventKeyHeader == "" && !bytes.Contains(body, []byte("eventKey")) {
			d.Log.InfoContext(ctx, "Test connection received (no signature, no event key)")
			httpx.WriteJSON(w, http.StatusOK, statusOK)
			return
		}
		// Logged here: the access log keeps a 401 at debug, and a team whose
		// secret drifted would otherwise stop being reviewed without a trace.
		d.Log.WarnContext(ctx, "webhook refused: missing signature")
		httpx.WriteError(w, http.StatusUnauthorized, "Missing signature")
		return
	}

	// 5. The signature proves the sender holds THIS team's secret.
	if !verifySignature(body, signature, team.WebhookSecret) {
		d.Log.WarnContext(ctx, "webhook refused: invalid signature")
		httpx.WriteError(w, http.StatusUnauthorized, "Invalid signature")
		return
	}

	// 6. The event key is read off the raw JSON before the payload is
	// validated, because a non-PR event has a different shape entirely and
	// must be ignored with a 200, not refused with a 400.
	var peek struct {
		EventKey string `json:"eventKey"`
	}
	if err := json.Unmarshal(body, &peek); err != nil {
		httpx.WriteError(w, http.StatusBadRequest, "Invalid payload")
		return
	}
	if !strings.HasPrefix(peek.EventKey, "pr:") {
		httpx.WriteJSON(w, http.StatusOK, ignored{"ignored", "not a PR event: " + peek.EventKey})
		return
	}

	// 7. Now the full payload, with every required field checked.
	payload, err := webhook.Decode(body)
	if err != nil {
		d.Log.ErrorContext(ctx, "Failed to parse webhook payload", logging.Err(err))
		httpx.WriteError(w, http.StatusBadRequest, "Invalid payload")
		return
	}
	eventKey := payload.EventKey

	// 8. Bitbucket nests the repository under toRef or fromRef; either side
	// may carry it. Both parts required: Owns(project, "") holds under a
	// whole-project claim, and an empty repo is no PR anyone could review.
	project, repo := payload.ProjectRepo()
	if project == "" || repo == "" {
		d.Log.ErrorContext(ctx, "event missing repository info",
			"event", eventKey, "pr_id", payload.PullRequest.ID)
		httpx.WriteJSON(w, http.StatusOK, ignored{"ignored", "missing repository"})
		return
	}

	// 9. The ownership check. The signature proves the sender holds the
	// team's secret; it does NOT prove the PR is the team's. Without this a
	// team could sign a payload naming another team's repo and have it
	// reviewed on its own key.
	if !team.Owns(project, repo) {
		d.Log.WarnContext(ctx, "webhook rejected: repository is not owned by this team",
			"project", project, "repo", repo)
		httpx.WriteError(w, http.StatusForbidden,
			fmt.Sprintf("repository %s/%s is not owned by team %s", project, repo, slug))
		return
	}

	// 10. A project webhook delivers for every repo in it; exclude_repos
	// carves repos out of that for everything that would START a review.
	// Lifecycle events still pass: a PR reviewed before the pattern was set
	// must still be marked merged and get its cost rollup.
	if !team.ReviewsRepo(project, repo) &&
		(reviewEventKeys[eventKey] || eventKey == webhook.EventCommentAdded) {
		d.Log.InfoContext(ctx, "webhook ignored: repo matches exclude_repos",
			"project", project, "repo", repo)
		httpx.WriteJSON(w, http.StatusOK, ignored{"ignored", "repo excluded by the team's exclude_repos"})
		return
	}

	// 11. Branch globs carve out auto-reviews only, silently: a mention on such
	// a PR still reaches the worker and is answered or reviewed in full (the
	// opt-out keyword, unlike this, also skips a mention-requested review).
	// After exclude_repos: an excluded repo wins (user, 2026-10-20).
	if reviewEventKeys[eventKey] {
		from, to := payload.PullRequest.FromRef.Branch(), payload.PullRequest.ToRef.Branch()
		if list := team.ExcludedBranch(from, to); list != "" {
			d.Log.InfoContext(ctx, "webhook ignored: branch matches "+list,
				"project", project, "repo", repo, "pr_id", payload.PullRequest.ID, "from", from, "to", to)
			httpx.WriteJSON(w, http.StatusOK, ignored{"ignored", "branch excluded by the team's " + list})
			return
		}
	}

	// 12. A team on its own Bitbucket account that cannot be worked with
	// (rejected, undecryptable, another account's username) gets no new
	// work: a review, a mention, a reply or a handoff is acknowledged and
	// not processed until it pushes a working token. Lifecycle events
	// (merged, declined, deleted, comment deleted) still pass, as in step 10:
	// Bitbucket never redelivers them, and a lost rollup or purge stays
	// lost. Last, so every refusal above still answers as it did. A rejected
	// token is proven again here first (rate-limited, bounded): a token
	// re-enabled in Bitbucket unblocks on the next delivery.
	if reviewEventKeys[eventKey] || eventKey == webhook.EventCommentAdded || eventKey == webhook.EventModified {
		if bb, blocked := rt.BitbucketBlocked(ctx); blocked {
			d.Log.WarnContext(ctx, "webhook not processed: the team's own Bitbucket account is "+string(bb.Status),
				"event", eventKey, "pr_id", payload.PullRequest.ID)
			httpx.WriteJSON(w, http.StatusOK, ignored{"ignored", "the team's own Bitbucket account is " + string(bb.Status) +
				"; push a working token to PUT /teams/" + slug + "/credentials"})
			return
		}
	}

	// 12b. noergler's own security-scan PR. After every refusal above, so an
	// excluded repo or a blocked account still answers as it did; before
	// dispatch, so the PR never reaches a review, a rollup or the model.
	// The current bot's authorship is the fast path; a scan branch by
	// another author is one when the store knows the PR (opened under the
	// team's earlier bot), so an ordinary PR costs no DB call.
	bot := d.BotUsername
	if _, own := rt.OwnBot(); own != "" {
		bot = own
	}
	if webhook.IsScanPR(payload, bot) || d.knownScanPR(ctx, payload, project, repo) {
		d.scanPR(ctx, w, rt, slug, project, repo, bot, payload)
		return
	}

	// 13. Dispatch.
	d.dispatch(ctx, w, rt, team, slug, project, repo, payload)
}

// scanPRIgnored is the one reason every ignored scan-PR event answers with.
var scanPRIgnored = ignored{"ignored", "security scan pull request"}

// scanPR routes an event on one of noergler's own security-scan PRs. A
// review event or an edit is nothing to act on; merged, declined and
// deleted stamp the scan PR and delete its branch; a human talking to
// noergler there gets one fixed notice per thread. Never a review, a
// rollup or a model call.
func (d Deps) scanPR(ctx context.Context, w http.ResponseWriter, rt *teams.Runtime, slug, project, repo, bot string, p *webhook.Payload) {
	key := store.PRKey{Project: project, Repo: repo, PRID: p.PullRequest.ID}

	closed := map[string]string{
		webhook.EventMerged:   store.ScanPRMerged,
		webhook.EventDeclined: store.ScanPRDeclined,
		webhook.EventDeleted:  store.ScanPRDeleted,
	}
	if state, ok := closed[p.EventKey]; ok {
		d.Queue.SubmitJob(key, slug, "scan-pr-closed", func(ctx context.Context, _ teams.Scheduler) bool {
			d.scanPRClosed(ctx, rt.ScanBitbucket(), key, state)
			return false
		})
		httpx.WriteJSON(w, http.StatusOK, accepted{Status: "accepted", Reason: "scan-pr-closed", Queue: "queued"})
		return
	}

	if p.EventKey == webhook.EventCommentAdded && p.Comment != nil {
		c := p.Comment
		text := c.Text
		mentioned := webhook.MentionsBot(text, bot)
		// A comment addressed to someone else is theirs (user, 2026-11-16).
		if strings.TrimSpace(text) != "" && !strings.EqualFold(c.Author.Name, bot) &&
			(mentioned || p.CommentParentID != 0) &&
			(mentioned || !webhook.MentionsOther(text, bot)) {
			d.Queue.SubmitJob(key, slug, "scan-pr-notice", func(ctx context.Context, _ teams.Scheduler) bool {
				d.scanPRNotice(ctx, rt.ScanBitbucket(), rt.Team().Review.Language.Or(lang.Default), key, p, mentioned)
				return false
			})
			httpx.WriteJSON(w, http.StatusOK, accepted{Status: "accepted", Reason: "scan-pr-notice", Queue: "queued"})
			return
		}
	}

	d.Log.DebugContext(ctx, "security scan PR event ignored", "event", p.EventKey, "pr_id", p.PullRequest.ID)
	httpx.WriteJSON(w, http.StatusOK, scanPRIgnored)
}

// dispatch routes an authenticated, owned PR event.
//
// Merge and decline rollups, mention answers and the two deletions all fetch
// a diff or touch the DB, so they run on the review worker rather than in
// the request: the worker serializes every Bitbucket call, and the number of
// diffs and prompts resident at once is bounded by the inference pool.
//
// Pinned by a test: pr:deleted and pr:comment:deleted go on the queue,
// but their response bodies carry no queue key.
//
// team is the webhook's one snapshot (INVARIANTS: one teams.Runtime snapshot
// per request): a settings PUT landing mid-request must not make the
// retarget check disagree with steps 10 and 11.
func (d Deps) dispatch(ctx context.Context, w http.ResponseWriter, rt *teams.Runtime, team *config.Team, slug, project, repo string, p *webhook.Payload) {
	key := store.PRKey{Project: project, Repo: repo, PRID: p.PullRequest.ID}
	rv := rt.Reviewer

	switch p.EventKey {
	case webhook.EventMerged:
		d.Queue.SubmitJob(key, slug, "merge-rollup", func(ctx context.Context, _ teams.Scheduler) bool { rv.HandlePRMerged(ctx, p); return false })
		httpx.WriteJSON(w, http.StatusOK, accepted{Status: "accepted", Reason: "merged-rollup", Queue: "queued"})

	case webhook.EventDeclined:
		d.Queue.SubmitJob(key, slug, "decline", func(ctx context.Context, _ teams.Scheduler) bool { rv.HandlePRDeclined(ctx, p); return false })
		httpx.WriteJSON(w, http.StatusOK, accepted{Status: "accepted", Reason: "declined-rollup", Queue: "queued"})

	case webhook.EventDeleted:
		d.Queue.SubmitJob(key, slug, "purge", func(ctx context.Context, _ teams.Scheduler) bool { rv.HandlePRDeleted(ctx, p); return false })
		httpx.WriteJSON(w, http.StatusOK, accepted{Status: "accepted", Reason: "deleted-purge"})

	case webhook.EventModified:
		// Draft -> ready is ours: the author hands the PR from the bot to
		// human reviewers. A new target runs the SNAPSHOT task alone (it
		// depends on the target; no push follows a retarget). Title,
		// description and reviewer edits arrive here too and are nothing to
		// act on, so no warning. Never a review: not in reviewEventKeys, so
		// the branch globs do not apply.
		// The retarget passes the review's exclusions (steps 10 and 11, here
		// rather than there: they would drop a draft -> ready in the same
		// event): a PR noergler never reviews gets no task it could not
		// resolve later.
		if p.Retargeted() && team.ReviewsRepo(project, repo) &&
			team.ExcludedBranch(p.PullRequest.FromRef.Branch(), p.PullRequest.ToRef.Branch()) == "" {
			d.Queue.SubmitJob(key, slug, "snapshot-task", func(ctx context.Context, _ teams.Scheduler) bool { rv.HandleRetargeted(ctx, p); return false })
			if !p.LeftDraft() {
				httpx.WriteJSON(w, http.StatusOK, accepted{Status: "accepted", Reason: "retargeted", Queue: "queued"})
				return
			}
		}
		if !p.LeftDraft() {
			d.Log.DebugContext(ctx, "pr:modified ignored: not draft -> ready", "pr_id", p.PullRequest.ID)
			httpx.WriteJSON(w, http.StatusOK, ignored{"ignored", "pr modified, not draft -> ready"})
			return
		}
		d.Queue.SubmitJob(key, slug, "ready-for-review", func(ctx context.Context, _ teams.Scheduler) bool { rv.HandleReadyForReview(ctx, p); return false })
		httpx.WriteJSON(w, http.StatusOK, accepted{Status: "accepted", Reason: "ready-for-review", Queue: "queued"})

	case webhook.EventCommentDeleted:
		d.Queue.SubmitJob(key, slug, "comment-deleted", func(ctx context.Context, _ teams.Scheduler) bool { rv.HandleCommentDeleted(ctx, p); return false })
		httpx.WriteJSON(w, http.StatusOK, accepted{Status: "accepted", Reason: "comment-deleted"})

	case webhook.EventCommentAdded:
		// The mention gate. HandleMention does NOT check that the comment
		// names the bot: without this every comment on every PR would become
		// an inference call.
		var text string
		var commentID int
		if p.Comment != nil {
			text, commentID = p.Comment.Text, p.Comment.ID
		}
		// A team on its own bot is mentioned as that bot; the shared one
		// means nothing to it.
		bot := d.BotUsername
		if _, own := rt.OwnBot(); own != "" {
			bot = own
		}
		trigger := "@" + bot
		mentioned := webhook.MentionsBot(text, bot)
		// A reply may be on one of our finding threads or on the summary,
		// which is answered like a mention. Whether it is takes a
		// DB lookup, which the job does on the worker: the route stays
		// DB-free. The bot's own replies ("Fixed in ...") come back here
		// too, and an empty reply stays "comment without mention", as pinned.
		reply := p.CommentParentID != 0 && strings.TrimSpace(text) != "" &&
			!strings.EqualFold(p.Comment.Author.Name, bot)
		if !mentioned {
			// A reply that tags someone else is addressed to them, on any
			// thread: never answered unless the bot is tagged too (user,
			// 2026-11-16). Text only, so the route decides it.
			if reply && webhook.MentionsOther(text, bot) {
				d.Log.InfoContext(ctx, "reply addressed to someone else, not answered",
					"comment_id", commentID, "parent_id", p.CommentParentID)
				httpx.WriteJSON(w, http.StatusOK, ignored{"ignored", "reply to someone else"})
				return
			}
			if reply {
				d.Log.InfoContext(ctx, "reply without "+trigger+", checked for a finding or summary thread",
					"comment_id", commentID, "parent_id", p.CommentParentID)
				d.Queue.SubmitJob(key, slug, "finding-reply", func(ctx context.Context, sched teams.Scheduler) bool {
					_, handedOff := rv.HandleFindingReply(ctx, p, slug, sched)
					return handedOff
				})
				httpx.WriteJSON(w, http.StatusOK, accepted{Status: "accepted", Reason: "reply", Queue: "queued"})
				return
			}
			d.Log.InfoContext(ctx, "comment ignored: no "+trigger, "comment_id", commentID)
			httpx.WriteJSON(w, http.StatusOK, ignored{"ignored", "comment without mention"})
			return
		}
		d.Log.InfoContext(ctx, "comment mentions "+trigger, "comment_id", commentID)
		d.Queue.SubmitJob(key, slug, "mention", func(ctx context.Context, sched teams.Scheduler) bool {
			// An @mention in a finding thread is about that finding: it is
			// answered with it, unless it asks for a review or the thread is
			// no finding's.
			if reply {
				if handled, handedOff := rv.HandleFindingReply(ctx, p, slug, sched); handled {
					return handedOff
				}
			}
			// A keyword mention stages a review and a Q&A its gateway call,
			// so the PR's hold has to outlive this job: the staged posting
			// releases it.
			return rv.HandleMention(ctx, p, slug, sched)
		})
		httpx.WriteJSON(w, http.StatusOK, accepted{Status: "accepted", Reason: "mention", Queue: "queued"})

	default:
		if !reviewEventKeys[p.EventKey] {
			// The signal that a Bitbucket hook is configured with events we
			// ignore. Warning level on purpose.
			d.Log.WarnContext(ctx, fmt.Sprintf("Unhandled event %q; check your Bitbucket webhook configuration", p.EventKey))
			httpx.WriteJSON(w, http.StatusOK, ignored{"ignored", "unhandled event: " + p.EventKey})
			return
		}
		outcome := d.Queue.Submit(key, p, slug)
		httpx.WriteJSON(w, http.StatusOK, accepted{Status: "accepted", PRID: p.PullRequest.ID, Queue: outcome})
	}
}
