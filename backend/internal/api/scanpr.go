package api

import (
	"context"
	"net/http"
	"strings"
	"time"

	"github.com/trick77/noergler/internal/bitbucket"
	"github.com/trick77/noergler/internal/lang"
	"github.com/trick77/noergler/internal/store"
	"github.com/trick77/noergler/internal/teams"
	"github.com/trick77/noergler/internal/webhook"
	"github.com/trick77/ship/kit/logging"
)

// scanPRJobTimeout bounds each scan-PR job on the worker: a store write and
// one or two Bitbucket calls.
const scanPRJobTimeout = 60 * time.Second

// scanPRNoticeText is the one answer noergler gives on its security-scan
// PR. Fixed text in the team's language, never a model call.
func scanPRNoticeText(l lang.Lang) string {
	return l.Pick(
		"Dieser Pull Request enthält nur die Befunde meines geplanten Security-Scans, darum kann ich sie hier weder besprechen noch ändern. "+
			"Ist ein Befund erledigt oder nicht relevant, lehne den Pull Request ab; ein Befund, der noch im Code steht, meldet ein späterer Scan wieder.",
		"This pull request only carries the findings of my scheduled security scan, so I can't discuss or change them here. "+
			"If a finding is handled or not relevant, decline the pull request; a finding that is still in the code will be reported again by a later scan.")
}

// scanPRLookupTimeout bounds the webhook's store look-up of a scan PR.
const scanPRLookupTimeout = 5 * time.Second

// knownScanPR reports whether a PR from a scan branch is one the store
// recorded as a scan PR: one opened under the team's earlier bot (shared
// before its own, or the other way round). Only for a scan branch, so an
// ordinary PR costs no DB call; a human's scan-named branch has no row. A
// store fault reads as no scan PR, logged: the PR is then handled as any.
func (d Deps) knownScanPR(ctx context.Context, p *webhook.Payload, project, repo string) bool {
	if d.ScanPRs == nil || p == nil || !strings.HasPrefix(p.PullRequest.FromRef.Branch(), webhook.ScanBranchPrefix) {
		return false
	}
	lctx, cancel := context.WithTimeout(ctx, scanPRLookupTimeout)
	defer cancel()
	ok, err := d.ScanPRs.IsScanPR(lctx, project, repo, p.PullRequest.ID)
	if err != nil {
		d.Log.WarnContext(ctx, store.PRKey{Project: project, Repo: repo, PRID: p.PullRequest.ID}.Tag()+
			": scan PR look-up failed, handled as an ordinary PR", logging.Err(err))
		return false
	}
	return ok
}

// scanPRClosed stamps a merged, declined or deleted scan PR and deletes its
// branch. bb is the team's scan client, nil when it has none. Never
// retried: a branch left behind is harmless, and the next scan opens a new
// one.
func (d Deps) scanPRClosed(ctx context.Context, bb teams.ScanBitbucket, key store.PRKey, state string) {
	ctx, cancel := context.WithTimeout(ctx, scanPRJobTimeout)
	defer cancel()
	tag := key.Tag()

	row, found, err := d.ScanPRs.CloseScanPR(ctx, key.Project, key.Repo, key.PRID, state)
	if err != nil {
		d.Log.WarnContext(ctx, tag+": scan PR "+state+", could not be stamped", logging.Err(err))
		return
	}
	if !found {
		d.Log.InfoContext(ctx, tag+": scan PR "+state+", not a live scan PR, nothing to close")
		return
	}
	if bb == nil {
		d.Log.WarnContext(ctx, tag+": scan PR "+state+", branch "+row.Branch+" kept: no Bitbucket client")
		return
	}
	// 404: the branch is gone already, which is the goal.
	if err := bb.DeleteBranch(ctx, key.Project, key.Repo, row.Branch); err != nil && bitbucket.Status(err) != http.StatusNotFound {
		d.Log.WarnContext(ctx, tag+": scan PR "+state+", branch "+row.Branch+" not deleted", logging.Err(err))
		return
	}
	d.Log.InfoContext(ctx, tag+": scan PR "+state+", branch deleted")
}

// scanPRNotice answers a human who talks to noergler on its scan PR, once
// per thread. The thread key is the parent a reply hangs under, else the
// comment itself. After the notice the triggering comment and the notice
// are claimed too, so a later reply under either stays silent: no
// ping-pong. A failed post keeps the claim: never two notices.
func (d Deps) scanPRNotice(ctx context.Context, bb teams.ScanBitbucket, l lang.Lang, key store.PRKey, p *webhook.Payload, mentioned bool) {
	ctx, cancel := context.WithTimeout(ctx, scanPRJobTimeout)
	defer cancel()
	tag := key.Tag()
	commentID := p.Comment.ID

	if bb == nil {
		d.Log.WarnContext(ctx, tag+": scan PR comment not answered: no Bitbucket client", "comment_id", commentID)
		return
	}

	thread := commentID
	if p.CommentParentID != 0 {
		thread = p.CommentParentID
	}
	// A reply without a mention is for noergler only under its own comment;
	// a reply to a human is the humans' conversation.
	if !mentioned {
		parent, err := bb.FetchPRComment(ctx, key.Project, key.Repo, key.PRID, p.CommentParentID)
		if err != nil {
			if bitbucket.Status(err) != http.StatusNotFound {
				d.Log.WarnContext(ctx, tag+": scan PR reply not answered: parent unreadable",
					"comment_id", commentID, "parent_id", p.CommentParentID, logging.Err(err))
			}
			return
		}
		if parent == nil || !strings.EqualFold(parent.Author.Name, bb.BotUsername()) {
			return
		}
	}

	claimed, err := d.ScanPRs.ClaimScanNotice(ctx, key.Project, key.Repo, key.PRID, thread)
	if err != nil {
		d.Log.WarnContext(ctx, tag+": scan PR notice not posted: claim failed", "comment_id", commentID, logging.Err(err))
		return
	}
	if !claimed {
		d.Log.InfoContext(ctx, tag+": scan PR thread already has its notice", "comment_id", commentID, "thread", thread)
		return
	}

	noticeID, err := bb.ReplyToComment(ctx, key.Project, key.Repo, key.PRID, commentID, scanPRNoticeText(l))
	if err != nil {
		d.Log.WarnContext(ctx, tag+": scan PR notice not posted", "comment_id", commentID, logging.Err(err))
	} else {
		d.Log.InfoContext(ctx, tag+": scan PR notice posted", "comment_id", commentID, "notice_id", noticeID)
	}
	for _, id := range []int{commentID, noticeID} {
		if id == 0 || id == thread {
			continue
		}
		if _, err := d.ScanPRs.ClaimScanNotice(ctx, key.Project, key.Repo, key.PRID, id); err != nil {
			d.Log.WarnContext(ctx, tag+": scan PR thread claim failed", "comment_id", id, logging.Err(err))
		}
	}
}
