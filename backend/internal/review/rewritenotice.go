package review

import (
	"context"
	"time"

	"github.com/trick77/noergler/internal/render"
	"github.com/trick77/noergler/internal/webhook"
	"github.com/trick77/ship/kit/logging"
)

// rewriteNoticeAfter is the full review forced by rewritten history that
// brings the pusher the notice: one or two are a rebase that was needed.
const rewriteNoticeAfter = 3

// pusherOf is the push's actor as the plan keeps it; nil when the payload
// names nobody.
func pusherOf(p *webhook.Payload) *webhook.User {
	if p.Actor == nil {
		return nil
	}
	u := *p.Actor
	return &u
}

// countRewriteReview counts a completed full review that rewritten history
// forced on the PR, and from the rewriteNoticeAfter-th on posts the PR's
// one notice to the pusher. Never for a mention, a merge in the range or an
// empty range (rewriteFull is not set). Fails closed: a store fault counts
// nothing and posts nothing; the review itself is done by now.
func (r *Reviewer) countRewriteReview(ctx context.Context, plan *reviewPlan, prReviewID int64) {
	if !plan.rewriteFull || plan.mention || prReviewID == 0 {
		return
	}
	count, noticed, err := r.store.IncrementRewriteFullReviews(ctx, prReviewID)
	if err != nil {
		r.log.WarnContext(ctx, "rewrite full review not counted, no notice", logging.Err(err))
		return
	}
	r.log.InfoContext(ctx, "full review forced by rewritten history", "count", count)
	if count < rewriteNoticeAfter || noticed {
		return
	}
	r.postRewriteNotice(ctx, plan, prReviewID, count)
}

// postRewriteNotice tells the pusher, never the PR's author in their
// place, that rewriting the history costs a full review each time. The PR's
// slot and the pusher's weekly one are reserved first and given back when
// the post fails, so the next rewrite full review tries again. No bot-reply
// record: a reply under it without a mention stays unanswered.
func (r *Reviewer) postRewriteNotice(ctx context.Context, plan *reviewPlan, prReviewID int64, count int) {
	key := plan.key
	actor := plan.pusher
	if actor == nil || actor.ID == 0 || actor.Name == "" {
		r.log.InfoContext(ctx, "rewrite notice not posted: the push names no pusher id", "count", count)
		return
	}
	res, ok, err := r.store.ReserveRewriteNotice(ctx, prReviewID, actor.ID, time.Now())
	if err != nil {
		r.log.WarnContext(ctx, "rewrite notice not posted: reserving it failed", "user", actor.Name, logging.Err(err))
		return
	}
	if !ok {
		r.log.InfoContext(ctx, "rewrite notice not posted: the PR had one, or the pusher one within 7 days", "user", actor.Name)
		return
	}
	l := r.languageFor(ctx, actor.Name)
	id, _, err := r.bitbucket.PostPRComment(ctx, key.Project, key.Repo, key.PRID, render.WrapProse(render.RewriteNotice(l, actor.Name, count)))
	if err != nil {
		r.log.ErrorContext(ctx, "rewrite notice failed to post, reservation given back", "user", actor.Name, logging.Err(err))
		if rerr := r.store.ReleaseRewriteNotice(ctx, prReviewID, actor.ID, res); rerr != nil {
			r.log.ErrorContext(ctx, "giving the rewrite notice's reservation back failed, the PR's and the pusher's slot stay taken",
				"user", actor.Name, logging.Err(rerr))
		}
		return
	}
	r.log.InfoContext(ctx, "rewrite notice posted", "user", actor.Name, "comment_id", id, "count", count)
}
