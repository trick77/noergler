package review

import (
	"context"
	"fmt"
	"time"

	"github.com/trick77/noergler/internal/render"
	"github.com/trick77/noergler/internal/webhook"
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
	prTag := plan.prTag
	count, noticed, err := r.store.IncrementRewriteFullReviews(ctx, prReviewID)
	if err != nil {
		r.log.WarnContext(ctx, fmt.Sprintf("%s: rewrite full review not counted, no notice: %v", prTag, err))
		return
	}
	r.log.InfoContext(ctx, fmt.Sprintf("%s: full review %d on this PR forced by rewritten history", prTag, count))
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
	prTag, key := plan.prTag, plan.key
	actor := plan.pusher
	if actor == nil || actor.ID == 0 || actor.Name == "" {
		r.log.InfoContext(ctx, fmt.Sprintf("%s: rewrite notice not posted: the push names no pusher id (%d rewrite full reviews)", prTag, count))
		return
	}
	res, ok, err := r.store.ReserveRewriteNotice(ctx, prReviewID, actor.ID, time.Now())
	if err != nil {
		r.log.WarnContext(ctx, fmt.Sprintf("%s: rewrite notice to %s not posted: reserving it failed: %v", prTag, actor.Name, err))
		return
	}
	if !ok {
		r.log.InfoContext(ctx, fmt.Sprintf("%s: rewrite notice to %s not posted: the PR had one, or the pusher one within 7 days", prTag, actor.Name))
		return
	}
	l := r.languageFor(ctx, actor.Name)
	id, _, err := r.bitbucket.PostPRComment(ctx, key.Project, key.Repo, key.PRID, render.WrapProse(render.RewriteNotice(l, actor.Name, count)))
	if err != nil {
		r.log.ErrorContext(ctx, fmt.Sprintf("%s: rewrite notice to %s: post failed, reservation given back: %v", prTag, actor.Name, err))
		if rerr := r.store.ReleaseRewriteNotice(ctx, prReviewID, actor.ID, res); rerr != nil {
			r.log.ErrorContext(ctx, fmt.Sprintf("%s: rewrite notice to %s: giving the reservation back failed, the PR's and the pusher's slot stay taken: %v", prTag, actor.Name, rerr))
		}
		return
	}
	r.log.InfoContext(ctx, fmt.Sprintf("%s: rewrite notice posted to %s (comment %d, %d rewrite full reviews)", prTag, actor.Name, id, count))
}
