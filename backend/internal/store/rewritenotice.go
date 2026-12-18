package store

import (
	"context"
	"errors"
	"time"

	"github.com/jackc/pgx/v5"
)

// rewriteNoticeWeek is how long a pusher's notice blocks the next one, over
// every PR and team of the instance.
const rewriteNoticeWeek = 7 * 24 * time.Hour

// IncrementRewriteFullReviews counts one more full review that rewritten
// history forced on the PR. count is the new total; noticed is whether the
// PR's one notice is already taken.
func (s *Store) IncrementRewriteFullReviews(ctx context.Context, prID int64) (count int, noticed bool, err error) {
	err = s.pool.QueryRow(ctx, `
		UPDATE pull_requests SET rewrite_full_reviews = rewrite_full_reviews + 1, updated_at = now()
		WHERE id = $1
		RETURNING rewrite_full_reviews, rewrite_notice_at IS NOT NULL`, prID).Scan(&count, &noticed)
	return count, noticed, err
}

// RewriteReservation is what ReserveRewriteNotice took, for
// ReleaseRewriteNotice to give back.
type RewriteReservation struct {
	// PriorUserNoticeAt is the pusher's last notice before this one; nil
	// when the pusher had no row.
	PriorUserNoticeAt *time.Time
}

// errNoSlot rolls the reservation back; never returned.
var errNoSlot = errors.New("no rewrite notice slot")

// ReserveRewriteNotice takes the PR's one notice and the pusher's weekly
// one at now, in one transaction: ok only when both are free, else nothing
// is written. now is the caller's clock, not the server's, for the week.
// Two reservations for one pusher race on the row: exactly one wins.
func (s *Store) ReserveRewriteNotice(ctx context.Context, prID int64, userID int, now time.Time) (res RewriteReservation, ok bool, err error) {
	err = s.inTx(ctx, func(tx pgx.Tx) error {
		tag, err := tx.Exec(ctx, `
			UPDATE pull_requests SET rewrite_notice_at = $2, updated_at = now()
			WHERE id = $1 AND rewrite_notice_at IS NULL`, prID, now)
		if err != nil {
			return err
		}
		if tag.RowsAffected() == 0 {
			return errNoSlot
		}
		// A concurrent insert of the same pusher blocks here until it
		// commits (then this one inserts nothing and reads its row below)
		// or rolls back (then this one inserts).
		tag, err = tx.Exec(ctx, `
			INSERT INTO rewrite_notices (user_id, last_notice_at) VALUES ($1, $2)
			ON CONFLICT (user_id) DO NOTHING`, userID, now)
		if err != nil {
			return err
		}
		if tag.RowsAffected() == 1 {
			return nil
		}
		var prior time.Time
		if err := tx.QueryRow(ctx, `
			SELECT last_notice_at FROM rewrite_notices WHERE user_id = $1 FOR UPDATE`, userID).Scan(&prior); err != nil {
			return err
		}
		if prior.After(now.Add(-rewriteNoticeWeek)) {
			return errNoSlot
		}
		if _, err := tx.Exec(ctx, `
			UPDATE rewrite_notices SET last_notice_at = $2 WHERE user_id = $1`, userID, now); err != nil {
			return err
		}
		res.PriorUserNoticeAt = &prior
		return nil
	})
	if errors.Is(err, errNoSlot) {
		return RewriteReservation{}, false, nil
	}
	if err != nil {
		return RewriteReservation{}, false, err
	}
	return res, true, nil
}

// ReleaseRewriteNotice gives back what ReserveRewriteNotice took (the post
// failed): the PR's slot is free again and the pusher's row is as before,
// gone when there was none.
func (s *Store) ReleaseRewriteNotice(ctx context.Context, prID int64, userID int, res RewriteReservation) error {
	return s.inTx(ctx, func(tx pgx.Tx) error {
		if _, err := tx.Exec(ctx, `
			UPDATE pull_requests SET rewrite_notice_at = NULL, updated_at = now() WHERE id = $1`, prID); err != nil {
			return err
		}
		if res.PriorUserNoticeAt == nil {
			_, err := tx.Exec(ctx, `DELETE FROM rewrite_notices WHERE user_id = $1`, userID)
			return err
		}
		_, err := tx.Exec(ctx, `
			UPDATE rewrite_notices SET last_notice_at = $2 WHERE user_id = $1`, userID, *res.PriorUserNoticeAt)
		return err
	})
}
