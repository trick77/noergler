package store

import (
	"context"
	"errors"
	"time"

	"github.com/jackc/pgx/v5"
	"github.com/jackc/pgx/v5/pgconn"
)

// The daily security scan, migrations/0047_security_scan.sql. A day is a
// calendar date: the caller's time.Time is stored as its date in its own
// location (pgx's date codec), never shifted to UTC first.
//
// security_scan_calls is the scan's only cost ledger. It never enters
// spendCTE or prCostSQL: the dashboard reads it apart (ScanSummaryByTeam,
// DailyScanCost), and NULL cost is unpriced, counted, never summed as zero.

// ErrScanRunning is StartScan's answer when the team already has a running
// scan.
var ErrScanRunning = errors.New("store: a security scan is already running for this team")

// ClaimScanDay writes the team's row for day; false when it existed (the
// day is taken). The row is the daily limit.
func (s *Store) ClaimScanDay(ctx context.Context, team string, day time.Time) (bool, error) {
	tag, err := s.pool.Exec(ctx, `
		INSERT INTO security_scan_days (team_slug, day) VALUES ($1, $2::date)
		ON CONFLICT (team_slug, day) DO NOTHING`, team, day)
	if err != nil {
		return false, err
	}
	return tag.RowsAffected() == 1, nil
}

// GetScanDay reads the team's row for day; ok false when there is none.
func (s *Store) GetScanDay(ctx context.Context, team string, day time.Time) (ScanDay, bool, error) {
	var d ScanDay
	err := s.pool.QueryRow(ctx, `
		SELECT team_slug, day, claimed_at, finished_at, calls_used, outcome, scan_id
		  FROM security_scan_days WHERE team_slug = $1 AND day = $2::date`, team, day).
		Scan(&d.TeamSlug, &d.Day, &d.ClaimedAt, &d.FinishedAt, &d.CallsUsed, &d.Outcome, &d.ScanID)
	if errors.Is(err, pgx.ErrNoRows) {
		return ScanDay{}, false, nil
	}
	if err != nil {
		return ScanDay{}, false, err
	}
	return d, true, nil
}

// TakeScanCall takes one gateway call off the day's budget; false when max
// is used up, the day is finished or not claimed. One UPDATE, so concurrent
// takers never pass max.
func (s *Store) TakeScanCall(ctx context.Context, team string, day time.Time, max int) (bool, error) {
	tag, err := s.pool.Exec(ctx, `
		UPDATE security_scan_days SET calls_used = calls_used + 1
		 WHERE team_slug = $1 AND day = $2::date AND calls_used < $3 AND finished_at IS NULL`, team, day, max)
	if err != nil {
		return false, err
	}
	return tag.RowsAffected() == 1, nil
}

// SetScanDayScan records the scan worked on that day.
func (s *Store) SetScanDayScan(ctx context.Context, team string, day time.Time, scanID int64) error {
	_, err := s.pool.Exec(ctx, `UPDATE security_scan_days SET scan_id = $3 WHERE team_slug = $1 AND day = $2::date`,
		team, day, scanID)
	return err
}

// FinishScanDay stamps the day finished with outcome, once: a second call
// changes nothing.
func (s *Store) FinishScanDay(ctx context.Context, team string, day time.Time, outcome string) error {
	_, err := s.pool.Exec(ctx, `
		UPDATE security_scan_days SET finished_at = now(), outcome = $3
		 WHERE team_slug = $1 AND day = $2::date AND finished_at IS NULL`, team, day, outcome)
	return err
}

// StartScan writes a running scan and returns its id; ErrScanRunning when
// the team already has one.
func (s *Store) StartScan(ctx context.Context, sc Scan) (int64, error) {
	var id int64
	err := s.pool.QueryRow(ctx, `
		INSERT INTO security_scans (team_slug, project_key, repo_slug, branch, commit_id, status,
		                            next_path, next_line, files_total, files_scanned, files_skipped)
		VALUES ($1, $2, $3, $4, $5, 'running', $6, $7, $8, $9, $10)
		RETURNING id`,
		sc.TeamSlug, sc.Project, sc.Repo, sc.Branch, sc.CommitID,
		sc.NextPath, sc.NextLine, sc.FilesTotal, sc.FilesScanned, sc.FilesSkipped).Scan(&id)
	var pgErr *pgconn.PgError
	if errors.As(err, &pgErr) && pgErr.Code == "23505" && pgErr.ConstraintName == "security_scans_running_idx" {
		return 0, ErrScanRunning
	}
	return id, err
}

const scanColumns = `id, team_slug, project_key, repo_slug, branch, commit_id, status, end_reason,
		next_path, next_line, files_total, files_scanned, files_skipped, failed_attempts, started_at, updated_at, finished_at`

func scanTargets(sc *Scan) []any {
	return []any{&sc.ID, &sc.TeamSlug, &sc.Project, &sc.Repo, &sc.Branch, &sc.CommitID, &sc.Status, &sc.EndReason,
		&sc.NextPath, &sc.NextLine, &sc.FilesTotal, &sc.FilesScanned, &sc.FilesSkipped, &sc.FailedAttempts,
		&sc.StartedAt, &sc.UpdatedAt, &sc.FinishedAt}
}

// RunningScan is the team's running scan; ok false when there is none.
func (s *Store) RunningScan(ctx context.Context, team string) (Scan, bool, error) {
	var sc Scan
	err := s.pool.QueryRow(ctx, `SELECT `+scanColumns+` FROM security_scans WHERE team_slug = $1 AND status = 'running'`,
		team).Scan(scanTargets(&sc)...)
	if errors.Is(err, pgx.ErrNoRows) {
		return Scan{}, false, nil
	}
	if err != nil {
		return Scan{}, false, err
	}
	return sc, true, nil
}

// ScanByID is one scan in any status; ok false when there is none.
func (s *Store) ScanByID(ctx context.Context, id int64) (Scan, bool, error) {
	var sc Scan
	err := s.pool.QueryRow(ctx, `SELECT `+scanColumns+` FROM security_scans WHERE id = $1`, id).
		Scan(scanTargets(&sc)...)
	if errors.Is(err, pgx.ErrNoRows) {
		return Scan{}, false, nil
	}
	if err != nil {
		return Scan{}, false, err
	}
	return sc, true, nil
}

// AdvanceScan moves a running scan's cursor to where the next chunk starts,
// adds the chunk's file counts and resets the failure count.
func (s *Store) AdvanceScan(ctx context.Context, id int64, nextPath string, nextLine, scannedDelta, skippedDelta int) error {
	_, err := s.pool.Exec(ctx, `
		UPDATE security_scans SET next_path = $2, next_line = $3,
		       files_scanned = files_scanned + $4, files_skipped = files_skipped + $5,
		       failed_attempts = 0, updated_at = now()
		 WHERE id = $1 AND status = 'running'`, id, nextPath, nextLine, scannedDelta, skippedDelta)
	return err
}

// CompleteScan adds the last chunk's file counts and completes a running
// scan in one statement. Two writes would let a crash between them leave
// the counts added and the scan running: the resume scans the last chunk
// again and counts it twice, past files_total. The cursor stays at the
// last chunk's start.
func (s *Store) CompleteScan(ctx context.Context, id int64, scannedDelta, skippedDelta int) error {
	_, err := s.pool.Exec(ctx, `
		UPDATE security_scans SET files_scanned = files_scanned + $2, files_skipped = files_skipped + $3,
		       failed_attempts = 0, status = 'completed', end_reason = NULL, finished_at = now(), updated_at = now()
		 WHERE id = $1 AND status = 'running'`, id, scannedDelta, skippedDelta)
	return err
}

// FailScan counts one more failure at a running scan's cursor and returns
// the count; 0 when the scan is not running.
func (s *Store) FailScan(ctx context.Context, id int64) (int, error) {
	var n int
	err := s.pool.QueryRow(ctx, `
		UPDATE security_scans SET failed_attempts = failed_attempts + 1, updated_at = now()
		 WHERE id = $1 AND status = 'running' RETURNING failed_attempts`, id).Scan(&n)
	if errors.Is(err, pgx.ErrNoRows) {
		return 0, nil
	}
	return n, err
}

// EndScan ends a running scan as completed or abandoned; an ended scan is
// left alone.
func (s *Store) EndScan(ctx context.Context, id int64, status, endReason string) error {
	_, err := s.pool.Exec(ctx, `
		UPDATE security_scans SET status = $2, end_reason = $3, finished_at = now(), updated_at = now()
		 WHERE id = $1 AND status = 'running'`, id, status, nullIfEmpty(endReason))
	return err
}

// LastScanByRepo is the latest start of a scan per repo of the team, keyed
// by RepoKey. A repo never scanned is absent: the rotation takes it first,
// then the oldest.
func (s *Store) LastScanByRepo(ctx context.Context, team string) (map[PRKey]time.Time, error) {
	rows, err := s.pool.Query(ctx, `
		SELECT project_key, repo_slug, MAX(started_at) FROM security_scans
		 WHERE team_slug = $1 GROUP BY project_key, repo_slug`, team)
	if err != nil {
		return nil, err
	}
	defer rows.Close()
	out := map[PRKey]time.Time{}
	for rows.Next() {
		var project, repo string
		var at time.Time
		if err := rows.Scan(&project, &repo, &at); err != nil {
			return nil, err
		}
		out[RepoKey(project, repo)] = at
	}
	return out, rows.Err()
}

// InsertScanCall records one scan or judge call, the only ledger of it,
// with the same column handling as llm_calls (callArgs). A call that never
// answered (Call nil) has a NULL profile: scanAnswered tells it apart from
// an answered call the gateway did not price.
func (s *Store) InsertScanCall(ctx context.Context, c ScanCall) error {
	call := c.Call
	if call == nil {
		call = &LLMCall{}
	}
	args := append([]any{c.TeamSlug, c.Project, c.Repo, c.ScanID, c.Day, c.Kind, storable(c.Outcome)}, callArgs(*call)...)
	if c.Call == nil {
		args[7] = nil // profile, callColumns' first
	}
	_, err := s.pool.Exec(ctx, `
		INSERT INTO security_scan_calls (team_slug, project_key, repo_slug, scan_id, day, kind, outcome, `+callColumns+`)
		VALUES (`+placeholders(len(args))+`)`, args...)
	return err
}

// InsertScanFindings writes the findings in one transaction and returns
// their ids in input order.
func (s *Store) InsertScanFindings(ctx context.Context, fs []ScanFinding) ([]int64, error) {
	ids := make([]int64, 0, len(fs))
	err := s.inTx(ctx, func(tx pgx.Tx) error {
		for _, f := range fs {
			var id int64
			if err := tx.QueryRow(ctx, `
				INSERT INTO security_scan_findings (scan_id, team_slug, project_key, repo_slug, day, file, line, end_line,
				       category, headline, explanation, attack, evidence, fingerprint, has_secret, status,
				       drop_reason, judge_reason, proof, repeat_of)
				VALUES ($1, $2, $3, $4, $5::date, $6, $7, $8, $9, $10, $11, $12, $13, $14, $15, $16, $17, $18, $19, $20)
				RETURNING id`,
				f.ScanID, f.TeamSlug, f.Project, f.Repo, f.Day, storable(f.File), f.Line, f.EndLine,
				storable(f.Category), storable(f.Headline), storable(f.Explanation), storable(f.Attack),
				storableAll(f.Evidence), f.Fingerprint, f.HasSecret, f.Status,
				storablePtr(f.DropReason), storablePtr(f.JudgeReason), storableAll(f.Proof), f.RepeatOf).Scan(&id); err != nil {
				return err
			}
			ids = append(ids, id)
		}
		return nil
	})
	if err != nil {
		return nil, err
	}
	return ids, nil
}

const scanFindingColumns = `f.id, f.scan_id, f.team_slug, f.project_key, f.repo_slug, f.day, f.file, f.line, f.end_line,
		f.category, f.headline, f.explanation, f.attack, f.evidence, f.fingerprint, f.has_secret, f.status,
		f.drop_reason, f.judge_reason, f.proof, f.repeat_of, f.scan_pr_id, f.comment_id, f.reported_at, f.created_at`

func scanFinding(row pgx.CollectableRow, f *ScanFinding) error {
	return row.Scan(&f.ID, &f.ScanID, &f.TeamSlug, &f.Project, &f.Repo, &f.Day, &f.File, &f.Line, &f.EndLine,
		&f.Category, &f.Headline, &f.Explanation, &f.Attack, &f.Evidence, &f.Fingerprint, &f.HasSecret, &f.Status,
		&f.DropReason, &f.JudgeReason, &f.Proof, &f.RepeatOf, &f.ScanPRID, &f.CommentID, &f.ReportedAt, &f.CreatedAt)
}

// ScanVerdicts is, per fingerprint of the repo, the most recent judged row
// (judged_dropped, not_critical or critical): the verdict a repeat
// inherits. A fingerprint never judged is absent.
func (s *Store) ScanVerdicts(ctx context.Context, project, repo string, fingerprints []string) (map[string]ScanFinding, error) {
	out := map[string]ScanFinding{}
	if len(fingerprints) == 0 {
		return out, nil
	}
	fs, err := queryAll(ctx, s.pool, `
		SELECT DISTINCT ON (f.fingerprint) `+scanFindingColumns+`
		  FROM security_scan_findings f
		 WHERE f.project_key = $1 AND f.repo_slug = $2 AND f.fingerprint = ANY($3)
		   AND f.status IN ('judged_dropped', 'not_critical', 'critical')
		 ORDER BY f.fingerprint, f.id DESC`, []any{project, repo, fingerprints}, scanFinding)
	if err != nil {
		return nil, err
	}
	for _, f := range fs {
		out[f.Fingerprint] = f
	}
	return out, nil
}

// SetScanVerdict stores the judge's verdict on an unjudged finding.
func (s *Store) SetScanVerdict(ctx context.Context, id int64, status, judgeReason string, proof []string) error {
	_, err := s.pool.Exec(ctx, `
		UPDATE security_scan_findings SET status = $2, judge_reason = $3, proof = $4 WHERE id = $1`,
		id, status, nullIfEmpty(storable(judgeReason)), storableAll(proof))
	return err
}

// UnjudgedScanFindings are the scan's findings that wait for the judge, by
// id.
func (s *Store) UnjudgedScanFindings(ctx context.Context, scanID int64) ([]ScanFinding, error) {
	return queryAll(ctx, s.pool, `
		SELECT `+scanFindingColumns+` FROM security_scan_findings f
		 WHERE f.scan_id = $1 AND f.status = 'unjudged' ORDER BY f.id`, []any{scanID}, scanFinding)
}

// UnjudgedScansOf is the team's scans with findings that wait for the
// judge, found on since's date or later: oldest scan first.
func (s *Store) UnjudgedScansOf(ctx context.Context, team string, since time.Time) ([]int64, error) {
	rows, err := s.pool.Query(ctx, `
		SELECT scan_id FROM security_scan_findings
		 WHERE team_slug = $1 AND status = 'unjudged' AND day >= $2::date
		 GROUP BY scan_id ORDER BY scan_id`, team, since)
	if err != nil {
		return nil, err
	}
	return pgx.CollectRows(rows, pgx.RowTo[int64])
}

// ReportableScanFindings are the team's critical findings not reported yet:
// status critical, or a repeat of a critical row, and no row with the same
// fingerprint of the repo already in a live (opening, open) scan PR. Also
// what is reported again the day after a report_no_permission. A row found
// while its fingerprint sat in a live scan PR is stamped by CloseScanPR, so
// only a scan after the close reports that fingerprint again.
func (s *Store) ReportableScanFindings(ctx context.Context, team string) ([]ScanFinding, error) {
	return queryAll(ctx, s.pool, `
		SELECT `+scanFindingColumns+` FROM security_scan_findings f
		 WHERE f.team_slug = $1 AND f.reported_at IS NULL
		   AND (f.status = 'critical'
		        OR (f.status = 'repeat' AND EXISTS (
		            SELECT 1 FROM security_scan_findings o WHERE o.id = f.repeat_of AND o.status = 'critical')))
		   AND NOT EXISTS (
		        SELECT 1 FROM security_scan_findings x JOIN security_scan_prs p ON p.id = x.scan_pr_id
		         WHERE x.project_key = f.project_key AND x.repo_slug = f.repo_slug AND x.fingerprint = f.fingerprint
		           AND p.state IN ('opening', 'open'))
		 ORDER BY f.project_key, f.repo_slug, f.id`, []any{team}, scanFinding)
}

// MarkScanFindingReported stamps the finding as reported in the scan PR's
// comment.
func (s *Store) MarkScanFindingReported(ctx context.Context, id, scanPRID int64, commentID int) error {
	_, err := s.pool.Exec(ctx, `
		UPDATE security_scan_findings SET scan_pr_id = $2, comment_id = $3, reported_at = now() WHERE id = $1`,
		id, scanPRID, commentID)
	return err
}

// DropScanReport gives up reporting on a repo that is gone (deleted or
// moved): its unreported critical and repeat rows are stamped reported_at
// with no scan PR and no comment, so ReportableScanFindings never returns
// them again, and a live scan PR row is closed as deleted. Returns how many
// findings were stamped.
func (s *Store) DropScanReport(ctx context.Context, project, repo string) (int64, error) {
	var n int64
	err := s.inTx(ctx, func(tx pgx.Tx) error {
		tag, err := tx.Exec(ctx, `
			UPDATE security_scan_findings SET reported_at = now(), scan_pr_id = NULL, comment_id = NULL
			 WHERE project_key = $1 AND repo_slug = $2 AND reported_at IS NULL AND status IN ('critical', 'repeat')`,
			project, repo)
		if err != nil {
			return err
		}
		n = tag.RowsAffected()
		_, err = tx.Exec(ctx, `
			UPDATE security_scan_prs SET state = 'deleted', closed_at = now()
			 WHERE project_key = $1 AND repo_slug = $2 AND state IN ('opening', 'open')`, project, repo)
		return err
	})
	if err != nil {
		return 0, err
	}
	return n, nil
}

const scanPRColumns = `id, team_slug, project_key, repo_slug, branch, commit_id, pr_id, state, created_at, closed_at`

func scanPRTargets(p *ScanPR) []any {
	return []any{&p.ID, &p.TeamSlug, &p.Project, &p.Repo, &p.Branch, &p.CommitID, &p.PRID, &p.State,
		&p.CreatedAt, &p.ClosedAt}
}

// OpenScanPR is the repo's live scan PR (opening or open); ok false when
// there is none.
func (s *Store) OpenScanPR(ctx context.Context, project, repo string) (ScanPR, bool, error) {
	var p ScanPR
	err := s.pool.QueryRow(ctx, `SELECT `+scanPRColumns+` FROM security_scan_prs
		 WHERE project_key = $1 AND repo_slug = $2 AND state IN ('opening', 'open')`, project, repo).
		Scan(scanPRTargets(&p)...)
	if errors.Is(err, pgx.ErrNoRows) {
		return ScanPR{}, false, nil
	}
	if err != nil {
		return ScanPR{}, false, err
	}
	return p, true, nil
}

// InsertScanPR writes a scan PR in state opening, pr_id NULL, before
// Bitbucket is asked. A second live scan PR for the repo is refused by the
// unique index.
func (s *Store) InsertScanPR(ctx context.Context, p ScanPR) (int64, error) {
	var id int64
	err := s.pool.QueryRow(ctx, `
		INSERT INTO security_scan_prs (team_slug, project_key, repo_slug, branch, commit_id, state)
		VALUES ($1, $2, $3, $4, $5, 'opening') RETURNING id`,
		p.TeamSlug, p.Project, p.Repo, p.Branch, p.CommitID).Scan(&id)
	return id, err
}

// SetScanPROpen records the PR Bitbucket opened.
func (s *Store) SetScanPROpen(ctx context.Context, id int64, prID int) error {
	_, err := s.pool.Exec(ctx, `UPDATE security_scan_prs SET pr_id = $2, state = 'open' WHERE id = $1`, id, prID)
	return err
}

// RefreshScanPR points an opening scan PR row at another branch and commit:
// a row whose branch Bitbucket never got is reused on a later day with that
// day's branch and newest commit. Rows past opening are left alone.
func (s *Store) RefreshScanPR(ctx context.Context, id int64, branch, commit string) error {
	_, err := s.pool.Exec(ctx, `
		UPDATE security_scan_prs SET branch = $2, commit_id = $3 WHERE id = $1 AND state = 'opening'`,
		id, branch, commit)
	return err
}

// CloseScanPR stamps the repo's live scan PR prID declined, merged or
// deleted and returns it, so the caller can delete its branch; ok false
// when prID is no live scan PR. In the same transaction every unreported
// critical or repeat row of the repo whose fingerprint is in that PR is
// stamped reported in it (no comment): it was found while the PR was live,
// and only a scan after the close reports the fingerprint again.
func (s *Store) CloseScanPR(ctx context.Context, project, repo string, prID int, state string) (ScanPR, bool, error) {
	var p ScanPR
	found := false
	err := s.inTx(ctx, func(tx pgx.Tx) error {
		err := tx.QueryRow(ctx, `
			UPDATE security_scan_prs SET state = $4, closed_at = now()
			 WHERE project_key = $1 AND repo_slug = $2 AND pr_id = $3 AND state IN ('opening', 'open')
			RETURNING `+scanPRColumns, project, repo, prID, state).Scan(scanPRTargets(&p)...)
		if errors.Is(err, pgx.ErrNoRows) {
			return nil
		}
		if err != nil {
			return err
		}
		found = true
		_, err = tx.Exec(ctx, `
			UPDATE security_scan_findings f SET reported_at = now(), scan_pr_id = $3, comment_id = NULL
			 WHERE f.project_key = $1 AND f.repo_slug = $2 AND f.reported_at IS NULL
			   AND f.status IN ('critical', 'repeat')
			   AND f.fingerprint IN (SELECT x.fingerprint FROM security_scan_findings x WHERE x.scan_pr_id = $3)`,
			project, repo, p.ID)
		return err
	})
	if err != nil {
		return ScanPR{}, false, err
	}
	if !found {
		return ScanPR{}, false, nil
	}
	return p, true, nil
}

// IsScanPR reports whether prID was ever a scan PR of the repo.
func (s *Store) IsScanPR(ctx context.Context, project, repo string, prID int) (bool, error) {
	var ok bool
	err := s.pool.QueryRow(ctx, `SELECT EXISTS (SELECT 1 FROM security_scan_prs
		 WHERE project_key = $1 AND repo_slug = $2 AND pr_id = $3)`, project, repo, prID).Scan(&ok)
	return ok, err
}

// ClaimScanNotice claims the one notice on a scan PR's thread; false when
// it was claimed before.
func (s *Store) ClaimScanNotice(ctx context.Context, project, repo string, prID, rootCommentID int) (bool, error) {
	tag, err := s.pool.Exec(ctx, `
		INSERT INTO security_scan_notices (project_key, repo_slug, pr_id, root_comment_id) VALUES ($1, $2, $3, $4)
		ON CONFLICT DO NOTHING`, project, repo, prID, rootCommentID)
	if err != nil {
		return false, err
	}
	return tag.RowsAffected() == 1, nil
}

// ScanSummaryByTeam is every team's scan figures since since: finding
// counts and call cost in the window, LastDay off the team's most recent
// day row, NoPermission off its most recent finished one (today's fresh
// claim has no outcome yet and must not clear yesterday's). Never a
// finding's text.
func (s *Store) ScanSummaryByTeam(ctx context.Context, since time.Time) (map[string]ScanSummary, error) {
	out := map[string]ScanSummary{}
	type teamRow struct {
		team string
		sum  ScanSummary
	}
	days, err := queryAll(ctx, s.pool, `
		SELECT DISTINCT ON (d.team_slug) d.team_slug, d.day,
		       COALESCE((SELECT f.outcome = 'report_no_permission' FROM security_scan_days f
		                  WHERE f.team_slug = d.team_slug AND f.finished_at IS NOT NULL
		                  ORDER BY f.day DESC LIMIT 1), false)
		  FROM security_scan_days d ORDER BY d.team_slug, d.day DESC`, nil,
		func(row pgx.CollectableRow, r *teamRow) error {
			var day time.Time
			if err := row.Scan(&r.team, &day, &r.sum.NoPermission); err != nil {
				return err
			}
			r.sum.LastDay = &day
			return nil
		})
	if err != nil {
		return nil, err
	}
	for _, r := range days {
		out[r.team] = r.sum
	}
	counts, err := queryAll(ctx, s.pool, `
		SELECT team_slug,
		       COUNT(*) FILTER (WHERE status = 'critical'),
		       COUNT(*) FILTER (WHERE status = 'not_critical'),
		       COUNT(*) FILTER (WHERE status IN ('dropped_validation', 'judged_dropped'))
		  FROM security_scan_findings WHERE created_at >= $1 GROUP BY team_slug`, []any{since},
		func(row pgx.CollectableRow, r *teamRow) error {
			return row.Scan(&r.team, &r.sum.Critical, &r.sum.NotCritical, &r.sum.Dropped)
		})
	if err != nil {
		return nil, err
	}
	for _, r := range counts {
		sum := out[r.team]
		sum.Critical, sum.NotCritical, sum.Dropped = r.sum.Critical, r.sum.NotCritical, r.sum.Dropped
		out[r.team] = sum
	}
	costs, err := queryAll(ctx, s.pool, `
		SELECT team_slug, SUM(cost_nano_usd)::bigint, COUNT(*) FILTER (WHERE `+scanUnpriced+`)
		  FROM security_scan_calls WHERE created_at >= $1 GROUP BY team_slug`, []any{since},
		func(row pgx.CollectableRow, r *teamRow) error {
			return row.Scan(&r.team, &r.sum.CostNanoUSD, &r.sum.Unpriced)
		})
	if err != nil {
		return nil, err
	}
	for _, r := range costs {
		sum := out[r.team]
		sum.CostNanoUSD, sum.Unpriced = r.sum.CostNanoUSD, r.sum.Unpriced
		out[r.team] = sum
	}
	return out, nil
}

// RecentScanDays is the team's last limit days, newest first, with the
// scan worked on each (empty Project and Repo when none was) and that
// day's critical findings. PRID is the scan PR they were reported in.
func (s *Store) RecentScanDays(ctx context.Context, team string, limit int) ([]ScanDayRow, error) {
	return queryAll(ctx, s.pool, `
		SELECT d.day, COALESCE(sc.project_key, ''), COALESCE(sc.repo_slug, ''),
		       COALESCE(sc.files_scanned, 0), COALESCE(sc.files_total, 0),
		       (SELECT COUNT(*) FROM security_scan_findings f
		         WHERE f.scan_id = d.scan_id AND f.day = d.day AND f.status = 'critical'),
		       (SELECT p.pr_id FROM security_scan_findings f JOIN security_scan_prs p ON p.id = f.scan_pr_id
		         WHERE f.scan_id = d.scan_id AND f.day = d.day AND f.status = 'critical'
		         ORDER BY f.reported_at DESC, f.id DESC LIMIT 1)
		  FROM security_scan_days d LEFT JOIN security_scans sc ON sc.id = d.scan_id
		 WHERE d.team_slug = $1
		 ORDER BY d.day DESC
		 LIMIT $2`, []any{team, limit},
		func(row pgx.CollectableRow, r *ScanDayRow) error {
			return row.Scan(&r.Day, &r.Project, &r.Repo, &r.FilesScanned, &r.FilesTotal, &r.Critical, &r.PRID)
		})
}

// scanUnpriced is a security_scan_calls row the gateway answered and did
// not price. A call that never answered (timeout, transport error) billed
// nothing: its NULL cost is no unknown, it never counts as unpriced.
const scanUnpriced = `profile IS NOT NULL AND cost_nano_usd IS NULL`

// DailyScanCost is the scan cost per day (the call's scan day) and team
// since since's date, oldest first. A day with any unpriced call has no
// cost: a partial sum would read as the whole. Unanswered calls add 0.
func (s *Store) DailyScanCost(ctx context.Context, since time.Time) ([]ScanCostBucket, error) {
	return queryAll(ctx, s.pool, `
		SELECT day, team_slug,
		       CASE WHEN COUNT(*) FILTER (WHERE `+scanUnpriced+`) > 0 THEN NULL
		            ELSE COALESCE(SUM(cost_nano_usd), 0)::bigint END,
		       COUNT(*) FILTER (WHERE `+scanUnpriced+`)
		  FROM security_scan_calls WHERE day >= $1::date
		 GROUP BY day, team_slug ORDER BY day, team_slug`, []any{since},
		func(row pgx.CollectableRow, b *ScanCostBucket) error {
			return row.Scan(&b.Day, &b.TeamSlug, &b.CostNanoUSD, &b.Unpriced)
		})
}

// storableAll makes every string storable; nil becomes empty, for the
// NOT NULL arrays.
func storableAll(ss []string) []string {
	out := make([]string, 0, len(ss))
	for _, s := range ss {
		out = append(out, storable(s))
	}
	return out
}

func storablePtr(s *string) *string {
	if s == nil {
		return nil
	}
	v := storable(*s)
	return &v
}
