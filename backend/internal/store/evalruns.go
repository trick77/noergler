package store

import (
	"context"

	"github.com/jackc/pgx/v5"
)

// InsertEvalRun keeps a run under name. false when the name is taken:
// nothing is overwritten.
func (s *Store) InsertEvalRun(ctx context.Context, name string, report []byte) (bool, error) {
	tag, err := s.pool.Exec(ctx, `
		INSERT INTO eval_runs (name, report) VALUES ($1, $2)
		ON CONFLICT (name) DO NOTHING`, name, report)
	return err == nil && tag.RowsAffected() == 1, err
}

// EvalRuns are the runs made on this instance, by name.
func (s *Store) EvalRuns(ctx context.Context) ([]EvalRun, error) {
	rows, err := s.pool.Query(ctx, `SELECT name, report, created_at FROM eval_runs ORDER BY name`)
	if err != nil {
		return nil, err
	}
	return pgx.CollectRows(rows, func(row pgx.CollectableRow) (EvalRun, error) {
		var r EvalRun
		err := row.Scan(&r.Name, &r.Report, &r.CreatedAt)
		return r, err
	})
}
