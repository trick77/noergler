package teams

import (
	"context"
	"errors"
	"fmt"
	"log/slog"
	"slices"

	"github.com/trick77/noergler/internal/config"
	"github.com/trick77/noergler/internal/store"
)

// ClaimStore is what reconciliation needs of the store.
type ClaimStore interface {
	ListAllClaims(ctx context.Context) (map[string][]config.ProjectScope, error)
	GetAllSettings(ctx context.Context) (map[string]store.TeamSettings, error)
	AddClaims(ctx context.Context, teamSlug string, scopes []config.ProjectScope, claimedBy string) ([]string, error)
	PutSettings(ctx context.Context, teamSlug string, t store.TeamSettings, updatedBy string) error
}

// seededBy is the audit value on a row written from the config file.
const seededBy = "teams.yaml"

// Reconcile settles teams.yaml against the DB, in place, before any Runtime
// exists.
//
// The DB wins: a slug it knows carries the claims and the settings, and
// teams.yaml's projects: block is ignored entirely. A slug ListAllClaims
// does not name is seeded from teams.yaml once; one that had claims and
// removed them all is still named, with none. A seed that collides with another team's
// claims disables that team alone and skips its settings step.
//
// It MUST run before the per-team loop builds any Reviewer: review.New
// copies config.Review by value into an unexported field, so a Reviewer
// constructed first would hold the teams.yaml author lists for the life of
// the process, with no setter for anything but the two author lists and
// the PR description switch.
//
// A failure to read either table is a shared-layer fault and comes back as
// err: nothing works without them, and it aborts boot. A per-team seed
// conflict never does.
func Reconcile(ctx context.Context, db ClaimStore, teams map[string]*config.Team, order []string, log *slog.Logger) (map[string]string, error) {
	claims, err := db.ListAllClaims(ctx)
	if err != nil {
		return nil, fmt.Errorf("read team claims: %w", err)
	}
	settings, err := db.GetAllSettings(ctx)
	if err != nil {
		return nil, fmt.Errorf("read team settings: %w", err)
	}

	seedErrors := map[string]string{}
	// order, not a map range: with two teams seeding overlapping claims the
	// earlier one wins and the later is disabled, and which is which must not
	// depend on Go's map iteration.
	for _, slug := range order {
		team, ok := teams[slug]
		if !ok {
			continue
		}
		reason, err := reconcileClaims(ctx, db, slug, team, claims, log)
		if err != nil {
			return nil, err
		}
		if reason != "" {
			seedErrors[slug] = reason
			// Disabled, so the team's settings are left alone.
			continue
		}
		if err := reconcileSettings(ctx, db, slug, team, settings, log); err != nil {
			return nil, err
		}
	}
	return seedErrors, nil
}

// reconcileClaims returns a disable reason, or "" when the team is fine.
//
// Only a ClaimConflict disables one team. Any other AddClaims failure comes
// back as err and aborts boot, because it means the claims table is unusable
// rather than contested.
func reconcileClaims(ctx context.Context, db ClaimStore, slug string, team *config.Team, claims map[string][]config.ProjectScope, log *slog.Logger) (string, error) {
	if scopes, known := claims[slug]; known {
		// Seeded once and since emptied: teams.yaml projects are not a
		// seed any more, and dropping them silently left an operator
		// staring at ownership 403s.
		if len(scopes) == 0 && len(team.Projects) > 0 {
			log.WarnContext(ctx, "teams.yaml projects ignored: claims were seeded before and since removed (claim via POST /onboard)", "team", slug)
		}
		team.Projects = scopes
		return "", nil
	}
	if len(team.Projects) == 0 {
		log.InfoContext(ctx, "no claims yet (claim via POST /onboard)", "team", slug)
		return "", nil
	}
	added, err := db.AddClaims(ctx, slug, team.Projects, seededBy)
	if err != nil {
		var conflict *store.ClaimConflict
		if errors.As(err, &conflict) {
			return "teams.yaml seed: " + conflict.Error(), nil
		}
		return "", fmt.Errorf("seed claims for team %s: %w", slug, err)
	}
	log.InfoContext(ctx, "claims seeded from teams.yaml", "team", slug, "count", len(added))
	return "", nil
}

// reconcileSettings writes the config's lists to the DB the first time a
// team is seen and reads them back on every later boot.
//
// The seed branch effectively always fires on a team's first boot, because
// exclude_repos defaults to ["*-infra"]. That is how the default row comes to
// exist, independently of the column default.
// A failed write aborts boot: an unusable settings table is a shared-layer
// fault, not one team's.
func reconcileSettings(ctx context.Context, db ClaimStore, slug string, team *config.Team, settings map[string]store.TeamSettings, log *slog.Logger) error {
	if s, known := settings[slug]; known {
		// An existing team gets no branch exclude it did not set (user,
		// 2026-10-20), so a teams.yaml or REVIEW_EXCLUDE_*_BRANCHES value
		// for it is dropped: said once per boot, not silently.
		if !slices.Equal(team.Review.ExcludeSourceBranches, s.ExcludeSourceBranches) && len(team.Review.ExcludeSourceBranches) > 0 ||
			!slices.Equal(team.Review.ExcludeTargetBranches, s.ExcludeTargetBranches) && len(team.Review.ExcludeTargetBranches) > 0 {
			log.InfoContext(ctx, "configured exclude_*_branches ignored: the team's settings row wins (set via PUT /teams/{team}/settings)", "team", slug)
		}
		applySettings(team, s)
		return nil
	}
	s := settingsOf(team)
	if len(s.AutoReviewAuthors) == 0 && len(s.IgnoreAuthors) == 0 && len(s.ExcludeRepos) == 0 &&
		len(s.ExcludeSourceBranches) == 0 && len(s.ExcludeTargetBranches) == 0 {
		return nil
	}
	if err := db.PutSettings(ctx, slug, s, seededBy); err != nil {
		return fmt.Errorf("seed settings for team %s: %w", slug, err)
	}
	return nil
}
