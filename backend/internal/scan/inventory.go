package scan

import (
	"cmp"
	"context"
	"fmt"
	"net/http"
	"slices"
	"time"

	"github.com/trick77/noergler/internal/bitbucket"
	"github.com/trick77/noergler/internal/config"
	"github.com/trick77/noergler/internal/store"
)

// Lister is the part of the Bitbucket client the inventory needs.
type Lister interface {
	ListProjectRepos(ctx context.Context, project string) ([]bitbucket.Repo, error)
	RepoInfo(ctx context.Context, project, repo string) (bitbucket.Repo, error)
}

// Eligible reports whether the team's scan covers the repo: not archived
// and reviewed by the team (owned, not carved out by exclude_repos).
func Eligible(team *config.Team, r bitbucket.Repo) bool {
	return !r.Archived && team.ReviewsRepo(r.Project, r.Slug)
}

// Inventory lists live what the team's scan covers: every whole-project
// claim is listed, every repo claim asked one by one; a repo is kept when
// Eligible. The result is sorted by (project, slug) bytewise and
// de-duplicated.
//
// A claim Bitbucket answers 404 for, and a repo claim the bot may not read
// (401/403), is skipped and returned in gone ("PROJ" or "PROJ/repo"); the
// caller logs it. Any other error aborts, a project listing's 401/403
// too: a half inventory would restart the rotation.
func Inventory(ctx context.Context, bb Lister, team *config.Team) (repos []bitbucket.Repo, gone []string, err error) {
	seen := map[store.PRKey]bool{}
	keep := func(r bitbucket.Repo) {
		k := store.RepoKey(r.Project, r.Slug)
		if seen[k] || !Eligible(team, r) {
			return
		}
		seen[k] = true
		repos = append(repos, r)
	}
	for _, p := range team.Projects {
		if p.Repos == nil {
			list, err := bb.ListProjectRepos(ctx, p.Key)
			if bitbucket.Status(err) == http.StatusNotFound {
				gone = append(gone, p.Key)
				continue
			}
			if err != nil {
				return nil, nil, fmt.Errorf("list repos of project %s: %w", p.Key, err)
			}
			for _, r := range list {
				keep(r)
			}
			continue
		}
		for _, slug := range p.Repos {
			r, err := bb.RepoInfo(ctx, p.Key, slug)
			if s := bitbucket.Status(err); s == http.StatusNotFound || s == http.StatusUnauthorized || s == http.StatusForbidden {
				gone = append(gone, p.Key+"/"+slug)
				continue
			}
			if err != nil {
				return nil, nil, fmt.Errorf("repo %s/%s: %w", p.Key, slug, err)
			}
			keep(r)
		}
	}
	slices.SortFunc(repos, compareRepo)
	return repos, gone, nil
}

func compareRepo(a, b bitbucket.Repo) int {
	return cmp.Or(cmp.Compare(a.Project, b.Project), cmp.Compare(a.Slug, b.Slug))
}

// Next picks the repo with the oldest last scan; a repo never scanned
// comes first; ties go by (project, slug). skip holds repos not to pick
// today (abandoned today). ok is false when nothing is left.
func Next(repos []bitbucket.Repo, last map[store.PRKey]time.Time, skip map[store.PRKey]bool) (bitbucket.Repo, bool) {
	type cand struct {
		repo    bitbucket.Repo
		at      time.Time
		scanned bool
	}
	before := func(a, b cand) bool {
		if a.scanned != b.scanned {
			return !a.scanned
		}
		if a.scanned && !a.at.Equal(b.at) {
			return a.at.Before(b.at)
		}
		return compareRepo(a.repo, b.repo) < 0
	}
	var best cand
	found := false
	for _, r := range repos {
		k := store.RepoKey(r.Project, r.Slug)
		if skip[k] {
			continue
		}
		at, scanned := last[k]
		c := cand{repo: r, at: at, scanned: scanned}
		if !found || before(c, best) {
			best, found = c, true
		}
	}
	return best.repo, found
}
