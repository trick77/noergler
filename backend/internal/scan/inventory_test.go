package scan

import (
	"context"
	"errors"
	"slices"
	"testing"
	"time"

	"github.com/trick77/noergler/internal/bitbucket"
	"github.com/trick77/noergler/internal/config"
	"github.com/trick77/noergler/internal/store"
)

func testTeam(projects ...config.ProjectScope) *config.Team {
	t := &config.Team{Slug: "t", Projects: projects}
	t.Review.ExcludeRepos = []string{"*-infra"}
	return t
}

func TestEligible(t *testing.T) {
	team := testTeam(
		config.ProjectScope{Key: "P"},
		config.ProjectScope{Key: "Q", Repos: []string{"x-infra"}},
	)
	tests := []struct {
		name string
		repo bitbucket.Repo
		want bool
	}{
		{"owned", bitbucket.Repo{Project: "P", Slug: "app"}, true},
		{"archived", bitbucket.Repo{Project: "P", Slug: "app", Archived: true}, false},
		{"not owned", bitbucket.Repo{Project: "R", Slug: "app"}, false},
		{"not claimed in narrowed project", bitbucket.Repo{Project: "Q", Slug: "app"}, false},
		{"carved out by exclude_repos", bitbucket.Repo{Project: "P", Slug: "a-infra"}, false},
		{"explicit claim beats exclude_repos", bitbucket.Repo{Project: "Q", Slug: "x-infra"}, true},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if got := Eligible(team, tt.repo); got != tt.want {
				t.Errorf("Eligible(%+v) = %v, want %v", tt.repo, got, tt.want)
			}
		})
	}
}

type fakeLister struct {
	projects map[string][]bitbucket.Repo
	repos    map[string]bitbucket.Repo // "P/slug"
	errs     map[string]error          // "P" or "P/slug"
}

func (f fakeLister) ListProjectRepos(_ context.Context, project string) ([]bitbucket.Repo, error) {
	if err := f.errs[project]; err != nil {
		return nil, err
	}
	return f.projects[project], nil
}

func (f fakeLister) RepoInfo(_ context.Context, project, repo string) (bitbucket.Repo, error) {
	if err := f.errs[project+"/"+repo]; err != nil {
		return bitbucket.Repo{}, err
	}
	r, ok := f.repos[project+"/"+repo]
	if !ok {
		return bitbucket.Repo{}, &bitbucket.StatusError{Status: 404}
	}
	return r, nil
}

func repo(project, slug string) bitbucket.Repo {
	return bitbucket.Repo{Project: project, Slug: slug}
}

func slugs(repos []bitbucket.Repo) []string {
	out := make([]string, len(repos))
	for i, r := range repos {
		out[i] = r.Project + "/" + r.Slug
	}
	return out
}

func TestInventory(t *testing.T) {
	bb := fakeLister{
		projects: map[string][]bitbucket.Repo{
			"P": {repo("P", "zeta"), repo("P", "Alpha"), repo("P", "a-infra"),
				{Project: "P", Slug: "old", Archived: true}, repo("P", "beta")},
		},
		repos: map[string]bitbucket.Repo{
			"P/beta":    repo("P", "beta"),
			"A/x-infra": repo("A", "x-infra"),
			"A/one":     repo("A", "one"),
		},
		errs: map[string]error{"GONE": &bitbucket.StatusError{Status: 404}},
	}
	team := testTeam(
		config.ProjectScope{Key: "P"},
		config.ProjectScope{Key: "P", Repos: []string{"beta"}}, // duplicate of the project claim
		config.ProjectScope{Key: "A", Repos: []string{"one", "x-infra", "missing"}},
		config.ProjectScope{Key: "GONE"},
	)
	repos, gone, err := Inventory(context.Background(), bb, team)
	if err != nil {
		t.Fatal(err)
	}
	want := []string{"A/one", "A/x-infra", "P/Alpha", "P/beta", "P/zeta"}
	if got := slugs(repos); !slices.Equal(got, want) {
		t.Errorf("repos = %v, want %v", got, want)
	}
	if want := []string{"A/missing", "GONE"}; !slices.Equal(gone, want) {
		t.Errorf("gone = %v, want %v", gone, want)
	}
}

// A repo claim the bot may not read is passed over like a gone one: the
// rest of the team's repos are still scanned.
func TestInventory_unreadableRepoClaim(t *testing.T) {
	for _, code := range []int{401, 403} {
		bb := fakeLister{
			repos: map[string]bitbucket.Repo{"A/x": repo("A", "x"), "A/y": repo("A", "y")},
			errs:  map[string]error{"A/locked": &bitbucket.StatusError{Status: code}},
		}
		team := testTeam(config.ProjectScope{Key: "A", Repos: []string{"x", "locked", "y"}})
		repos, gone, err := Inventory(context.Background(), bb, team)
		if err != nil {
			t.Fatalf("%d: %v", code, err)
		}
		if got := slugs(repos); !slices.Equal(got, []string{"A/x", "A/y"}) {
			t.Errorf("%d: repos = %v", code, got)
		}
		if !slices.Equal(gone, []string{"A/locked"}) {
			t.Errorf("%d: gone = %v", code, gone)
		}
	}

	// A refused project listing still aborts.
	refused := &bitbucket.StatusError{Status: 403}
	bb := fakeLister{errs: map[string]error{"P": refused}}
	if _, _, err := Inventory(context.Background(), bb, testTeam(config.ProjectScope{Key: "P"})); !errors.Is(err, refused) {
		t.Errorf("project listing 403: err = %v, want it", err)
	}
}

func TestInventory_errorAborts(t *testing.T) {
	boom := &bitbucket.StatusError{Status: 500}
	for _, tt := range []struct {
		name  string
		claim config.ProjectScope
		key   string
	}{
		{"project claim", config.ProjectScope{Key: "P"}, "P"},
		{"repo claim", config.ProjectScope{Key: "P", Repos: []string{"r"}}, "P/r"},
	} {
		t.Run(tt.name, func(t *testing.T) {
			bb := fakeLister{errs: map[string]error{tt.key: boom}}
			team := testTeam(config.ProjectScope{Key: "A", Repos: []string{"x"}}, tt.claim)
			bb.repos = map[string]bitbucket.Repo{"A/x": repo("A", "x")}
			repos, gone, err := Inventory(context.Background(), bb, team)
			if !errors.Is(err, boom) {
				t.Fatalf("err = %v, want %v", err, boom)
			}
			if repos != nil || gone != nil {
				t.Errorf("got repos %v gone %v on error, want none", repos, gone)
			}
		})
	}
}

func TestNext(t *testing.T) {
	t0 := time.Date(2026, 12, 1, 0, 0, 0, 0, time.UTC)
	a, b, c := repo("P", "a"), repo("P", "b"), repo("Q", "a")
	k := func(r bitbucket.Repo) store.PRKey { return store.RepoKey(r.Project, r.Slug) }
	tests := []struct {
		name   string
		repos  []bitbucket.Repo
		last   map[store.PRKey]time.Time
		skip   map[store.PRKey]bool
		want   string
		wantOK bool
	}{
		{"empty", nil, nil, nil, "", false},
		{"never scanned first", []bitbucket.Repo{a, b, c},
			map[store.PRKey]time.Time{k(a): t0, k(c): t0.Add(-time.Hour)}, nil, "P/b", true},
		{"oldest first", []bitbucket.Repo{a, b, c},
			map[store.PRKey]time.Time{k(a): t0, k(b): t0.Add(time.Hour), k(c): t0.Add(-time.Hour)}, nil, "Q/a", true},
		{"tie by project then slug", []bitbucket.Repo{c, b, a},
			map[store.PRKey]time.Time{k(a): t0, k(b): t0, k(c): t0}, nil, "P/a", true},
		{"never scanned tie", []bitbucket.Repo{c, b, a}, nil, nil, "P/a", true},
		{"skip", []bitbucket.Repo{a, b, c}, nil, map[store.PRKey]bool{k(a): true}, "P/b", true},
		{"all skipped", []bitbucket.Repo{a}, nil, map[store.PRKey]bool{k(a): true}, "", false},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got, ok := Next(tt.repos, tt.last, tt.skip)
			if ok != tt.wantOK {
				t.Fatalf("ok = %v, want %v", ok, tt.wantOK)
			}
			if ok && got.Project+"/"+got.Slug != tt.want {
				t.Errorf("Next = %s/%s, want %s", got.Project, got.Slug, tt.want)
			}
		})
	}
}
