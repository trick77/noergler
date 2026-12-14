package config

import (
	"reflect"
	"strings"
	"testing"
)

// Blank is a setting for these: no opt-out keyword, no excluded repos, no AC
// prefixes, no author globs, the model's balanced level. Unset keeps the
// default.
func TestInstance_BlankTurnsOffWhatBlankMeansOff(t *testing.T) {
	e := newEnv(t)
	app := e.mustLoad()
	if app.Review.OptOutBranchKeyword != "noergloff" || len(app.Review.ExcludeRepos) != 1 ||
		len(app.Jira.AcceptanceCriteriaPrefixes) == 0 {
		t.Fatalf("defaults = %q %v %v", app.Review.OptOutBranchKeyword, app.Review.ExcludeRepos,
			app.Jira.AcceptanceCriteriaPrefixes)
	}
	e.set("REVIEW_OPT_OUT_BRANCH_KEYWORD", "", "REVIEW_EXCLUDE_REPOS", " ", "JIRA_ACCEPTANCE_CRITERIA_PREFIXES", "",
		"REVIEW_IGNORE_AUTHOR_GLOBS", " ", "OPENAI_REASONING_EFFORT", "  ", "REVIEW_IGNORE_SOURCE_BRANCH_PREFIXES", " ")
	app = e.mustLoad()
	if app.Review.OptOutBranchKeyword != "" || len(app.Review.ExcludeRepos) != 0 ||
		len(app.Jira.AcceptanceCriteriaPrefixes) != 0 || app.IgnoreAuthorGlobs == nil || len(app.IgnoreAuthorGlobs) != 0 ||
		app.LLM.ReasoningEffort != "" || app.IgnoreSourceBranchPrefixes == nil || len(app.IgnoreSourceBranchPrefixes) != 0 {
		t.Errorf("blank = %q %v %v %#v %q %#v", app.Review.OptOutBranchKeyword, app.Review.ExcludeRepos,
			app.Jira.AcceptanceCriteriaPrefixes, app.IgnoreAuthorGlobs, app.LLM.ReasoningEffort, app.IgnoreSourceBranchPrefixes)
	}
}

// Several prefixes, trimmed, empty entries dropped: an empty prefix would
// match every branch.
func TestInstance_IgnoreSourceBranchPrefixesList(t *testing.T) {
	e := newEnv(t)
	e.set("REVIEW_IGNORE_SOURCE_BRANCH_PREFIXES", " maloney/security-scan- ,, bot/ ,")
	app := e.mustLoad()
	if want := []string{"maloney/security-scan-", "bot/"}; !reflect.DeepEqual(app.IgnoreSourceBranchPrefixes, want) {
		t.Errorf("prefixes = %#v, want %#v", app.IgnoreSourceBranchPrefixes, want)
	}
}

// The webhook matches the short branch name: one leading refs/heads/ is
// stripped, and an entry that is only refs/heads/ is dropped (it would
// match every branch).
func TestInstance_IgnoreSourceBranchPrefixesStripsRefsHeads(t *testing.T) {
	e := newEnv(t)
	app := e.mustLoad()
	if want := []string{"maloney/security-scan-"}; !reflect.DeepEqual(app.IgnoreSourceBranchPrefixes, want) {
		t.Errorf("default = %#v, want %#v", app.IgnoreSourceBranchPrefixes, want)
	}
	e.set("REVIEW_IGNORE_SOURCE_BRANCH_PREFIXES", "refs/heads/maloney/security-scan-, refs/heads/ ,bot/")
	app = e.mustLoad()
	if want := []string{"maloney/security-scan-", "bot/"}; !reflect.DeepEqual(app.IgnoreSourceBranchPrefixes, want) {
		t.Errorf("prefixes = %#v, want %#v", app.IgnoreSourceBranchPrefixes, want)
	}
}

// A glob would boot clean and match nothing: a "*" anywhere fails the load.
func TestInstance_IgnoreSourceBranchPrefixesRejectsGlobs(t *testing.T) {
	for _, v := range []string{"maloney/security-scan-*", "*/scan-", "bot/,ma*ney/"} {
		e := newEnv(t)
		e.set("REVIEW_IGNORE_SOURCE_BRANCH_PREFIXES", v)
		if _, err := e.load(); err == nil || !strings.Contains(err.Error(), "REVIEW_IGNORE_SOURCE_BRANCH_PREFIXES") ||
			!strings.Contains(err.Error(), `no "*"`) {
			t.Errorf("%q: err = %v, want the variable named", v, err)
		}
	}
}

// Instance-only: a team block naming it disables that team, like every
// other unknown key.
func TestTeams_IgnoreSourceBranchPrefixesIsNotATeamKey(t *testing.T) {
	e := newEnv(t)
	e.teams(strings.Replace(twoTeams, "      max_pr_cost_usd: 8.5\n",
		"      max_pr_cost_usd: 8.5\n      ignore_source_branch_prefixes: [\"x/\"]\n", 1))
	e.payments()
	app := e.mustLoad()
	if got := app.Disabled["payments"]; !strings.Contains(got, "ignore_source_branch_prefixes") {
		t.Errorf("disabled = %v, want payments for the key", app.Disabled)
	}
}

func TestTeams_DuplicateKeyDisablesTheTeam(t *testing.T) {
	e := newEnv(t)
	e.teams(strings.Replace(twoTeams, "      max_pr_cost_usd: 8.5\n", "      max_pr_cost_usd: 8.5\n      max_pr_cost_usd: 1\n", 1))
	e.payments()
	app := e.mustLoad()
	if got := app.Disabled["payments"]; !strings.HasPrefix(got, "review.max_pr_cost_usd: Duplicate key") {
		t.Errorf("disabled = %v", app.Disabled)
	}
	e.teams(strings.Replace(twoTeams, "    name: \"Payments\"\n", "    name: \"Payments\"\n    slug: other\n", 1))
	app = e.mustLoad()
	if got := app.Disabled["payments"]; !strings.HasPrefix(got, "slug: Duplicate key") {
		t.Errorf("disabled = %v", app.Disabled)
	}
}
