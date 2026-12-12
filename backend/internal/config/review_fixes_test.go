package config

import (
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
		"REVIEW_IGNORE_AUTHOR_GLOBS", " ", "OPENAI_REASONING_EFFORT", "  ")
	app = e.mustLoad()
	if app.Review.OptOutBranchKeyword != "" || len(app.Review.ExcludeRepos) != 0 ||
		len(app.Jira.AcceptanceCriteriaPrefixes) != 0 || app.IgnoreAuthorGlobs == nil || len(app.IgnoreAuthorGlobs) != 0 ||
		app.LLM.ReasoningEffort != "" {
		t.Errorf("blank = %q %v %v %#v %q", app.Review.OptOutBranchKeyword, app.Review.ExcludeRepos,
			app.Jira.AcceptanceCriteriaPrefixes, app.IgnoreAuthorGlobs, app.LLM.ReasoningEffort)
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
