package config

import (
	"bytes"
	"log/slog"
	"strings"
	"testing"

	"github.com/trick77/ship/kit/logging"
)

func TestDump_MasksSecretsAndKeepsTheSectionHeaders(t *testing.T) {
	e := newEnv(t)
	e.teams(twoTeams)
	e.payments()
	e.set("BITBUCKET_TOKEN", "secret-bb-token", "JIRA_TOKEN", "secret-jira-token",
		"DATABASE_URL", "postgresql://noergler:secret-db-password@localhost/noergler",
		"TEAM_PLATFORM_WEBHOOK_SECRET", "secret-webhook", "TEAM_PLATFORM_OPENAI_API_KEY", "secret-api-key",
		"TEAM_PAYMENTS_RIPTIDE_TOKEN", "secret-riptide-token", "REVIEW_AUTO_REVIEW_AUTHORS", "alice,bob", "SERVER_PORT", "9090",
		"NOERGLER_SECRETS_KEY", strings.Repeat("5e", 32))
	app := e.mustLoad()
	app.Disabled["broken"] = "TEAM_BROKEN_OPENAI_API_KEY is not set"

	var buf bytes.Buffer
	Dump(app, slog.New(logging.NewSplunkHandler(&buf, slog.LevelInfo, "noergler", "test")))
	text := buf.String()

	for _, secret := range []string{"secret-bb-token", "secret-webhook", "secret-api-key", "secret-jira-token",
		"secret-riptide-token", "secret-db-password", "pay-secret", "pay-key", "pay-riptide", "pay-almanach", strings.Repeat("5e", 32)} {
		if strings.Contains(text, secret) {
			t.Errorf("secret %q in the dump", secret)
		}
	}
	for _, want := range []string{
		"[config.bitbucket]", "[config.llm]", "[config.review]", "[config.jira]", "[config.server]", "[config.database]", "[config.secrets]",
		"[config.queue]", "[config.teams.platform]", "[config.teams.platform.llm]", "[config.teams.platform.riptide] disabled",
		"[config.teams.payments.riptide]", "https://bb.example.com", "gpt-5.5", "['alice', 'bob']", "9090",
		"[config.teams.platform.almanach] disabled", "[config.teams.payments.almanach]", "https://almanach.example.com",
		"[config.almanach]", "projects = ['PLAT']", "projects = ['PAY/{billing,ledger}']",
		"[config.teams.broken] DISABLED: TEAM_BROKEN_OPENAI_API_KEY is not set",
		"  api_key = ***", "  token = ***", "  url = ***", "  webhook_secret = ***",
	} {
		if !strings.Contains(text, want) {
			t.Errorf("missing %q", want)
		}
	}
	if !strings.Contains(text, `"log_level":"error"`) {
		t.Error("a disabled team is an error line")
	}
}

// A bare 0 or blank reads as "none" where it means something else. The dump
// runs before any team starts, so these lines are all the operator sees
// until inference logs the resolved values: the context window comes from
// the gateway, an unset level is the model's balanced one, and the diff cap
// (which used to mean "refuse every diff" at 0) is unlimited.
func TestDump_UnsetValuesSayWhatTheyMean(t *testing.T) {
	e := newEnv(t)
	e.teams(twoTeams)
	e.payments()
	var buf bytes.Buffer
	Dump(e.mustLoad(), slog.New(logging.NewSplunkHandler(&buf, slog.LevelInfo, "noergler", "test")))
	text := buf.String()

	for _, want := range []string{"context_window = from gateway", "reasoning_effort = model balanced",
		"max_diff_bytes = unlimited", "max_file_bytes = 1048576"} {
		if !strings.Contains(text, want) {
			t.Errorf("missing %q", want)
		}
	}
	for _, bare := range []string{"context_window = 0", "max_diff_bytes = 0"} {
		if strings.Contains(text, bare) {
			t.Errorf("%q reads as no window / a cap of zero bytes", bare)
		}
	}
}

// The dump format keeps a float's decimal point. Go's default verb drops it,
// so max_pr_cost_usd printed as 5 and any search expecting a decimal missed.
func TestRender_FloatsKeepTheDecimalPoint(t *testing.T) {
	for in, want := range map[float64]string{5.0: "5.0", 2.25: "2.25"} {
		if got := render(in); got != want {
			t.Errorf("render(%v) = %q, want %q", in, got, want)
		}
	}
}
