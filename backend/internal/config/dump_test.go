package config

import (
	"bytes"
	"encoding/json"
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
	Dump(app, slog.New(logging.NewECSHandler(&buf, slog.LevelInfo, "noergler", "test", nil)))
	text := buf.String()
	lines := sectionLines(t, text)

	for _, secret := range []string{"secret-bb-token", "secret-webhook", "secret-api-key", "secret-jira-token",
		"secret-riptide-token", "secret-db-password", "pay-secret", "pay-key", "pay-riptide", "pay-almanach", strings.Repeat("5e", 32)} {
		if strings.Contains(text, secret) {
			t.Errorf("secret %q in the dump", secret)
		}
	}
	const on, off = "effective config", "config section disabled"
	for _, want := range []struct{ section, message, key, value string }{
		{"config.bitbucket", on, "config_base_url", "https://bb.example.com"},
		{"config.bitbucket", on, "config_token", "***"},
		{"config.llm", on, "config_model", "gpt-5.5"},
		{"config.review", on, "config_auto_review_authors", "['alice', 'bob']"},
		{"config.jira", on, "config_token", "***"},
		{"config.server", on, "config_port", "9090"},
		{"config.database", on, "config_url", "***"},
		{"config.secrets", on, "config_key", "***"},
		{"config.queue", on, "", ""},
		{"config.almanach", on, "", ""},
		{"config.teams.platform", on, "config_projects", "['PLAT']"},
		{"config.teams.platform", on, "config_webhook_secret", "***"},
		{"config.teams.platform", on, "team", "platform"},
		{"config.teams.platform.llm", on, "config_api_key", "***"},
		{"config.teams.platform.riptide", off, "team", "platform"},
		{"config.teams.platform.almanach", off, "team", "platform"},
		{"config.teams.payments", on, "config_projects", "['PAY/{billing,ledger}']"},
		{"config.teams.payments.riptide", on, "config_token", "***"},
		{"config.teams.payments.almanach", on, "config_url", "https://almanach.example.com"},
		{"config.teams.broken", "team config DISABLED", "reason", "TEAM_BROKEN_OPENAI_API_KEY is not set"},
	} {
		l, ok := lines[want.section]
		if !ok || l.Message != want.message || (want.key != "" && l.Labels[want.key] != want.value) {
			t.Errorf("section %s = %+v, want %q with %s=%s", want.section, l, want.message, want.key, want.value)
		}
	}
	if l := lines["config.teams.broken"]; l.Level != "error" || l.Labels["team"] != "broken" {
		t.Errorf("a disabled team is an error line with its team: %+v", l)
	}
}

type dumpLine struct {
	Level   string            `json:"log.level"`
	Message string            `json:"message"`
	Labels  map[string]string `json:"labels"`
}

// sectionLines are the dump's lines by section.
func sectionLines(t *testing.T, text string) map[string]dumpLine {
	t.Helper()
	out := map[string]dumpLine{}
	for _, raw := range strings.Split(strings.TrimSpace(text), "\n") {
		var l dumpLine
		if err := json.Unmarshal([]byte(raw), &l); err != nil {
			t.Fatalf("not a JSON line with text labels: %v: %s", err, raw)
		}
		out[l.Labels["section"]] = l
	}
	return out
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
	Dump(e.mustLoad(), slog.New(logging.NewECSHandler(&buf, slog.LevelInfo, "noergler", "test", nil)))
	lines := sectionLines(t, buf.String())

	for _, want := range []struct{ section, key, value string }{
		{"config.llm", "config_context_window", "from gateway"},
		{"config.llm", "config_reasoning_effort", "model balanced"},
		{"config.bitbucket", "config_max_diff_bytes", "unlimited"},
		{"config.bitbucket", "config_max_file_bytes", "1048576"},
	} {
		if got := lines[want.section].Labels[want.key]; got != want.value {
			t.Errorf("%s %s = %q, want %q", want.section, want.key, got, want.value)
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
