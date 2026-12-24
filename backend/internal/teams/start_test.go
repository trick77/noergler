package teams

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"log/slog"
	"strings"
	"testing"

	"github.com/trick77/noergler/internal/config"
	"github.com/trick77/noergler/internal/inference"
	"github.com/trick77/noergler/internal/store"
	"github.com/trick77/ship/kit/logging"
)

// bufLogger captures the alerted startup lines so their exact shape can be
// asserted; the alerts match on message and labels.
func bufLogger() (*slog.Logger, *bytes.Buffer) {
	var buf bytes.Buffer
	return slog.New(logging.NewECSHandler(&buf, slog.LevelDebug, "noergler", "test", nil)), &buf
}

// logLabels are the labels of every line in buf with this message.
func logLabels(t *testing.T, buf *bytes.Buffer, message string) []map[string]any {
	t.Helper()
	var out []map[string]any
	for _, raw := range strings.Split(strings.TrimSpace(buf.String()), "\n") {
		var l struct {
			Message string         `json:"message"`
			Labels  map[string]any `json:"labels"`
		}
		if err := json.Unmarshal([]byte(raw), &l); err != nil {
			t.Fatalf("not a JSON line: %v: %s", err, raw)
		}
		if l.Message == message {
			out = append(out, l.Labels)
		}
	}
	return out
}

// appWith builds a one-team App whose templates resolve and whose LLM would
// fail, so Start stops before touching a gateway unless a test says otherwise.
func appWith(teams map[string]*config.Team, order []string, disabled map[string]string) *config.App {
	if disabled == nil {
		disabled = map[string]string{}
	}
	return &config.App{Teams: teams, Order: order, Disabled: disabled}
}

func reviewCfg() config.Review { return config.Review{} }

// noEnv keeps the developer's environment out of startup: with no model and
// no LLMWIRE_* settings, every team fails its LLM check, the per-team fault
// the Boot tests need.
func noEnv(string) (string, bool) { return "", false }

func emptyStore() *fakeClaimStore {
	return &fakeClaimStore{
		claims:   map[string][]config.ProjectScope{},
		settings: map[string]store.TeamSettings{},
	}
}

// One team's failure never takes the instance down, and never stops the next
// team from starting.
func TestBoot_OneTeamsFaultDisablesThatTeamOnly(t *testing.T) {
	broken := &config.Team{Slug: "broken", Review: reviewCfg()}
	// The second team is disabled for the same reason; what matters is that
	// the loop reaches it at all and that boot returns a registry.
	other := &config.Team{Slug: "other", Review: reviewCfg()}
	log, buf := bufLogger()

	g, err := Boot(context.Background(), appWith(
		map[string]*config.Team{"broken": broken, "other": other},
		[]string{"broken", "other"}, nil,
	), Deps{
		Claims: emptyStore(),
		Log:    log,
		Env:    noEnv,
	})
	if err != nil {
		t.Fatalf("a per-team fault must not abort boot: %v", err)
	}
	_, disabled := g.Status()
	if len(disabled) != 2 {
		t.Errorf("disabled = %v, want both teams", disabled)
	}
	lines := logLabels(t, buf, "team_disabled")
	_, reason, _ := g.Lookup("broken")
	if len(lines) != 2 || lines[0]["team"] != "broken" || lines[1]["team"] != "other" ||
		lines[0]["reason"] != reason || reason == "" {
		t.Errorf("alerted team_disabled lines = %v, want one per team with its reason", lines)
	}
}

// A team whose config failed to resolve is disabled before startup is tried,
// and carries the config layer's reason. It has no Runtime, so its display
// name must come from the config; the dashboard otherwise shows its slug
// beside other teams' names. An unknown team is no team, not a disabled one.
func TestBoot_CarriesConfigDisabledTeams(t *testing.T) {
	log, _ := bufLogger()
	app := appWith(map[string]*config.Team{}, nil, map[string]string{"payments": "unknown key: base_url"})
	app.Names = map[string]string{"payments": "Payments"}
	g, err := Boot(context.Background(), app, Deps{Claims: emptyStore(), Log: log})
	if err != nil {
		t.Fatalf("Boot: %v", err)
	}
	if rt, reason, ok := g.Lookup("payments"); ok || rt != nil || reason != "unknown key: base_url" {
		t.Errorf("Lookup = (%q, %v), want the config reason", reason, ok)
	}
	if _, reason, ok := g.Lookup("nope"); ok || reason != "" {
		t.Errorf("an unknown team must carry no reason: (%q, %v)", reason, ok)
	}
	if got := g.Name("payments"); got != "Payments" {
		t.Errorf("Name(payments) = %q, want Payments", got)
	}
	if got := g.Name("gone"); got != "gone" {
		t.Errorf("Name(gone) = %q, want the slug", got)
	}
}

// A seed conflict disables the team without ever calling Start.
func TestBoot_SeedConflictDisablesBeforeStartup(t *testing.T) {
	db := emptyStore()
	db.addErr = &store.ClaimConflict{Project: "PLAT", OtherTeam: "payments"}
	team := &config.Team{
		Slug:     "platform",
		Projects: []config.ProjectScope{{Key: "PLAT"}},
		Review:   reviewCfg(),
	}
	log, buf := bufLogger()

	// Had Start run, its reason (the LLM check) would replace the seed's.
	g, err := Boot(context.Background(), appWith(
		map[string]*config.Team{"platform": team}, []string{"platform"}, nil,
	), Deps{Claims: db, Log: log, Env: noEnv})
	if err != nil {
		t.Fatalf("Boot: %v", err)
	}
	_, reason, _ := g.Lookup("platform")
	if !strings.Contains(reason, "teams.yaml seed:") {
		t.Errorf("reason = %q, want the seed conflict", reason)
	}
	if lines := logLabels(t, buf, "team_disabled"); len(lines) != 1 || lines[0]["team"] != "platform" || lines[0]["reason"] != reason {
		t.Errorf("alerted team_disabled lines = %v, want platform's with its reason", lines)
	}
}

// The alerted lines keep their rendering: the message is the token alone, the
// lists are labels as ['a', 'b'], because the alert matches on them.
func TestBoot_TeamsReadyLineRendering(t *testing.T) {
	log, buf := bufLogger()
	team := &config.Team{Slug: "platform", Review: reviewCfg()}

	if _, err := Boot(context.Background(), appWith(
		map[string]*config.Team{"platform": team}, []string{"platform"}, nil,
	), Deps{
		Claims: emptyStore(),
		Log:    log,
		Env:    noEnv,
	}); err != nil {
		t.Fatalf("Boot: %v", err)
	}
	if lines := logLabels(t, buf, "teams_ready"); len(lines) != 1 || lines[0]["enabled"] != "[]" || lines[0]["disabled"] != "['platform']" {
		t.Errorf("teams_ready = %v\ngot: %s", lines, buf.String())
	}
	if !strings.Contains(buf.String(), "no team is enabled") {
		t.Error("an all-disabled config must log the no-team error")
	}
}

// A panic in one team's startup is contained, not fatal, at the Boot level:
// the team is disabled and boot goes on. Start binds the team onto the
// logger first, so a handler that panics on WithAttrs panics inside Start
// and nowhere before it.
func TestBoot_PanicInOneTeamIsContained(t *testing.T) {
	log, _ := bufLogger()
	team := &config.Team{Slug: "platform", Review: reviewCfg()}

	g, err := Boot(context.Background(), appWith(
		map[string]*config.Team{"platform": team}, []string{"platform"}, nil,
	), Deps{Claims: emptyStore(), Log: slog.New(panicOnWith{log.Handler()}), Env: noEnv})
	if err != nil {
		t.Fatalf("a panicking team must not abort boot: %v", err)
	}
	if _, reason, _ := g.Lookup("platform"); !strings.Contains(reason, "startup failed: panic:") {
		t.Errorf("reason = %q, want the contained panic", reason)
	}
}

type panicOnWith struct{ slog.Handler }

func (panicOnWith) WithAttrs([]slog.Attr) slog.Handler { panic("boom") }

// A shared-layer fault is not a per-team fault: it aborts boot.
func TestBoot_UnreadableClaimsTableAbortsBoot(t *testing.T) {
	log, _ := bufLogger()
	db := emptyStore()
	db.claimsErr = errors.New("connection refused")

	if _, err := Boot(context.Background(), appWith(nil, nil, nil), Deps{Claims: db, Log: log}); err == nil {
		t.Error("want boot to abort when the claims table is unreadable")
	}
}

// Without a started client the label falls back to the configured values.
func TestModelLabel_FallsBackToConfig(t *testing.T) {
	team := &config.Team{LLM: config.LLM{Model: "m", ReasoningEffort: "lvl"}}
	if got := modelLabel(nil, team); got != "m-lvl" {
		t.Errorf("label = %q, want m-lvl", got)
	}
	if got := modelLabel(&Runtime{}, team); got != "m-lvl" {
		t.Errorf("label = %q, want m-lvl", got)
	}
	// A started client's label wins: it names the level actually sent.
	if got := modelLabel(&Runtime{LLM: &inference.Client{}}, team); got != "" {
		t.Errorf("label = %q, want the client's (empty on a zero client)", got)
	}
}
