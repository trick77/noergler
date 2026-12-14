package config

import (
	"bytes"
	"log/slog"
	"strings"
	"testing"

	"github.com/trick77/ship/kit/logging"
)

func TestSecurityScan_Defaults(t *testing.T) {
	app := newEnv(t).mustLoad()
	want := SecurityScan{StartHour: 2, StartMinute: 0, MaxCallsPerDay: 3, ChunkTokens: 150000}
	if app.SecurityScan != want {
		t.Errorf("security scan defaults = %+v, want %+v", app.SecurityScan, want)
	}
	// Off per team until the team switches it on through the settings API.
	if app.Review.SecurityScan || app.Teams["platform"].Review.SecurityScan {
		t.Error("security scan is on by default")
	}
}

func TestSecurityScan_Override(t *testing.T) {
	e := newEnv(t)
	e.set("SECURITY_SCAN_START", "23:59", "SECURITY_SCAN_MAX_CALLS_PER_DAY", "7", "SECURITY_SCAN_CHUNK_TOKENS", "90000")
	app := e.mustLoad()
	want := SecurityScan{StartHour: 23, StartMinute: 59, MaxCallsPerDay: 7, ChunkTokens: 90000}
	if app.SecurityScan != want {
		t.Errorf("security scan = %+v, want %+v", app.SecurityScan, want)
	}
	e.set("SECURITY_SCAN_START", "00:00")
	if app := e.mustLoad(); app.SecurityScan.StartHour != 0 || app.SecurityScan.StartMinute != 0 {
		t.Errorf("00:00 = %+v", app.SecurityScan)
	}
}

func TestSecurityScan_InvalidAbortsBoot(t *testing.T) {
	for _, c := range []struct{ name, value string }{
		{"SECURITY_SCAN_START", "2:00"},
		{"SECURITY_SCAN_START", "24:00"},
		{"SECURITY_SCAN_START", "02:60"},
		{"SECURITY_SCAN_START", "abc"},
		{"SECURITY_SCAN_START", ""},
		{"SECURITY_SCAN_START", "  "},
		{"SECURITY_SCAN_START", "02:00:00"},
		{"SECURITY_SCAN_START", "0200"},
		{"SECURITY_SCAN_MAX_CALLS_PER_DAY", "0"},
		{"SECURITY_SCAN_MAX_CALLS_PER_DAY", "-1"},
		{"SECURITY_SCAN_MAX_CALLS_PER_DAY", "x"},
		{"SECURITY_SCAN_CHUNK_TOKENS", "-5"},
		{"SECURITY_SCAN_CHUNK_TOKENS", "0"},
	} {
		e := newEnv(t)
		e.set(c.name, c.value)
		if _, err := e.load(); err == nil || !strings.Contains(err.Error(), c.name) {
			t.Errorf("%s=%q: err = %v, want one naming the variable", c.name, c.value, err)
		}
	}
}

// The switch is the settings API's: teams.yaml has no key for it, so a
// review block that tries disables the team, and the team stays off.
func TestSecurityScan_NotATeamsYAMLKey(t *testing.T) {
	e := newEnv(t)
	e.teams(minimalTeams + `    review:
      security_scan: true
`)
	app := e.mustLoad()
	if _, ok := app.Teams["platform"]; ok {
		t.Fatalf("teams.yaml set security_scan: %+v", app.Teams["platform"].Review)
	}
	if !strings.Contains(app.Disabled["platform"], "security_scan") {
		t.Errorf("disable reason = %q, want it to name security_scan", app.Disabled["platform"])
	}
}

func TestDump_SecurityScanSection(t *testing.T) {
	e := newEnv(t)
	e.set("SECURITY_SCAN_START", "03:05", "SECURITY_SCAN_MAX_CALLS_PER_DAY", "4", "SECURITY_SCAN_CHUNK_TOKENS", "120000")
	app := e.mustLoad()
	var buf bytes.Buffer
	Dump(app, slog.New(logging.NewSplunkHandler(&buf, slog.LevelInfo, "noergler", "test")))
	text := buf.String()
	for _, want := range []string{"[config.security_scan]", "start = 03:05", "max_calls_per_day = 4", "chunk_tokens = 120000"} {
		if !strings.Contains(text, want) {
			t.Errorf("dump misses %q", want)
		}
	}
}
