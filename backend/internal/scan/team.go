package scan

import (
	"context"

	"github.com/trick77/noergler/internal/config"
	"github.com/trick77/noergler/internal/teams"
)

// Registry is what the scan reads of the team registry.
type Registry interface {
	Lookup(slug string) (rt *teams.Runtime, reason string, ok bool)
	Status() (enabled, disabled []string)
}

// RuntimeTeam is an enabled team's runtime as the runner and the
// scheduler see it.
type RuntimeTeam struct{ rt *teams.Runtime }

// Config is the team's current settings snapshot.
func (t RuntimeTeam) Config() *config.Team { return t.rt.Team() }

// Bitbucket is the team's live scan client; nil before its accounts started.
func (t RuntimeTeam) Bitbucket() teams.ScanBitbucket { return t.rt.ScanBitbucket() }

// LLM is the team's gateway client: a nil interface, never a nil pointer
// in one, when the team has none (Ready would panic on it).
func (t RuntimeTeam) LLM() LLM {
	if t.rt.LLM == nil {
		return nil
	}
	return t.rt.LLM
}

// BitbucketBlocked reports whether the team's own Bitbucket account cannot
// be worked with (it may recheck a rejected token against Bitbucket,
// rate-limited there): the pick asks it on the worker.
func (t RuntimeTeam) BitbucketBlocked(ctx context.Context) bool {
	_, blocked := t.rt.BitbucketBlocked(ctx)
	return blocked
}

// lookup resolves an enabled team; false for an unknown or disabled one
// (a team disabled at boot has no runtime).
func lookup(reg Registry, slug string) (RuntimeTeam, bool) {
	rt, _, ok := reg.Lookup(slug)
	if !ok || rt == nil {
		return RuntimeTeam{}, false
	}
	return RuntimeTeam{rt: rt}, true
}

// RunnerTeams is Options.Teams over the registry.
func RunnerTeams(reg Registry) func(string) (Team, bool) {
	return func(slug string) (Team, bool) {
		t, ok := lookup(reg, slug)
		if !ok {
			return nil, false
		}
		return t, true
	}
}

// SchedulerTeams is SchedulerOptions.Runtime over the registry.
func SchedulerTeams(reg Registry) func(string) (SchedTeam, bool) {
	return func(slug string) (SchedTeam, bool) {
		t, ok := lookup(reg, slug)
		if !ok {
			return nil, false
		}
		return t, true
	}
}

// EnabledTeams is SchedulerOptions.Teams over the registry.
func EnabledTeams(reg Registry) func() []string {
	return func() []string {
		enabled, _ := reg.Status()
		return enabled
	}
}
