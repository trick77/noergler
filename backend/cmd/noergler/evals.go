package main

import (
	"context"
	"errors"
	"flag"
	"fmt"
	"log/slog"
	"math"
	"os"
	"slices"
	"strings"
	"time"

	"github.com/trick77/ship/kit/run"
	"github.com/trick77/ship/kit/version"

	"github.com/trick77/noergler/internal/config"
	"github.com/trick77/noergler/internal/evals"
	"github.com/trick77/noergler/internal/store"
	"github.com/trick77/noergler/internal/teams"
	"github.com/trick77/noergler/internal/tokens"
)

// evalsCommand scores the review prompt on a team's own model and keeps the
// run for the dashboard. The operator types it into a running container
// (`exec`); nothing else starts it. It talks to the gateway and the database
// alone: no Bitbucket, no claims, no review rows, so its cost is in no
// team's figures.
//
// The exit code is cmd/evals': 0 as expected, 1 a red run (kept), 2 a run
// that could not happen or was stopped (nothing kept), or that has cases
// without an answer (kept).
func evalsCommand(args []string) int {
	fs := flag.NewFlagSet("noergler evals", flag.ContinueOnError)
	team := fs.String("team", "", "slug of the team whose model, level and key the run uses (required)")
	only := fs.String("cases", "", "comma-separated case names; unset runs the whole corpus")
	maxCalls := fs.Int("max-calls", 300, "stop after this many gateway calls, keeping nothing (0: no limit)")
	maxUSD := fs.Float64("max-usd", 0, "stop at this cost, keeping nothing; refused on a model the gateway does not price (0: no limit)")
	timeout := fs.Duration("timeout", 90*time.Minute, "whole-run timeout")
	if err := fs.Parse(args); err != nil {
		if errors.Is(err, flag.ErrHelp) {
			return 0
		}
		return 2
	}
	if *team == "" || fs.NArg() > 0 || *maxCalls < 0 || *maxUSD < 0 || math.IsNaN(*maxUSD) || *maxUSD > 1000 || *timeout <= 0 {
		fmt.Fprintln(os.Stderr, "noergler evals: -team is required, limits are positive, -max-usd at most 1000")
		fs.Usage()
		return 2
	}
	red := false
	err := withLog(func(log *slog.Logger) error {
		var err error
		red, err = runEvals(log, *team, evals.InstanceRun{
			Only: *only, MaxCalls: *maxCalls, MaxNanoUSD: int64(math.Round(*maxUSD * 1e9)),
			Version: version.Version, Out: os.Stdout,
		}, *timeout)
		return err
	})
	switch {
	case red:
		fmt.Fprintln(os.Stderr, "noergler evals: "+err.Error())
		return 1
	case err != nil:
		fmt.Fprintln(os.Stderr, "noergler evals: "+err.Error())
		return 2
	}
	return 0
}

func runEvals(log *slog.Logger, slug string, r evals.InstanceRun, timeout time.Duration) (bool, error) {
	app, err := config.Load(config.OSLookup)
	if err != nil {
		return false, err
	}
	team := app.Teams[slug]
	if team == nil {
		slices.Sort(app.Order)
		return false, fmt.Errorf("no enabled team %q in teams.yaml, there are: %s", slug, strings.Join(app.Order, ", "))
	}
	ctx, stop := run.Context(context.Background())
	defer stop()
	ctx, cancel := context.WithTimeout(ctx, timeout)
	defer cancel()

	db, err := store.Open(ctx, app.Database.URL, log)
	if err != nil {
		return false, fmt.Errorf("database: %w", err)
	}
	defer db.Close()
	if err := db.SchemaCurrent(ctx); err != nil {
		return false, fmt.Errorf("database: %w", err)
	}
	counter, err := tokens.New()
	if err != nil {
		return false, fmt.Errorf("tokenizer: %w", err)
	}
	llm, err := teams.NewLLM(ctx, app, team, log, nil)
	if err != nil {
		return false, fmt.Errorf("model: %w", err)
	}
	if r.MaxNanoUSD > 0 && !llm.PingCost().Priced() {
		return false, fmt.Errorf("-max-usd: the gateway does not price %s", llm.Label())
	}

	r.Client, r.Model, r.Effort, r.Tools, r.Count = llm, team.LLM.Model, team.LLM.ReasoningEffort, llm.Tools(), counter.Count
	r.Taken = func(ctx context.Context) ([]string, error) {
		kept, err := db.EvalRuns(ctx)
		names := make([]string, len(kept))
		for i, k := range kept {
			names[i] = k.Name
		}
		return names, err
	}
	r.Keep = db.InsertEvalRun
	log.Info("eval run started", "team", slug, "model", llm.Label())
	red, err := r.Do(ctx)
	log.Info("eval run ended", "team", slug, "model", llm.Label(), "regressed", red)
	return red, err
}
