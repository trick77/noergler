package main

import (
	"context"
	"errors"
	"flag"
	"fmt"
	"io"
	"log/slog"
	"math"
	"os"
	"os/signal"
	"slices"
	"strings"
	"syscall"
	"time"

	"github.com/trick77/ship/kit/run"
	"github.com/trick77/ship/kit/version"

	"github.com/trick77/noergler/internal/config"
	"github.com/trick77/noergler/internal/evals"
	"github.com/trick77/noergler/internal/store"
	"github.com/trick77/noergler/internal/teams"
	"github.com/trick77/noergler/internal/tokens"
)

// evalsCommand scores the review prompt on a team's model and level and keeps
// the run for the dashboard. The operator types it into a running container
// (`exec`); nothing else starts it. It talks to the gateway and the database
// alone: no Bitbucket, no claims, no review rows, so its cost is in no
// team's figures.
//
// The gateway key is the run's own, read from stdin, with no fallback to the
// team's: a run must not spend a team's budget or quota (user, 2026-12-30).
// Not a flag, which the process list and a shell history show, nor a
// variable, which the image has no shell to set for one command.
//
// The exit code says whether the run worked, not how the model scored: 0 a
// complete run, red ones included (kept), 2 a run that could not happen or was
// stopped (nothing kept), or that has cases without an answer (kept). Never 1,
// unlike cmd/evals: exec reports that as a failed command, and a paid, kept
// run read as a crash (user, 2027-01-01).
func evalsCommand(args []string) int {
	fs := flag.NewFlagSet("noergler evals", flag.ContinueOnError)
	team := fs.String("team", "", "slug of the team whose settings the run uses, never its key (required)")
	model := fs.String("model", "", "llmwire profile id to score instead of the team's model")
	effort := fs.String("effort", "", "reasoning level (unset: the team's, with another -model the instance's, else that model's balanced one)")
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
	key, err := readKey(os.Stdin)
	if err != nil {
		fmt.Fprintln(os.Stderr, "noergler evals: "+err.Error())
		return 2
	}
	// The session may drop during the run: a write to its closed pipe must
	// fail, not end the process and lose a paid run.
	signal.Ignore(syscall.SIGPIPE)
	red := false
	err = withLog(func(log *slog.Logger) error {
		var err error
		red, err = runEvals(log, *team, evalLLM{Key: key, Model: *model, Effort: *effort}, evals.InstanceRun{
			Only: *only, MaxCalls: *maxCalls, MaxNanoUSD: int64(math.Round(*maxUSD * 1e9)),
			Version: version.Version, Out: os.Stdout,
		}, *timeout)
		return err
	})
	return evalsExit(os.Stdout, os.Stderr, red, err)
}

// evalsExit prints the run's last line and returns its exit code. On a red run
// err is what the model got wrong, not a failure.
func evalsExit(out, errOut io.Writer, red bool, err error) int {
	switch {
	case red:
		_, _ = fmt.Fprintln(out, "noergler evals: done, run kept; "+strings.ReplaceAll(err.Error(), "\n", "; "))
	case err != nil:
		_, _ = fmt.Fprintln(errOut, "noergler evals: "+err.Error())
		return 2
	default:
		_, _ = fmt.Fprintln(out, "noergler evals: done, run kept; nothing missed")
	}
	return 0
}

// readKey reads the run's gateway key, one line. A terminal is refused: it
// would show the key as it is typed.
func readKey(in *os.File) (string, error) {
	const usage = "pipe the gateway key for this run in on stdin (exec -i, no -t, < keyfile)"
	if st, err := in.Stat(); err == nil && st.Mode()&os.ModeCharDevice != 0 {
		return "", errors.New(usage)
	}
	raw, err := io.ReadAll(io.LimitReader(in, 16<<10))
	if err != nil {
		return "", fmt.Errorf("read the key from stdin: %w", err)
	}
	key := strings.TrimSpace(string(raw))
	if key == "" {
		return "", errors.New("no key: " + usage)
	}
	if strings.ContainsFunc(key, func(r rune) bool { return r <= ' ' || r > '~' }) {
		return "", errors.New("stdin holds more than a key: want one line without spaces")
	}
	return key, nil
}

// evalLLM is what a run brings itself. Empty Model and Effort are the team's.
type evalLLM struct{ Key, Model, Effort string }

// over lays the run's choices over the team's. Another model takes
// the instance's level and context window, as for a team that names only a
// model: the team's own were set for the team's model.
func (e evalLLM) over(l, instance config.LLM) config.LLM {
	l.APIKey = e.Key
	if m := strings.TrimSpace(e.Model); m != "" && m != l.Model {
		l.Model, l.ReasoningEffort, l.ContextWindow = m, instance.ReasoningEffort, instance.ContextWindow
	}
	if v := strings.ToLower(strings.TrimSpace(e.Effort)); v != "" {
		l.ReasoningEffort = v
	}
	return l
}

func runEvals(log *slog.Logger, slug string, choice evalLLM, r evals.InstanceRun, timeout time.Duration) (bool, error) {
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
	// A copy with the run's key: the client never sees the team's.
	own := *team
	own.LLM = choice.over(team.LLM, app.LLM)
	llm, err := teams.NewLLM(ctx, app, &own, log, nil, true)
	if err != nil && own.LLM.Model != team.LLM.Model {
		// llmwire asks for a vendor key when the gateway has no such model.
		return false, fmt.Errorf("-model %s (the gateway serves what LLMWIRE_LITELLM_MODELS lists): %w", own.LLM.Model, err)
	}
	if err != nil {
		return false, fmt.Errorf("model: %w", err)
	}
	if r.MaxNanoUSD > 0 && !llm.PingCost().Priced() {
		return false, fmt.Errorf("-max-usd: the gateway does not price %s", llm.Label())
	}

	r.Client, r.Model, r.Effort, r.Tools, r.Count = llm, own.LLM.Model, own.LLM.ReasoningEffort, team.Review.ContextTools && llm.Tools(), counter.Count
	r.Vision = llm.Vision()
	r.Trial = own.LLM.Model != team.LLM.Model || own.LLM.ReasoningEffort != team.LLM.ReasoningEffort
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
