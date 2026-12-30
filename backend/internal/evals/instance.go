package evals

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"strings"
	"time"

	"github.com/trick77/noergler/internal/inference"
	"github.com/trick77/noergler/internal/prompts"
)

// InstanceRun is a series run made on a running instance, with a client built
// as a team's reviews build theirs: their model, level and gateway, which no
// run made elsewhere can score.
type InstanceRun struct {
	Client        Reviewer
	Model, Effort string
	Version       string
	// Only limits the run to named cases, comma-separated.
	Only string
	// Tools offers the read tools, as production does on a model that has them.
	Tools      bool
	MaxCalls   int
	MaxNanoUSD int64
	Count      inference.CountFunc
	Out        io.Writer
	// Taken names the runs already kept; Keep keeps a new one, false when
	// the name went in the meantime.
	Taken func(ctx context.Context) ([]string, error)
	Keep  func(ctx context.Context, name string, report []byte) (bool, error)
}

// Do runs the corpus and keeps the report. regressed is a red run, which is
// kept like a green one. err alone is a run that could not happen, got no
// answer, or was stopped by a limit, its timeout or a signal: nothing is kept
// then. Only a run with some cases unanswered is kept beside its err.
func (r InstanceRun) Do(ctx context.Context) (regressed bool, err error) {
	cases, err := LoadCorpus()
	if err != nil {
		return false, fmt.Errorf("load corpus: %w", err)
	}
	if cases, err = SelectCases(cases, r.Only); err != nil {
		return false, err
	}
	offered := 0
	if r.Tools {
		cases, offered = WithTools(cases, r.Count)
	}
	// Before the first paid call: a database that cannot be read cannot
	// keep the run either.
	kept, err := r.Taken(ctx)
	if err != nil {
		return false, fmt.Errorf("read the kept runs: %w", err)
	}
	effort := EffortSent(r.Client, r.Effort)
	_, _ = fmt.Fprintf(r.Out, "model %s, effort %s, %d case(s), tools on for %d\n\n", r.Model, effort, len(cases), offered)

	started := time.Now()
	client := &Limited{Reviewer: r.Client, MaxCalls: r.MaxCalls, MaxNanoUSD: r.MaxNanoUSD}
	score := Run(ctx, client, prompts.Review, cases, r.Count)
	score.Route, score.Tools = "gateway", offered > 0
	score.RunInfo = RunInfo{
		Model: r.Model, Effort: effort, Version: r.Version,
		Corpus: CorpusVersion(), Prompt: PromptVersion(prompts.Review),
		Partial: strings.TrimSpace(r.Only) != "",
		Seconds: time.Since(started).Round(time.Second).Seconds(),
	}
	score.Report(r.Out)
	if err := client.Err(); err != nil {
		return false, fmt.Errorf("nothing kept: %w", err)
	}
	switch err := ctx.Err(); {
	case errors.Is(err, context.DeadlineExceeded):
		return false, errors.New("nothing kept: the run's -timeout is over")
	case err != nil:
		return false, errors.New("nothing kept: interrupted")
	}
	// A refused key or no gateway: a report without one figure.
	if t := score.Tally(); t.Incomplete == t.Cases {
		return false, errors.New("nothing kept: no case got an answer")
	}
	name, err := r.keep(ctx, started, score, kept)
	if err != nil {
		return false, err
	}
	_, _ = fmt.Fprintf(r.Out, "\nkept as %s after %d gateway call(s), shown on the Evals page\n", name, client.Calls())
	if err := score.ErrIncomplete(); err != nil {
		return false, err
	}
	err = score.ErrRegressed()
	return err != nil, err
}

// keep stores the run under the day's next free name, over the runs the
// release ships with and those kept here.
func (r InstanceRun) keep(ctx context.Context, started time.Time, score Score, kept []string) (string, error) {
	report, err := json.MarshalIndent(score, "", " ")
	if err != nil {
		return "", err
	}
	report = append(report, '\n')
	taken := map[string]bool{}
	for _, name := range kept {
		taken[name] = true
	}
	// Unreadable shipped runs cost a clean name, never the paid run.
	if shipped, err := ShippedRuns(); err == nil {
		for _, s := range shipped {
			taken[s.ID+".json"] = true
		}
	}
	// A run that got this far is paid for: a signal now must not lose it.
	ctx, cancel := context.WithTimeout(context.WithoutCancel(ctx), 30*time.Second)
	defer cancel()
	for {
		name := NextRunName(started, score.Model, score.Effort, func(n string) bool { return taken[n] })
		ok, err := r.Keep(ctx, name, report)
		if err != nil {
			return "", fmt.Errorf("keep the run: %w", err)
		}
		if ok {
			return name, nil
		}
		taken[name] = true
	}
}
