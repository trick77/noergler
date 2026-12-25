package review

import (
	"context"

	"github.com/trick77/noergler/internal/inference"
	"github.com/trick77/noergler/internal/store"
)

// capRefusal is what the model gets for the reads it asked for at the cap.
const capRefusal = "the PR's cost cap is reached; answer with what you have"

// toolRounds is one tool loop staged across the pool and the worker.
type toolRounds struct {
	key   store.PRKey
	team  string
	prTag string
	loop  inference.Loop
	// lap, when set, is called with stageQueued at the start of each pool
	// stage, stageGateway at its end and stageTools after the worker ran the
	// tools.
	lap func(name string)
	// finish runs on the pool right after the last gateway step (take the
	// result there; a mention makes its fix call there).
	finish func(ctx context.Context)
	// post runs on the worker after finish, on JobFunc's contract.
	post func(ctx context.Context, sched Scheduler) (handedOff bool)
	// abandoned runs on the worker in place of finish and post when the team
	// gave the repo up between two rounds: it records the paid rounds
	// (loop.RoundCosts) and posts nothing. On JobFunc's contract.
	abandoned func(ctx context.Context, sched Scheduler) (handedOff bool)
}

// stageToolRounds stages the loop's next gateway step (and the ones after it
// while no round needs the worker), and from its worker side the tools that
// step asked for and the step after, until the loop is done. The caller
// reports handedOff, as after any Stage.
//
// ctx is the review's or mention's own. The queue hands it back to both
// sides, so every round logs and counts HTTP calls under it.
func (r *Reviewer) stageToolRounds(ctx context.Context, sched Scheduler, tr toolRounds) {
	done, givenUp := false, false
	sched.StageThen(ctx, tr.key, tr.team, func(ctx context.Context) {
		tr.lapped(stageQueued)
		// A round that needs no Bitbucket is settled here, on the same pool
		// slot, under the same checks as one that goes to the worker.
		for {
			done = tr.loop.Step(ctx)
			if done || tr.loop.NeedsWorker() {
				break
			}
			if claimed, _ := r.settleRound(ctx, tr); !claimed {
				givenUp = true
				break
			}
		}
		tr.lapped(stageGateway)
		if done {
			tr.finish(ctx)
		}
	}, func(ctx context.Context, sched Scheduler) bool {
		if done {
			return tr.post(ctx, sched)
		}
		if givenUp {
			return tr.abandoned(ctx, sched)
		}
		claimed, ran := r.settleRound(ctx, tr)
		if !claimed {
			return tr.abandoned(ctx, sched)
		}
		if ran {
			tr.lapped(stageTools)
		}
		r.stageToolRounds(ctx, sched, tr)
		return true
	})
}

// settleRound stands between every two gateway rounds: it re-asks the
// ownership and the cost cap, then runs the round's pending calls, or at the
// cap refuses them (ran false) and makes the next round the final one. Not
// claimed: the repo was given up during the step, nothing is run and no
// further round may be paid for. On the worker when the calls need it.
func (r *Reviewer) settleRound(ctx context.Context, tr toolRounds) (claimed, ran bool) {
	if r.owns != nil && !r.owns(tr.key.Project, tr.key.Repo) {
		r.log.InfoContext(ctx, tr.prTag+": repo no longer claimed by the team, tools not run")
		return false, false
	}
	if r.roundsOverCap(ctx, tr.key, tr.loop.RoundCosts()) {
		r.log.InfoContext(ctx, tr.prTag+": cost cap reached, no further tool round")
		tr.loop.RefusePending(capRefusal)
		tr.loop.NoMoreTools()
		return true, false
	}
	tr.loop.RunPending(ctx)
	return true, true
}

func (tr toolRounds) lapped(name string) {
	if tr.lap != nil {
		tr.lap(name)
	}
}

// roundsOverCap is overCap with the loop's rounds so far on top: they are
// recorded only once the loop ends, so the PR's stored cost lacks them. An
// unpriced round, or a PR cost that is unpriced or unread, counts as nothing.
func (r *Reviewer) roundsOverCap(ctx context.Context, key store.PRKey, rounds []inference.CallCost) bool {
	_, usd, over := r.overCap(ctx, key)
	for _, c := range rounds {
		if c.NanoUSD != nil {
			usd += float64(*c.NanoUSD) / nanoPerUSD
		}
	}
	return over || (r.cfg.MaxPRCostUSD > 0 && usd >= r.cfg.MaxPRCostUSD)
}
