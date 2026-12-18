package render

import (
	"strconv"

	"github.com/trick77/noergler/internal/lang"
)

// RewriteNotice is the friendly note to the pusher whose push rewrote a PR's
// history (squash, rebase, force push), forcing a full re-review. A comment
// of its own, so the mention notifies the pusher. It carries only count,
// the full reviews so far due to rewrites on this PR, never a cost figure.
func RewriteNotice(l lang.Lang, pusher string, count int) string {
	n := strconv.Itoa(count)
	return Mention(pusher) + " " + l.Pick(
		"Kurzer Hinweis: Dieser Push hat die Commit-Historie des PRs neu geschrieben (Squash, Rebase oder Force-Push). "+
			"Dann kann ich nicht nur die neuen Änderungen prüfen, sondern muss den ganzen PR noch einmal reviewen, "+
			"und das verursacht jedes Mal Mehrkosten. Bei diesem PR war das bisher "+n+"-mal der Fall. "+
			"Falls es darum geht, die Teil-Commits zusammenzufassen: Das kann Bitbucket beim Merge mit der Strategie «Squash» erledigen, "+
			"sofern sie im Repo aktiviert ist. War der Rebase nötig, etwa wegen eines Konflikts mit dem Zielbranch, ist alles in Ordnung.",
		"A quick note: this push rewrote the PR's commit history (squash, rebase or force push). "+
			"I then can't check just the new changes and have to review the whole PR again, which costs extra every time. "+
			"On this PR that has happened "+n+" times so far. "+
			"If the goal is to combine the partial commits, Bitbucket can do that at merge time with the \"Squash\" strategy, "+
			"if it is enabled for the repo. If the rebase was needed, say for a conflict with the target branch, that's fine.")
}
