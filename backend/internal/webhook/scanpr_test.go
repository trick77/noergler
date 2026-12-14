package webhook

import "testing"

// A scan PR is the bot's PR from a scan branch; either alone is not.
func TestIsScanPR(t *testing.T) {
	cases := []struct {
		name, branch, id, author, bot string
		want                          bool
	}{
		{"the bot's scan PR", "noergler/security-scan-2026-12-14", "", "noergler", "noergler", true},
		{"author in another case", "noergler/security-scan-x", "", "NOERGLER", "noergler", true},
		{"branch from the id alone", "", "refs/heads/noergler/security-scan-x", "noergler", "noergler", true},
		{"a human's branch with the prefix", "noergler/security-scan-x", "", "alice", "noergler", false},
		{"a bot PR on another branch", "noergler/fix-conflict", "", "noergler", "noergler", false},
		{"the prefix without its dash", "noergler/security-scan", "", "noergler", "noergler", false},
		{"no bot name", "noergler/security-scan-x", "", "", "", false},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			p := &Payload{}
			p.PullRequest.FromRef = Ref{ID: c.id, DisplayID: c.branch}
			p.PullRequest.Author.User.Name = c.author
			if got := IsScanPR(p, c.bot); got != c.want {
				t.Errorf("IsScanPR = %v, want %v", got, c.want)
			}
		})
	}
	if IsScanPR(nil, "noergler") {
		t.Error("a nil payload is no scan PR")
	}
}
