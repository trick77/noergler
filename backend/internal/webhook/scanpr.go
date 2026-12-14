package webhook

import "strings"

// ScanBranchPrefix starts the source branch of every pull request the
// security scan opens.
const ScanBranchPrefix = "noergler/security-scan-"

// IsScanPR reports whether p is about one of noergler's own security-scan
// pull requests: a scan branch AND authored by bot. The branch alone is not
// enough: a human's PR from a branch of that name is reviewed like any other.
func IsScanPR(p *Payload, bot string) bool {
	if p == nil || bot == "" {
		return false
	}
	return strings.HasPrefix(p.PullRequest.FromRef.Branch(), ScanBranchPrefix) &&
		strings.EqualFold(p.PullRequest.Author.User.Name, bot)
}
