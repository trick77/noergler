package diff

import (
	"crypto/sha256"
	"encoding/hex"
	"regexp"
	"slices"
	"strings"
)

// fingerprintHunkRE matches the line-number part of a hunk header,
// `@@ -a,b +c,d @@`. Whatever follows (the function context) is kept.
var fingerprintHunkRE = regexp.MustCompile(`^@@ -\d+(?:,\d+)? \+\d+(?:,\d+)? @@`)

// Fingerprint returns the lowercase hex SHA-256 of a unified PR diff after
// normalization, so a rebase or squash that leaves the change and its
// context lines alone hashes the same.
//
// Dropped: the line numbers of `@@` hunk headers (the function context after
// the closing `@@` stays) and the `index ` line of a file section that has at
// least one hunk. Both change on a rebase without the change itself changing.
// A section with no hunk (a binary file, a mode change, a pure rename) keeps
// its `index ` line: its blob ids are the only trace of a changed content.
// Everything else stays, byte for byte: file headers, order of files and
// hunks, `+`/`-` and context lines. Lines are split on "\n" only.
//
// Accepted residual risk: the same change moved to another place in the same
// function, with identical 3 context lines, hashes the same.
func Fingerprint(rawDiff string) string {
	lines := strings.Split(rawDiff, "\n")
	kept := make([]string, 0, len(lines))
	inFileHeader := false
	// indexAt is the position in kept of the current section's `index `
	// line, dropped at the section's first hunk; -1 when there is none.
	indexAt := -1
	for _, line := range lines {
		switch {
		case strings.HasPrefix(line, "diff --git "):
			inFileHeader = true
			indexAt = -1
		case fingerprintHunkRE.MatchString(line):
			inFileHeader = false
			if indexAt >= 0 {
				kept = slices.Delete(kept, indexAt, indexAt+1)
				indexAt = -1
			}
			line = fingerprintHunkRE.ReplaceAllLiteralString(line, "@@ @@")
		case inFileHeader && strings.HasPrefix(line, "index "):
			indexAt = len(kept)
		}
		kept = append(kept, line)
	}
	sum := sha256.Sum256([]byte(strings.Join(kept, "\n")))
	return hex.EncodeToString(sum[:])
}
