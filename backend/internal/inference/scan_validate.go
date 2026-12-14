package inference

import (
	"crypto/sha256"
	"encoding/hex"
	"slices"
	"strconv"
	"strings"

	"github.com/trick77/noergler/internal/diff"
)

// Why ValidateScanFindings dropped a scan finding: log vocabulary, do not
// reword. Where the same rule exists for a review finding, the spelling is
// that DropReason's.
const (
	// ScanDropUnknownFile: the finding names a file the prompt did not show.
	ScanDropUnknownFile = string(DropUnknownFile)
	// ScanDropNoEvidence: no non-blank evidence line, only notes, or more
	// than ScanMaxEvidence lines.
	ScanDropNoEvidence = string(DropNoEvidence)
	// ScanDropEvidenceNotFound: a quoted line is not in the finding's file.
	ScanDropEvidenceNotFound = string(DropEvidenceNotFound)
	// ScanDropAnchorMismatch: the evidence is not near `line` and its first
	// line is not unique in the file, so there is no line to move it to.
	ScanDropAnchorMismatch = string(DropAnchorMismatch)
	// ScanDropSecretInText: headline, explanation or attack carry a
	// secret-like token. Evidence is not checked: a hardcoded secret's
	// evidence line is the secret.
	ScanDropSecretInText = "secret_in_text"
	// ScanDropUnknownCategory: the category is none of ScanCategories.
	ScanDropUnknownCategory = "unknown_category"
)

// ScanMaxEvidence is the most evidence lines a scan finding may quote, as
// the prompt and schema say.
const ScanMaxEvidence = 5

// ScanMaxSpan is the most lines a scan finding's span may reach past its
// line: a bogus end_line (999999) would otherwise make the judge's excerpt
// the whole file.
const ScanMaxSpan = 200

// ScanDrop is one scan finding ValidateScanFindings refused, as the model
// sent it, with the reason.
type ScanDrop struct {
	Finding ScanFinding
	Reason  string
}

// ScanValidation is ValidateScanFindings' verdict on one scan's findings.
type ScanValidation struct {
	Kept    []ScanFinding
	Dropped []ScanDrop
}

// ValidateScanFindings checks every scan finding against the files the
// prompt showed (diff.IndexFiles), with the matcher ValidateFindings uses.
// Blunt, never a second model; kept findings come back in input order.
//
//   - the file must be a shown path (a/ or b/ prefix resolved, ShownPath);
//   - the category must be one of ScanCategories;
//   - headline, explanation and attack carry no secret-like token;
//   - 1 to ScanMaxEvidence non-blank evidence lines, each one a line of
//     that file (a gutter copied with it, a lost comment marker or a
//     string-literal wrapping forgiven; a note that matches nothing left
//     out);
//   - `line` must sit within anchorSlack of an evidence line, else the
//     finding moves to the first evidence line when that is unique in the
//     file, else it is dropped. A moved finding keeps its span: EndLine
//     moves with it;
//   - the span is capped at ScanMaxSpan lines and EndLine at the file's
//     last shown line.
//
// There is no "outside the diff" rule: nothing here is a diff. A kept
// finding's Evidence is the lines as matched (ScanFingerprint hashes them),
// its EndLine at least its Line.
func ValidateScanFindings(findings []ScanFinding, idx diff.AnchorIndex) ScanValidation {
	var v ScanValidation
	for _, f := range findings {
		orig := f
		f.File = ShownPath(f.File, idx)
		kept, reason := validateScanOne(f, idx)
		if reason != "" {
			v.Dropped = append(v.Dropped, ScanDrop{Finding: orig, Reason: reason})
			continue
		}
		v.Kept = append(v.Kept, kept)
	}
	return v
}

func validateScanOne(f ScanFinding, idx diff.AnchorIndex) (ScanFinding, string) {
	fa, ok := idx[f.File]
	if !ok {
		return f, ScanDropUnknownFile
	}
	if !slices.Contains(ScanCategories, f.Category) {
		return f, ScanDropUnknownCategory
	}
	if AnySecret(f.Headline, f.Explanation, f.Attack) {
		return f, ScanDropSecretInText
	}
	nonBlank := 0
	for _, e := range f.Evidence {
		if strings.TrimSpace(e) != "" {
			nonBlank++
		}
	}
	if nonBlank == 0 || nonBlank > ScanMaxEvidence {
		return f, ScanDropNoEvidence
	}
	quoted := quotedLines(f.Evidence, fa)
	if len(quoted) == 0 {
		return f, ScanDropNoEvidence
	}
	var anchors []uint64
	evidence := make([]string, 0, len(quoted))
	for _, q := range quoted {
		switch q.where {
		case notFound:
			return f, ScanDropEvidenceNotFound
		case onNewSide:
			anchors = append(anchors, q.hash)
		}
		evidence = append(evidence, q.form)
	}

	line := f.Line
	if len(anchors) == 0 {
		// Only full-file lines outside the shown ones: nothing to check the
		// line against, so it must at least be a shown line. diff.IndexFiles
		// shows every line it hashes, so this is another index's case.
		if !inDiff(fa, line) {
			return f, ScanDropAnchorMismatch
		}
	} else if line, ok = reanchor(line, anchors, fa); !ok {
		return f, ScanDropAnchorMismatch
	}
	span := min(max(f.EndLine-f.Line, 0), ScanMaxSpan)
	f.Line, f.EndLine = line, min(line+span, max(lastShown(fa), line))
	f.Evidence = evidence
	return f, ""
}

// lastShown is the file's last shown line, 0 when none is.
func lastShown(fa diff.FileAnchors) int {
	n := 0
	for k := range fa.Shown {
		n = max(n, k)
	}
	return n
}

// ScanFingerprint identifies a finding across scans: project, repo,
// category, file and the hashes (diff.HashLine) of its non-blank evidence
// lines, sorted and de-duplicated; never the line number, so code moving
// down a file keeps it. Hex sha256. Meant for a kept finding, whose
// evidence ValidateScanFindings set to the lines as matched: a copied
// gutter or a lost comment marker then hashes like the line itself.
func ScanFingerprint(project, repo string, f ScanFinding) string {
	var hashes []uint64
	for _, e := range f.Evidence {
		if strings.TrimSpace(e) != "" {
			hashes = append(hashes, diff.HashLine(e))
		}
	}
	slices.Sort(hashes)
	hashes = slices.Compact(hashes)
	h := sha256.New()
	// NUL separates the fields: it is in no project key, repo slug or path.
	for _, s := range []string{project, repo, f.Category, f.File} {
		h.Write([]byte(s))
		h.Write([]byte{0})
	}
	for _, x := range hashes {
		h.Write([]byte(strconv.FormatUint(x, 16)))
		h.Write([]byte{0})
	}
	return hex.EncodeToString(h.Sum(nil))
}

// ScanHasSecret reports whether a finding's evidence may carry a secret:
// HasSecret on any evidence line, or the hardcoded_secret category, whose
// evidence is the secret by definition.
func ScanHasSecret(f ScanFinding) bool {
	return f.Category == CategoryHardcodedSecret || AnySecret(f.Evidence...)
}

// ReasonProofNotFound is the reason a critical verdict whose proof quotes
// no shown line is lowered to not_critical with. Log vocabulary, like the
// judge's own reasons.
const ReasonProofNotFound = "proof_not_found"

// JudgedCandidate is one candidate with the judge's checked verdict.
// Judged false: the judge gave it no usable verdict; Verdict, Reason and
// Proof are then empty.
type JudgedCandidate struct {
	Candidate ScanCandidate
	Verdict   string
	Reason    string
	Proof     []string
	Judged    bool
}

// CheckVerdicts applies the judge's answer bluntly, one entry per
// candidate, in input order:
//
//   - a verdict for an id no candidate has is ignored: the judge cannot add;
//   - a duplicate id keeps its first verdict;
//   - an unknown verdict or reason, or a pair the prompt forbids (verdict
//     critical without reason critical, or reason critical without verdict
//     critical), counts as no verdict;
//   - critical whose proof has no line found in any shown file is lowered
//     to not_critical, reason ReasonProofNotFound;
//   - a candidate with no verdict stays Judged false.
func CheckVerdicts(cands []ScanCandidate, verdicts []JudgeVerdict, idx diff.AnchorIndex) []JudgedCandidate {
	first := map[int]JudgeVerdict{}
	for _, v := range verdicts {
		if _, seen := first[v.ID]; !seen {
			first[v.ID] = v
		}
	}
	out := make([]JudgedCandidate, 0, len(cands))
	for _, c := range cands {
		jc := JudgedCandidate{Candidate: c}
		v, ok := first[c.ID]
		if ok && slices.Contains(JudgeVerdicts, v.Verdict) && slices.Contains(JudgeReasons, v.Reason) &&
			(v.Verdict == VerdictCritical) == (v.Reason == VerdictCritical) {
			jc.Verdict, jc.Reason, jc.Proof, jc.Judged = v.Verdict, v.Reason, v.Proof, true
			if jc.Verdict == VerdictCritical && !proofShown(v.Proof, idx) {
				jc.Verdict, jc.Reason = VerdictNotCritical, ReasonProofNotFound
			}
		}
		out = append(out, jc)
	}
	return out
}

// proofShown reports whether any non-blank proof line is a line of a shown
// file, by the matcher evidence is checked with.
func proofShown(proof []string, idx diff.AnchorIndex) bool {
	for _, p := range proof {
		if strings.TrimSpace(p) != "" && shownElsewhere(p, idx) {
			return true
		}
	}
	return false
}
