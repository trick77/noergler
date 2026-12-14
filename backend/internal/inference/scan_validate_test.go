package inference

import (
	"fmt"
	"strings"
	"testing"

	"github.com/trick77/noergler/internal/diff"
)

// scanIdx shows app.go lines 1-8 and, as a window, cfg/db.yaml lines 10-11.
func scanIdx() diff.AnchorIndex {
	return diff.IndexFiles([]diff.WholeFile{
		{Path: "app.go", Content: "package app\n" + // 1
			"\n" + // 2
			"func h(w http.ResponseWriter, r *http.Request) {\n" + // 3
			"\tq := r.URL.Query().Get(\"q\")\n" + // 4
			"\tdb.Exec(\"SELECT * FROM t WHERE x = '\" + q + \"'\")\n" + // 5
			"}\n" + // 6
			"\n" + // 7
			"}\n"}, // 8
		{Path: "cfg/db.yaml", Content: "db:\n  password: hunter2hunter2\n", StartLine: 10},
	})
}

func injection(line int, evidence ...string) ScanFinding {
	return ScanFinding{File: "app.go", Line: line, EndLine: line, Category: "injection",
		Headline: "SQL built from the query string", Explanation: "`q` is concatenated", Attack: "GET /?q=' OR 1=1 --",
		Evidence: evidence}
}

func TestValidateScanFindingsDrops(t *testing.T) {
	sqlLine := "db.Exec(\"SELECT * FROM t WHERE x = '\" + q + \"'\")"
	secret := injection(5, sqlLine)
	secret.Explanation = "uses token=ghp_abcdefghijklmnopqrstuvwxyz0123"
	category := injection(5, sqlLine)
	category.Category = "denial_of_service"
	unknown := injection(5, sqlLine)
	unknown.File = "other.go"

	cases := map[string]struct {
		f    ScanFinding
		want string
	}{
		"unknown file":       {unknown, ScanDropUnknownFile},
		"unknown category":   {category, ScanDropUnknownCategory},
		"secret in text":     {secret, ScanDropSecretInText},
		"no evidence":        {injection(5, " ", ""), ScanDropNoEvidence},
		"only notes":         {injection(5, "// the bug is here"), ScanDropNoEvidence},
		"over five lines":    {injection(5, sqlLine, "}", "package app", "}", "}", "}"), ScanDropNoEvidence},
		"evidence not found": {injection(5, sqlLine, "os.Exit(1)"), ScanDropEvidenceNotFound},
		// The quote is real but in another file: the scan has no
		// cross-file evidence.
		"evidence in another file": {injection(5, "password: hunter2hunter2"), ScanDropEvidenceNotFound},
		// "}" is on lines 6 and 8, neither near line 1: nowhere to move.
		"anchor mismatch": {injection(1, "}"), ScanDropAnchorMismatch},
	}
	for name, c := range cases {
		t.Run(name, func(t *testing.T) {
			v := ValidateScanFindings([]ScanFinding{c.f}, scanIdx())
			if len(v.Kept) != 0 || len(v.Dropped) != 1 || v.Dropped[0].Reason != c.want {
				t.Fatalf("got %+v, want dropped for %s", v, c.want)
			}
			if v.Dropped[0].Finding.File != c.f.File {
				t.Error("a drop carries the finding as sent")
			}
		})
	}
}

func TestValidateScanFindingsKeeps(t *testing.T) {
	sqlLine := "db.Exec(\"SELECT * FROM t WHERE x = '\" + q + \"'\")"

	t.Run("on its line, path prefix resolved", func(t *testing.T) {
		f := injection(4, sqlLine)
		f.File = "b/app.go"
		v := ValidateScanFindings([]ScanFinding{f}, scanIdx())
		if len(v.Kept) != 1 || v.Kept[0].File != "app.go" || v.Kept[0].Line != 4 {
			t.Fatalf("got %+v", v)
		}
	})

	t.Run("re-anchored with its span", func(t *testing.T) {
		f := injection(40, sqlLine)
		f.EndLine = 41
		v := ValidateScanFindings([]ScanFinding{f}, scanIdx())
		if len(v.Kept) != 1 || v.Kept[0].Line != 5 || v.Kept[0].EndLine != 6 {
			t.Fatalf("got %+v", v)
		}
	})

	t.Run("near but off the file moves to the evidence", func(t *testing.T) {
		f := injection(13, "password: hunter2hunter2")
		f.File, f.Category = "cfg/db.yaml", CategoryHardcodedSecret
		f.Headline, f.Explanation, f.Attack = "Database password checked in", "`db.password` in cfg/db.yaml line 11", "read the repo"
		v := ValidateScanFindings([]ScanFinding{f}, scanIdx())
		if len(v.Kept) != 1 || v.Kept[0].Line != 11 || v.Kept[0].EndLine != 11 {
			t.Fatalf("got %+v", v)
		}
	})

	// A gutter copied from the prompt still matches, and the kept evidence
	// is the line as matched.
	t.Run("pasted gutter", func(t *testing.T) {
		v := ValidateScanFindings([]ScanFinding{injection(5, "    5  \t"+sqlLine, "...")}, scanIdx())
		if len(v.Kept) != 1 {
			t.Fatalf("got %+v", v)
		}
		if got := v.Kept[0].Evidence; len(got) != 1 || strings.TrimSpace(got[0]) != sqlLine {
			t.Errorf("evidence = %q, want the matched line alone", got)
		}
	})

	t.Run("end past the file is clamped to its last shown line", func(t *testing.T) {
		f := injection(5, sqlLine)
		f.EndLine = 999_999
		v := ValidateScanFindings([]ScanFinding{f}, scanIdx())
		if len(v.Kept) != 1 || v.Kept[0].Line != 5 || v.Kept[0].EndLine != 8 {
			t.Fatalf("got %+v", v)
		}
	})

	t.Run("span capped", func(t *testing.T) {
		var b strings.Builder
		for i := 1; i <= 1000; i++ {
			fmt.Fprintf(&b, "line %d\n", i)
		}
		idx := diff.IndexFiles([]diff.WholeFile{{Path: "big.go", Content: b.String(), StartLine: 1}})
		f := ScanFinding{File: "big.go", Line: 10, EndLine: 900, Category: "injection",
			Headline: "h", Explanation: "e", Attack: "a", Evidence: []string{"line 10"}}
		v := ValidateScanFindings([]ScanFinding{f}, idx)
		if len(v.Kept) != 1 || v.Kept[0].Line != 10 || v.Kept[0].EndLine != 10+ScanMaxSpan {
			t.Fatalf("got %+v", v)
		}
	})

	t.Run("end before line is one line", func(t *testing.T) {
		f := injection(5, sqlLine)
		f.EndLine = 2
		v := ValidateScanFindings([]ScanFinding{f}, scanIdx())
		if len(v.Kept) != 1 || v.Kept[0].EndLine != 5 {
			t.Fatalf("got %+v", v)
		}
	})
}

func TestScanFingerprint(t *testing.T) {
	base := injection(5, "q := r.URL.Query().Get(\"q\")", "db.Exec(x)")
	fp := ScanFingerprint("PROJ", "repo", base)
	if len(fp) != 64 {
		t.Fatalf("fingerprint %q is no hex sha256", fp)
	}

	same := base
	same.Line, same.EndLine = 50, 52
	same.Evidence = []string{"  db.Exec(x)", "q := r.URL.Query().Get(\"q\")", "db.Exec(x)", ""}
	if ScanFingerprint("PROJ", "repo", same) != fp {
		t.Error("a line shift, evidence order, whitespace or a duplicate changed the fingerprint")
	}

	other := func(mut func(*ScanFinding)) ScanFinding {
		f := base
		f.Evidence = append([]string(nil), base.Evidence...)
		mut(&f)
		return f
	}
	for name, got := range map[string]string{
		"file":     ScanFingerprint("PROJ", "repo", other(func(f *ScanFinding) { f.File = "b.go" })),
		"category": ScanFingerprint("PROJ", "repo", other(func(f *ScanFinding) { f.Category = "xss" })),
		"evidence": ScanFingerprint("PROJ", "repo", other(func(f *ScanFinding) { f.Evidence[1] = "db.Query(x)" })),
		"repo":     ScanFingerprint("PROJ", "repo2", base),
		"project":  ScanFingerprint("OTHER", "repo", base),
		// The separator keeps the fields apart.
		"split": ScanFingerprint("PRO", "Jrepo", base),
	} {
		if got == fp {
			t.Errorf("a different %s gave the same fingerprint", name)
		}
	}
}

// Validation sets the evidence to the matched lines, so a pasted gutter
// does not change the fingerprint.
func TestScanFingerprintAfterValidation(t *testing.T) {
	sqlLine := "db.Exec(\"SELECT * FROM t WHERE x = '\" + q + \"'\")"
	a := ValidateScanFindings([]ScanFinding{injection(5, sqlLine)}, scanIdx()).Kept
	b := ValidateScanFindings([]ScanFinding{injection(5, "    5  "+sqlLine)}, scanIdx()).Kept
	if len(a) != 1 || len(b) != 1 || ScanFingerprint("P", "r", a[0]) != ScanFingerprint("P", "r", b[0]) {
		t.Errorf("fingerprints differ: %+v vs %+v", a, b)
	}
}

func TestScanHasSecret(t *testing.T) {
	if ScanHasSecret(injection(5, "db.Exec(x)")) {
		t.Error("plain code is no secret")
	}
	if !ScanHasSecret(injection(5, `apiKey := "ghp_abcdefghijklmnopqrstuvwxyz0123"`)) {
		t.Error("a token in the evidence is")
	}
	f := injection(5, "db:")
	f.Category = CategoryHardcodedSecret
	if !ScanHasSecret(f) {
		t.Error("the hardcoded_secret category always is")
	}
}

func TestCheckVerdicts(t *testing.T) {
	cands := []ScanCandidate{{ID: 1}, {ID: 2}, {ID: 3}, {ID: 4}, {ID: 5}, {ID: 6}, {ID: 7}}
	entry := "q := r.URL.Query().Get(\"q\")"
	sink := "db.Exec(\"SELECT * FROM t WHERE x = '\" + q + \"'\")"
	got := CheckVerdicts(cands, []JudgeVerdict{
		{ID: 1, Verdict: VerdictCritical, Reason: "critical", Proof: []string{entry, sink}},
		{ID: 1, Verdict: VerdictDropped, Reason: "not_a_vulnerability"}, // duplicate: first wins
		{ID: 2, Verdict: VerdictCritical, Reason: "critical", Proof: []string{"exec(evil)", ""}},
		{ID: 3, Verdict: "high", Reason: "limited_impact"},
		{ID: 4, Verdict: VerdictNotCritical, Reason: "too_risky"},
		{ID: 5, Verdict: VerdictCritical, Reason: "limited_impact", Proof: []string{sink}},
		{ID: 6, Verdict: VerdictNotCritical, Reason: "needs_privileged_access"},
		{ID: 99, Verdict: VerdictCritical, Reason: "critical", Proof: []string{sink}}, // unknown id: ignored
		// 7: no verdict at all.
	}, scanIdx())

	if len(got) != len(cands) {
		t.Fatalf("got %d entries, want one per candidate", len(got))
	}
	for i, c := range cands {
		if got[i].Candidate.ID != c.ID {
			t.Fatalf("entry %d is candidate %d, want input order", i, got[i].Candidate.ID)
		}
	}
	type want struct {
		judged          bool
		verdict, reason string
	}
	for i, w := range []want{
		{true, VerdictCritical, "critical"},
		{true, VerdictNotCritical, ReasonProofNotFound},
		{false, "", ""}, // unknown verdict
		{false, "", ""}, // unknown reason
		{false, "", ""}, // critical without reason critical
		{true, VerdictNotCritical, "needs_privileged_access"},
		{false, "", ""}, // none given
	} {
		g := got[i]
		if g.Judged != w.judged || g.Verdict != w.verdict || g.Reason != w.reason {
			t.Errorf("candidate %d = %+v, want %+v", g.Candidate.ID, g, w)
		}
	}
	if len(got[0].Proof) != 2 {
		t.Errorf("a critical verdict keeps its proof: %+v", got[0])
	}
}

// A critical verdict's proof may quote any shown file, with the matcher's
// forgiveness (a copied gutter).
func TestCheckVerdictsProofInAnyFile(t *testing.T) {
	got := CheckVerdicts([]ScanCandidate{{ID: 1}}, []JudgeVerdict{
		{ID: 1, Verdict: VerdictCritical, Reason: "critical", Proof: []string{"   11  password: hunter2hunter2"}},
	}, scanIdx())
	if got[0].Verdict != VerdictCritical {
		t.Errorf("got %+v", got[0])
	}
}
