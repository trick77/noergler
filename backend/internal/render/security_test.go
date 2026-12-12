package render

import (
	"encoding/json"
	"os"
	"testing"

	"github.com/trick77/noergler/internal/inference"
)

// The category decides when the review gave one, both ways; without one the
// comment's keywords still do.
func TestIsSecurityPrefersTheCategory(t *testing.T) {
	cat := func(c string) *string { return &c }
	for _, tc := range []struct {
		f    inference.ReviewFinding
		want bool
	}{
		{inference.ReviewFinding{Comment: "off by one", Category: cat(inference.CategorySecret)}, true},
		{inference.ReviewFinding{Comment: "sql injection in the log line", Category: cat(inference.CategoryBug)}, false},
		{inference.ReviewFinding{Comment: "sql injection"}, true},
		// A stored value the enum no longer knows is no category.
		{inference.ReviewFinding{Comment: "sql injection", Category: cat("credential")}, true},
	} {
		category := "<nil>"
		if tc.f.Category != nil {
			category = *tc.f.Category
		}
		if got := isSecurity(tc.f); got != tc.want {
			t.Errorf("isSecurity(%q, %q) = %v, want %v", tc.f.Comment, category, got, tc.want)
		}
	}
}

// Expected values are the golden corpus in testdata, compared case by case.
// Both directions of the Unicode-boundary rule are covered: "üinsecure" and
// "insecureü" are false (no word boundary next to a letter) where a naive
// RE2 \b says true, and "1insecure" is false for the same reason.
func TestSecurityKeywordsIsPinned(t *testing.T) {
	blob, err := os.ReadFile("testdata/security_golden.json")
	if err != nil {
		t.Fatalf("read security golden: %v", err)
	}
	var cases map[string]bool
	if err := json.Unmarshal(blob, &cases); err != nil {
		t.Fatalf("decode security golden: %v", err)
	}
	if len(cases) < 50 {
		t.Fatalf("expected at least 50 cases, got %d", len(cases))
	}
	for in, want := range cases {
		if got := IsSecurityFinding(in); got != want {
			t.Errorf("IsSecurityFinding(%q) = %v, want %v", in, got, want)
		}
	}
}
