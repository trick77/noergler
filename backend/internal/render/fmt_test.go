package render

import "testing"

// Expected values are written out case by case, not derived from the code
// under test.
func TestFmt(t *testing.T) {
	cases := []struct {
		in   int
		want string
	}{
		{123, "123"},
		{1234, "1'234"},
		{1000000, "1'000'000"},
		{-1234, "-1'234"},
		{1234567, "1'234'567"},
	}
	for _, c := range cases {
		if got := Fmt(c.in); got != c.want {
			t.Errorf("Fmt(%d) = %q, want %q", c.in, got, c.want)
		}
	}
}

func TestPlural(t *testing.T) {
	if Plural(1, "finding") != "1 finding" || Plural(2, "finding") != "2 findings" {
		t.Error("Plural")
	}
}

// The summary's two percentage sites use the same rule as FmtK.
func TestPctUsesBankersRounding(t *testing.T) {
	if got := pct(5, 1000); got != 0 {
		t.Errorf("pct(5,1000) = %d, want 0 (0.5 rounds to even)", got)
	}
	if got := pct(15, 1000); got != 2 {
		t.Errorf("pct(15,1000) = %d, want 2 (1.5 rounds to even)", got)
	}
	if got := pct(25, 1000); got != 2 {
		t.Errorf("pct(25,1000) = %d, want 2 (2.5 rounds to even)", got)
	}
	if got := pct(1, 0); got != 0 {
		t.Errorf("pct with zero whole = %d, want 0", got)
	}
}
