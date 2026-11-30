package lang

import "testing"

func TestNoSpace(t *testing.T) {
	for in, want := range map[string]string{
		"":        "",
		"a = b\n": "a=b",
		// NBSP and EN SPACE, written as UTF-8 bytes.
		"\t x\xc2\xa0y\xe2\x80\x82": "xy",
		"none":                      "none",
	} {
		if got := NoSpace(in); got != want {
			t.Errorf("NoSpace(%q) = %q, want %q", in, got, want)
		}
	}
}
