package render

import "testing"

func TestNoEmDash(t *testing.T) {
	cases := []struct{ name, in, want string }{
		{"prose", "**Approve ✅** — fine — really.", "**Approve ✅** - fine - really."},
		{"inline code kept", "- `a—b.png` — removed", "- `a—b.png` - removed"},
		{"unmatched backtick is literal", "x — `y — z", "x - `y - z"},
		{"fence kept", "Fix:\n```suggestion\nlabel := \"a — b\"\n```\nDone — ok.",
			"Fix:\n```suggestion\nlabel := \"a — b\"\n```\nDone - ok."},
		{"tilde fence kept", "~~~\n—\n~~~\n—", "~~~\n—\n~~~\n-"},
	}
	for _, c := range cases {
		if got := NoEmDash(c.in); got != c.want {
			t.Errorf("%s: NoEmDash(%q) = %q, want %q", c.name, c.in, got, c.want)
		}
	}
}
