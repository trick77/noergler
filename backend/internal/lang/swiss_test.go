package lang

import "testing"

// A line that starts with a backtick run and holds another backtick is an
// inline span, not a fence: the prose after it stays prose.
func TestInlineSpanAtLineStartIsNoFence(t *testing.T) {
	if got, want := WithoutCode("```x``` hi\n@sjh"), "  hi\n@sjh"; got != want {
		t.Errorf("WithoutCode = %q, want %q", got, want)
	}
	if got, want := SwissSS("```ß``` groß\nStraße"), "```ß``` gross\nStrasse"; got != want {
		t.Errorf("SwissSS = %q, want %q", got, want)
	}
}
