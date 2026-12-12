package inference

import "testing"

// The label is the filename suffix with its leading dot stripped. Not
// path.Ext, which disagrees on a dotfile: it calls ".env" an extension of
// ".env", which would label the fence "env".
func TestFenceLanguageIsPinned(t *testing.T) {
	cases := []struct{ path, want string }{
		{"dir/.env", ""},
		{"a.py", "py"},
		{"Makefile", ""},
		{"a.spec.ts", "ts"},
	}
	for _, tc := range cases {
		if got := fenceLanguage(tc.path); got != tc.want {
			t.Errorf("fenceLanguage(%q) = %q, want %q (pinned)", tc.path, got, tc.want)
		}
	}
}
