package main

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
)

// A run without a key of its own must not start, and no error may repeat what
// was piped in.
func TestReadKey(t *testing.T) {
	t.Parallel()
	for name, tc := range map[string]struct{ in, want string }{
		"a line":        {"sk-abc\n", "sk-abc"},
		"windows line":  {"sk-abc\r\n", "sk-abc"},
		"nothing":       {"", ""},
		"blank":         {" \n", ""},
		"two lines":     {"sk-abc\nsk-def\n", ""},
		"a dotenv line": {"KEY = sk-abc", ""},
	} {
		path := filepath.Join(t.TempDir(), "key")
		if err := os.WriteFile(path, []byte(tc.in), 0o600); err != nil {
			t.Fatal(err)
		}
		f, err := os.Open(path)
		if err != nil {
			t.Fatal(err)
		}
		got, err := readKey(f)
		_ = f.Close()
		if got != tc.want || (err != nil) != (tc.want == "") {
			t.Errorf("%s: %q, %v", name, got, err)
		}
		if err != nil && strings.Contains(err.Error(), "sk-") {
			t.Errorf("%s: the error repeats the key: %v", name, err)
		}
	}
}

func TestReadKey_RefusesATerminal(t *testing.T) {
	t.Parallel()
	// The null device is a character device, as a terminal is.
	f, err := os.Open(os.DevNull)
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = f.Close() }()
	if key, err := readKey(f); err == nil || !strings.Contains(err.Error(), "stdin") {
		t.Errorf("%q, %v", key, err)
	}
}
