package main

import (
	"errors"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/trick77/noergler/internal/config"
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

// A red run worked: exec must not report it as a failed command.
func TestEvalsExit(t *testing.T) {
	t.Parallel()
	missed := errors.Join(errors.New("missed 1 of 2: nil-deref"), errors.New("invented 1"))
	for name, tc := range map[string]struct {
		red         bool
		err         error
		code        int
		out, errOut string
	}{
		"green":  {false, nil, 0, "noergler evals: done, run kept; nothing missed\n", ""},
		"red":    {true, missed, 0, "noergler evals: done, run kept; missed 1 of 2: nil-deref; invented 1\n", ""},
		"failed": {false, errors.New("no gateway"), 2, "", "noergler evals: no gateway\n"},
	} {
		var out, errOut strings.Builder
		if code := evalsExit(&out, &errOut, tc.red, tc.err); code != tc.code || out.String() != tc.out || errOut.String() != tc.errOut {
			t.Errorf("%s: exit %d, stdout %q, stderr %q", name, code, out.String(), errOut.String())
		}
	}
}

func TestEvalLLM_Over(t *testing.T) {
	t.Parallel()
	team := config.LLM{Model: "a", ReasoningEffort: "high", ContextWindow: 9, APIKey: "team", BaseURL: "u"}
	instance := config.LLM{Model: "c", ReasoningEffort: "medium", ContextWindow: 5}
	for name, tc := range map[string]struct {
		in   evalLLM
		want config.LLM
	}{
		"nothing":       {evalLLM{}, config.LLM{Model: "a", ReasoningEffort: "high", ContextWindow: 9}},
		"level":         {evalLLM{Effort: " Low "}, config.LLM{Model: "a", ReasoningEffort: "low", ContextWindow: 9}},
		"the same":      {evalLLM{Model: "a"}, config.LLM{Model: "a", ReasoningEffort: "high", ContextWindow: 9}},
		"another model": {evalLLM{Model: "b"}, config.LLM{Model: "b", ReasoningEffort: "medium", ContextWindow: 5}},
		"both":          {evalLLM{Model: "b", Effort: "low"}, config.LLM{Model: "b", ReasoningEffort: "low", ContextWindow: 5}},
	} {
		tc.in.Key, tc.want.APIKey, tc.want.BaseURL = "own", "own", "u"
		if got := tc.in.over(team, instance); got != tc.want {
			t.Errorf("%s: %+v, want %+v", name, got, tc.want)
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
