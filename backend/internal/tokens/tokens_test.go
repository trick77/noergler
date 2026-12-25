package tokens

import "testing"

// Counts pinned against o200k_base over the same
// inputs. They are literals on purpose: a library upgrade that shifts
// tokenization has to fail here rather than silently reprice every review.
func TestCountIsPinned(t *testing.T) {
	c, err := New()
	if err != nil {
		t.Fatalf("New: %v", err)
	}

	cases := []struct {
		name string
		text string
		want int
	}{
		{"ascii", "The quick brown fox jumps over the lazy dog.", 10},
		{"diff_header", "diff --git a/internal/diff/parse.go b/internal/diff/parse.go", 17},
		{"german_umlaut", "Große Straße, außen heißt es kalt: Bär, Tür, Über, Maß.", 18},
		{"cjk", "你好世界。こんにちは世界。안녕하세요 세계.", 10},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			if got := c.Count(tc.text); got != tc.want {
				t.Errorf("Count() = %d, want %d (pinned)", got, tc.want)
			}
		})
	}
}
