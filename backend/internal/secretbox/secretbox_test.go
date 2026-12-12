package secretbox

import (
	"bytes"
	"errors"
	"strings"
	"testing"
)

func box(t *testing.T, fill byte) *Box {
	t.Helper()
	b, err := New(bytes.Repeat([]byte{fill}, KeySize))
	if err != nil {
		t.Fatal(err)
	}
	return b
}

func TestRoundTrip(t *testing.T) {
	b := box(t, 1)
	nonce, ct, err := b.Seal([]byte("token"), []byte("platform|bitbucket"))
	if err != nil {
		t.Fatal(err)
	}
	if bytes.Contains(ct, []byte("token")) {
		t.Fatal("ciphertext holds the plaintext")
	}
	got, err := b.Open(nonce, ct, []byte("platform|bitbucket"))
	if err != nil || string(got) != "token" {
		t.Fatalf("Open = %q, %v", got, err)
	}
}

// A row copied to another team or kind, a wrong key and a damaged row
// must not open.
func TestOpen_MismatchFails(t *testing.T) {
	b := box(t, 1)
	nonce, ct, _ := b.Seal([]byte("token"), []byte("platform|bitbucket"))
	for _, aad := range []string{"payments|bitbucket", "platform|jira"} {
		if _, err := b.Open(nonce, ct, []byte(aad)); !errors.Is(err, ErrOpen) {
			t.Errorf("aad %q: err = %v, want ErrOpen", aad, err)
		}
	}
	if _, err := box(t, 2).Open(nonce, ct, []byte("platform|bitbucket")); !errors.Is(err, ErrOpen) {
		t.Errorf("wrong key: err = %v, want ErrOpen", err)
	}
	if _, err := b.Open(nonce[:3], ct, []byte("platform|bitbucket")); !errors.Is(err, ErrOpen) {
		t.Errorf("short nonce: err = %v, want ErrOpen", err)
	}
	ct[0] ^= 0xff
	if _, err := b.Open(nonce, ct, []byte("platform|bitbucket")); !errors.Is(err, ErrOpen) {
		t.Errorf("damaged: err = %v, want ErrOpen", err)
	}
}

func TestParseKey(t *testing.T) {
	if _, err := ParseKey(strings.Repeat("ab", KeySize)); err != nil {
		t.Fatalf("valid key: %v", err)
	}
	for _, bad := range []string{"", "zz", strings.Repeat("ab", 16)} {
		if _, err := ParseKey(bad); err == nil {
			t.Errorf("ParseKey(%q) accepted", bad)
		}
	}
}
