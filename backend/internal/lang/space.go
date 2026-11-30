package lang

import (
	"strings"
	"unicode"
)

// NoSpace is s without any whitespace, Unicode spaces included.
func NoSpace(s string) string {
	return strings.Map(func(r rune) rune {
		if unicode.IsSpace(r) {
			return -1
		}
		return r
	}, s)
}
