package evals

import (
	"fmt"
	"strings"
)

// SelectCases keeps the named cases, comma-separated, in corpus order. An
// unknown name is an error: a typo must not quietly run a smaller corpus and
// report its score as the answer.
func SelectCases(cases []Case, only string) ([]Case, error) {
	return SelectNamed(cases, func(c Case) string { return c.Name }, only)
}

// SelectNamed keeps the cases only names, failing on a name no case has.
func SelectNamed[T any](cases []T, name func(T) string, only string) ([]T, error) {
	if strings.TrimSpace(only) == "" {
		return cases, nil
	}
	want := map[string]bool{}
	for _, n := range strings.Split(only, ",") {
		want[strings.TrimSpace(n)] = true
	}
	var out []T
	for _, c := range cases {
		if want[name(c)] {
			out = append(out, c)
			delete(want, name(c))
		}
	}
	for n := range want {
		return nil, fmt.Errorf("-cases: no case named %q", n)
	}
	return out, nil
}
