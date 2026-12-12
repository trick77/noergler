package diff

import "testing"

// Asserts exact 1-based line numbers; 0 means no enclosing scope was found.
func TestFindEnclosingScopeLine(t *testing.T) {
	cases := []struct {
		name     string
		lines    []string
		fromLine int
		maxLines int
		path     string
		want     int
	}{
		{
			"python def",
			[]string{"import os", "", "def my_function():", "    x = 1", "    y = 2", "    return x + y"},
			5, 8, "app/utils.py", 3,
		},
		{
			// Finds the nearest match, the inner def, not the class.
			"python class finds the inner def first",
			[]string{"import os", "", "class MyClass:", "    def method(self):", "        pass"},
			5, 8, "app/models.py", 4,
		},
		{
			"java method",
			[]string{"package com.example;", "", "public class Foo {", "    private int bar() {", "        return 42;", "    }", "}"},
			5, 8, "src/Foo.java", 4,
		},
		{
			"typescript function",
			[]string{"import { x } from 'y';", "", "function doStuff() {", "  const a = 1;", "  return a;", "}"},
			5, 8, "src/utils.ts", 3,
		},
		{
			"no scope found",
			[]string{"x = 1", "y = 2", "z = 3"},
			3, 8, "script.py", 0,
		},
		{
			"skips non-code files",
			[]string{"key: value", "other: stuff", "changed: true"},
			3, 8, "config.yaml", 0,
		},
		{
			// maxLines=2 cannot reach the def on line 1.
			"max lines respected",
			[]string{"def far_away():", "    pass", "", "", "", "", "    x = 1"},
			7, 2, "app/foo.py", 0,
		},
		{
			"generic language with a brace",
			[]string{"func main() {", "    fmt.Println()", "    return", "}"},
			3, 8, "main.go", 1,
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			if got := findEnclosingScopeLine(tc.lines, tc.fromLine, tc.maxLines, tc.path); got != tc.want {
				t.Errorf("findEnclosingScopeLine() = %d, want %d", got, tc.want)
			}
		})
	}
}
