package diff

import (
	"reflect"
	"testing"
)

func TestDetectLanguage(t *testing.T) {
	cases := []struct{ path, want string }{
		{"src/deep/main.py", "python"},
		{"Main.kt", "jvm"},
		{"app.tsx", "typescript"},
		{"page.html", "html"},
		{"style.scss", "css"},
		{"config.yaml", "config"},
		{"README.md", "docs"},
		{"Makefile", "other"},
		// Build files resolve before the extension map, basename-exact, so a
		// nested one still matches.
		{"app/pom.xml", "build-config"},
		{"tsconfig.app.json", "build-config"},
		// Case-sensitive, unlike most of IsTestFile.
		{"Main.PY", "other"},
	}
	for _, tc := range cases {
		t.Run(tc.path, func(t *testing.T) {
			if got := DetectLanguage(tc.path); got != tc.want {
				t.Errorf("DetectLanguage(%q) = %q, want %q", tc.path, got, tc.want)
			}
		})
	}
}

func TestIsTestFile(t *testing.T) {
	cases := []struct {
		path string
		want bool
	}{
		{"foo_test.py", true},
		{"test_foo.py", true},
		{"FooTests.java", true},
		{"app.spec.ts", true},
		{"app.test.tsx", true},
		{"src/tests/helper.go", true},
		{"src/__tests__/helper.js", true},
		// Case-insensitive, unlike DetectLanguage, but for the JVM suffixes.
		{"FOO_TEST.PY", true},
		{"contest.py", false},
		{"src/main/Main.java", false},
		// A word that ends in "test" is no test: Java's suffix is the
		// capitalised Test, a Python test_ prefix starts the file name.
		{"src/main/Latest.java", false},
		{"Contest.java", false},
		{"latest_utils.py", false},
		{"src/contest_rules.py", false},
		// A snake_case word boundary counts: helpers named for tests are.
		{"src/integration_test_helpers.py", true},
		{"e2e_test_utils.py", true},
		// A top-level test directory is one too.
		{"test/Foo.java", true},
		{"tests/conftest.py", true},
		// The conventions of every language DetectLanguage groups.
		{"src/App.test.jsx", true},
		{"src/util.spec.mjs", true},
		{"src/test/kotlin/FooServiceTest.kt", true},
		{"src/it/OrderFlowIT.java", true},
		{"FooTestCase.java", true},
		{"src/FooSpec.groovy", true},
		{"shop/tests.py", true},
		{"conftest.py", true},
		{"src/integrationTest/java/com/x/Flow.java", true},
		{"src/testFixtures/java/com/x/Fixture.java", true},
		{"e2e/src/app.e2e-spec.ts", true},
		{"cypress/e2e/login.cy.ts", true},
		{"src/androidTest/java/com/x/HiltRunner.kt", true},
		{"src/commonTest/kotlin/x/Helpers.kt", true},
		{"src/test/kotlin/x/FooSpec.kt", true},
		{"FooTest.groovy", true},
		{"pkg/utils_tests.py", true},
		{"test.py", true},
		// ...and what merely looks like them: an acronym ending in IT, and
		// production code under src/main whatever its name (a Jenkins
		// pipeline Spec, a speed test feature).
		{"src/Commit.java", false},
		{"src/Audit.kt", false},
		{"shop/contests.py", false},
		{"src/main/java/x/PIT.java", false},
		{"src/main/java/x/AUDIT.java", false},
		{"src/main/groovy/org/acme/PipelineSpec.groovy", false},
		{"src/main/kotlin/x/SpeedTest.kt", false},
	}
	for _, tc := range cases {
		t.Run(tc.path, func(t *testing.T) {
			if got := IsTestFile(tc.path); got != tc.want {
				t.Errorf("IsTestFile(%q) = %v, want %v", tc.path, got, tc.want)
			}
		})
	}
}

func TestSortByLanguagePriority(t *testing.T) {
	in := []FileReviewData{
		{Path: "README.md"},
		{Path: "src/app.ts"},
		{Path: "src/main.py"},
		{Path: "tests/test_main.py"},
		{Path: "Main.java"},
		{Path: "style.css"},
		{Path: "page.html"},
	}
	got := SortByLanguagePriority(in)

	want := []string{
		// group 0, by language rank: python, jvm, typescript, html, css
		"src/main.py",
		"Main.java",
		"src/app.ts",
		"page.html",
		"style.css",
		// group 1: tests
		"tests/test_main.py",
		// group 2: docs
		"README.md",
	}
	var gotPaths []string
	for _, f := range got {
		gotPaths = append(gotPaths, f.Path)
	}
	if !reflect.DeepEqual(gotPaths, want) {
		t.Errorf("order =\n %q\nwant\n %q", gotPaths, want)
	}
}

// The sort key reads only the path, so re-reviews keep prefix-cache order.
func TestSortIsContentIndependent(t *testing.T) {
	a := []FileReviewData{
		{Path: "b.py", Diff: "x", Content: "one"},
		{Path: "a.py", Diff: "y", Content: "two"},
	}
	b := []FileReviewData{
		{Path: "b.py", Diff: "completely", Content: "different"},
		{Path: "a.py", Diff: "values", Content: "entirely"},
	}
	ga, gb := SortByLanguagePriority(a), SortByLanguagePriority(b)
	if ga[0].Path != "a.py" || gb[0].Path != "a.py" {
		t.Errorf("order %s, %s / %s, %s: want path order whatever the diff or content", ga[0].Path, ga[1].Path, gb[0].Path, gb[1].Path)
	}
}
