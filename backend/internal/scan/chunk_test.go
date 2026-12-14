package scan

import (
	"context"
	"errors"
	"fmt"
	"slices"
	"strings"
	"testing"

	"github.com/trick77/noergler/internal/bitbucket"
	"github.com/trick77/noergler/internal/diff"
	"github.com/trick77/noergler/internal/inference"
)

// bytesCount is the token count the tests use: one token per byte.
func bytesCount(s string) int { return len(s) }

// numbered is a file of n lines "0001\n".."nnnn\n", 5 bytes each.
func numbered(n int) string {
	var b strings.Builder
	for i := 1; i <= n; i++ {
		fmt.Fprintf(&b, "%04d\n", i)
	}
	return b.String()
}

// mapReader serves files from a map; an error value wins over content.
func mapReader(files map[string]string, errs map[string]error) Reader {
	return func(ctx context.Context, path string) (string, error) {
		if err := ctx.Err(); err != nil {
			return "", err
		}
		if err := errs[path]; err != nil {
			return "", err
		}
		c, ok := files[path]
		if !ok {
			return "", &bitbucket.StatusError{Status: 404}
		}
		return c, nil
	}
}

func sortedKeys(files map[string]string) []string {
	var out []string
	for p := range files {
		out = append(out, p)
	}
	slices.Sort(out)
	return out
}

type fileView struct {
	path  string
	start int
	first string // first line, without newline
	lines int
}

func view(c Chunk) []fileView {
	var out []fileView
	for _, f := range c.Files {
		ls := splitLines(f.Content)
		out = append(out, fileView{f.Path, f.StartLine, strings.TrimSuffix(ls[0], "\n"), len(ls)})
	}
	return out
}

func TestPaths(t *testing.T) {
	got := Paths([]string{"b.go", "B.go", "a/b.go", "a-b.go", "x.json", "package-lock.json",
		"a.go", "a.go", "", "logo.png"})
	want := []string{"B.go", "a-b.go", "a.go", "a/b.go", "b.go"}
	if !slices.Equal(got, want) {
		t.Errorf("Paths = %q, want %q", got, want)
	}
}

func TestBuild(t *testing.T) {
	ten := "123456789\n"
	tests := []struct {
		name     string
		files    map[string]string
		errs     map[string]error
		cur      Cursor
		budget   int
		maxFiles int
		want     []fileView
		next     Cursor
		done     bool
		scanned  int
		skipped  []Skipped
		tokens   int
	}{
		{
			name:   "greedy fill closes at the file that does not fit",
			files:  map[string]string{"a.go": ten, "b.go": ten, "c.go": ten},
			budget: 25,
			want:   []fileView{{"a.go", 1, "123456789", 1}, {"b.go", 1, "123456789", 1}},
			next:   Cursor{"c.go", 1}, scanned: 2, tokens: 20,
		},
		{
			name:   "exact fit",
			files:  map[string]string{"a.go": ten, "b.go": ten},
			budget: 20,
			want:   []fileView{{"a.go", 1, "123456789", 1}, {"b.go", 1, "123456789", 1}},
			done:   true, scanned: 2, tokens: 20,
		},
		{
			name:   "big file closes a non-empty chunk",
			files:  map[string]string{"a.go": ten, "big.go": numbered(200)},
			budget: 250,
			want:   []fileView{{"a.go", 1, "123456789", 1}},
			next:   Cursor{"big.go", 1}, scanned: 1, tokens: 10,
		},
		{
			name:   "big file first window",
			files:  map[string]string{"big.go": numbered(200), "z.go": ten},
			budget: 250,
			want:   []fileView{{"big.go", 1, "0001", 50}},
			next:   Cursor{"big.go", 11}, tokens: 250,
		},
		{
			name:   "big file middle window repeats 40 lines",
			files:  map[string]string{"big.go": numbered(200), "z.go": ten},
			cur:    Cursor{"big.go", 11},
			budget: 250,
			want:   []fileView{{"big.go", 11, "0011", 50}},
			next:   Cursor{"big.go", 21}, tokens: 250,
		},
		{
			name:   "big file last window holds only itself",
			files:  map[string]string{"big.go": numbered(200), "z.go": ten},
			cur:    Cursor{"big.go", 171},
			budget: 250,
			want:   []fileView{{"big.go", 171, "0171", 30}},
			next:   Cursor{"z.go", 1}, scanned: 1, tokens: 150,
		},
		{
			name:   "last window of the last file is done",
			files:  map[string]string{"big.go": numbered(200)},
			cur:    Cursor{"big.go", 171},
			budget: 250,
			want:   []fileView{{"big.go", 171, "0171", 30}},
			done:   true, scanned: 1, tokens: 150,
		},
		{
			name:   "tiny windows advance without overlap",
			files:  map[string]string{"big.go": numbered(200)},
			cur:    Cursor{"big.go", 21},
			budget: 100,
			want:   []fileView{{"big.go", 21, "0021", 20}},
			next:   Cursor{"big.go", 41}, tokens: 100,
		},
		{
			name:   "line too long skips the whole file",
			files:  map[string]string{"long.go": "short\n" + strings.Repeat("x", 300) + "\n", "z.go": ten},
			budget: 250,
			want:   []fileView{{"z.go", 1, "123456789", 1}},
			done:   true, scanned: 1, tokens: 10,
			skipped: []Skipped{{"long.go", SkipLineTooLong}},
		},
		{
			name: "every skip reason",
			files: map[string]string{
				"a.go": ten, "bin.go": "ab\x00cd\n", "utf.go": "ok\xff\n", "z.go": ten,
			},
			errs: map[string]error{
				"huge.go": fmt.Errorf("wrapped: %w", &bitbucket.ContentTooLarge{What: "huge.go", Limit: 1}),
				"gone.go": fmt.Errorf("wrapped: %w", &bitbucket.StatusError{Status: 404}),
			},
			budget: 100,
			want:   []fileView{{"a.go", 1, "123456789", 1}, {"z.go", 1, "123456789", 1}},
			done:   true, scanned: 2, tokens: 20,
			skipped: []Skipped{
				{"bin.go", SkipBinary}, {"gone.go", SkipGone}, {"huge.go", SkipTooLarge}, {"utf.go", SkipInvalidUTF8},
			},
		},
		{
			name:   "empty file counts as scanned",
			files:  map[string]string{"a.go": "", "b.go": ten},
			budget: 100,
			want:   []fileView{{"b.go", 1, "123456789", 1}},
			done:   true, scanned: 2, tokens: 10,
		},
		{
			name:     "maxFiles closes the chunk with budget left",
			files:    map[string]string{"a.go": ten, "b.go": ten, "c.go": ten},
			errs:     map[string]error{"0.go": &bitbucket.StatusError{Status: 404}},
			budget:   100,
			maxFiles: 2,
			want:     []fileView{{"a.go", 1, "123456789", 1}},
			next:     Cursor{"b.go", 1}, scanned: 1, tokens: 10,
			skipped: []Skipped{{"0.go", SkipGone}},
		},
		{
			name:   "vanished cursor path continues at the next path, line 1",
			files:  map[string]string{"a.go": ten, "c.go": numbered(3)},
			cur:    Cursor{"b.go", 7},
			budget: 100,
			want:   []fileView{{"c.go", 1, "0001", 3}},
			done:   true, scanned: 1, tokens: 15,
		},
		{
			name:   "cursor past the last path",
			files:  map[string]string{"a.go": ten},
			cur:    Cursor{"b.go", 1},
			budget: 100,
			done:   true,
		},
		{
			name:   "empty repo",
			files:  map[string]string{},
			budget: 100,
			done:   true,
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			paths := sortedKeys(tt.files)
			for p := range tt.errs {
				paths = append(paths, p)
			}
			paths = Paths(paths)
			ch, err := Build(context.Background(), paths, tt.cur, tt.budget, RawCost(bytesCount), mapReader(tt.files, tt.errs), tt.maxFiles)
			if err != nil {
				t.Fatal(err)
			}
			if got := view(ch); !slices.Equal(got, tt.want) {
				t.Errorf("files = %+v, want %+v", got, tt.want)
			}
			if ch.Next != tt.next || ch.Done != tt.done {
				t.Errorf("next = %+v done = %v, want %+v %v", ch.Next, ch.Done, tt.next, tt.done)
			}
			if ch.Scanned != tt.scanned || ch.Tokens != tt.tokens {
				t.Errorf("scanned = %d tokens = %d, want %d %d", ch.Scanned, ch.Tokens, tt.scanned, tt.tokens)
			}
			if !slices.Equal(ch.Skipped, tt.skipped) {
				t.Errorf("skipped = %v, want %v", ch.Skipped, tt.skipped)
			}
		})
	}
}

func TestBuild_errors(t *testing.T) {
	files := map[string]string{"a.go": "x\n", "b.go": "y\n"}
	paths := sortedKeys(files)

	boom := &bitbucket.StatusError{Status: 500}
	_, err := Build(context.Background(), paths, Cursor{}, 100, RawCost(bytesCount),
		mapReader(files, map[string]error{"b.go": boom}), 0)
	if !errors.Is(err, boom) {
		t.Errorf("err = %v, want %v", err, boom)
	}

	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	_, err = Build(ctx, paths, Cursor{}, 100, RawCost(bytesCount), mapReader(files, nil), 0)
	if !errors.Is(err, context.Canceled) {
		t.Errorf("err = %v, want context.Canceled", err)
	}

	// ctx ends during the first read: nothing read, the error.
	ctx, cancel = context.WithCancel(context.Background())
	_, err = Build(ctx, paths, Cursor{}, 100, RawCost(bytesCount), func(ctx context.Context, _ string) (string, error) {
		cancel()
		return "", ctx.Err()
	}, 0)
	if !errors.Is(err, context.Canceled) {
		t.Errorf("err = %v, want context.Canceled", err)
	}

	// ctx ends during the second read: a.go is the chunk, b.go is next.
	ctx, cancel = context.WithCancel(context.Background())
	reads := 0
	ch, err := Build(ctx, paths, Cursor{}, 100, RawCost(bytesCount), func(ctx context.Context, p string) (string, error) {
		if reads++; reads == 2 {
			cancel()
			return "", ctx.Err()
		}
		return files[p], nil
	}, 0)
	if err != nil || !ch.Cut || ch.Done || ch.Next != (Cursor{"b.go", 1}) || ch.Scanned != 1 || len(ch.Files) != 1 {
		t.Errorf("cut chunk = %+v, %v", ch, err)
	}

	_, err = Build(context.Background(), paths, Cursor{}, 100, RawCost(bytesCount),
		mapReader(files, map[string]error{"a.go": context.DeadlineExceeded}), 0)
	if !errors.Is(err, context.DeadlineExceeded) {
		t.Errorf("err = %v, want context.DeadlineExceeded", err)
	}
}

// TestBuild_countIsLinear: splitting a 1 MiB file counts each line once
// per call, not every prefix.
func TestBuild_countIsLinear(t *testing.T) {
	content := numbered(9999) + strings.Repeat("abcdefghi\n", 100_000)
	lines := len(splitLines(content))
	calls := 0
	count := func(s string) int { calls++; return len(s) }
	read := mapReader(map[string]string{"big.go": content}, nil)
	ch, err := Build(context.Background(), []string{"big.go"}, Cursor{"big.go", 500}, 4096, RawCost(count), read, 0)
	if err != nil {
		t.Fatal(err)
	}
	if calls > lines {
		t.Errorf("count called %d times for %d lines", calls, lines)
	}
	if len(ch.Files) != 1 || ch.Files[0].StartLine != 500 {
		t.Errorf("files = %+v", view(ch))
	}
}

// RenderedCost's pieces are what RenderScanFiles writes: a window's heading
// and lines add up to its block, the blank line before it included.
func TestRenderedCost_matchesRender(t *testing.T) {
	content := "a\r\n" + strings.Repeat("b\n", 99_998) + "last"
	ls := splitLines(content)
	start := 99_990
	var b strings.Builder
	b.WriteString(renderedHead("x/y.go"))
	for k := start; k <= len(ls); k++ {
		b.WriteString(renderedLine(k, ls[k-1]))
	}
	window := strings.Join(ls[start-1:], "")
	if want := "\n" + inference.RenderScanFiles([]diff.WholeFile{{Path: "x/y.go", Content: window, StartLine: start}}); b.String() != want {
		t.Errorf("pieces:\n%q\nwant\n%q", b.String(), want)
	}
	first := renderedHead("x/y.go") + renderedLine(1, ls[0])
	if want := "\n" + inference.RenderScanFiles([]diff.WholeFile{{Path: "x/y.go", Content: ls[0], StartLine: 1}}); first != want {
		t.Errorf("first line = %q, want %q", first, want)
	}
}

// With RenderedCost a chunk's rendered block never passes the budget, even
// with one-character lines, where the gutter outweighs the code.
func TestBuild_renderedFitsBudget(t *testing.T) {
	files, errs, paths := repoFixture()
	files["src/short.go"] = strings.Repeat("x\n", 3000)
	paths = Paths(append(paths, "src/short.go"))
	read := mapReader(files, errs)
	for _, budget := range []int{200, 1000, 5000} {
		cur := Cursor{}
		for range 10_000 {
			ch, err := Build(context.Background(), paths, cur, budget, RenderedCost(bytesCount), read, 0)
			if err != nil {
				t.Fatal(err)
			}
			if len(ch.Files) > 0 {
				rendered := len(inference.RenderScanFiles(ch.Files))
				if rendered >= ch.Tokens || ch.Tokens > budget {
					t.Fatalf("budget %d at %+v: rendered %d bytes, counted %d", budget, cur, rendered, ch.Tokens)
				}
			}
			if ch.Done {
				break
			}
			cur = ch.Next
		}
	}
}

// repoFixture is a repo with small files, empty files, every skip reason
// and big files that split into overlapping and tiny windows.
func repoFixture() (map[string]string, map[string]error, []string) {
	files := map[string]string{}
	for i := range 30 {
		files[fmt.Sprintf("src/f%02d.go", i)] = numbered(1 + (i*7)%23)
	}
	files["src/big.go"] = numbered(333)
	files["src/huge.go"] = numbered(1200)
	files["src/empty.go"] = ""
	files["src/bin.go"] = "a\x00b\n"
	files["src/utf.go"] = "a\xffb\n"
	files["src/long.go"] = "ok\n" + strings.Repeat("y", 500) + "\n"
	errs := map[string]error{"src/huge2.go": &bitbucket.ContentTooLarge{What: "x", Limit: 1}}
	all := append(sortedKeys(files), "src/huge2.go", "src/gone.go", "README.json")
	return files, errs, Paths(all)
}

func walk(t *testing.T, paths []string, budget, maxFiles int, read Reader) []Chunk {
	t.Helper()
	var out []Chunk
	cur := Cursor{}
	for range 10_000 {
		ch, err := Build(context.Background(), paths, cur, budget, RawCost(bytesCount), read, maxFiles)
		if err != nil {
			t.Fatal(err)
		}
		out = append(out, ch)
		if ch.Done {
			return out
		}
		if ch.Next == cur {
			t.Fatalf("no progress at %+v", cur)
		}
		cur = ch.Next
	}
	t.Fatal("walk did not finish")
	return nil
}

func TestBuild_resume(t *testing.T) {
	files, errs, paths := repoFixture()
	for _, budget := range []int{60, 150, 250, 600} {
		for _, maxFiles := range []int{0, 3} {
			t.Run(fmt.Sprintf("budget=%d/maxFiles=%d", budget, maxFiles), func(t *testing.T) {
				read := mapReader(files, errs)
				straight := walk(t, paths, budget, maxFiles, read)

				// Restart before every chunk: each call fails once (a
				// crash after some reads), then a fresh call from the same
				// cursor goes through.
				var restarted []Chunk
				cur := Cursor{}
				for {
					calls := 0
					flaky := func(ctx context.Context, p string) (string, error) {
						calls++
						if calls == 2 {
							return "", errors.New("restart")
						}
						return read(ctx, p)
					}
					// Fails unless the chunk needs fewer than two reads.
					_, _ = Build(context.Background(), paths, cur, budget, RawCost(bytesCount), flaky, maxFiles)
					ch, err := Build(context.Background(), paths, cur, budget, RawCost(bytesCount), read, maxFiles)
					if err != nil {
						t.Fatal(err)
					}
					restarted = append(restarted, ch)
					if ch.Done {
						break
					}
					cur = ch.Next
				}
				if len(restarted) != len(straight) {
					t.Fatalf("restarted walk has %d chunks, straight %d", len(restarted), len(straight))
				}
				for i := range straight {
					if fmt.Sprintf("%+v", restarted[i]) != fmt.Sprintf("%+v", straight[i]) {
						t.Fatalf("chunk %d differs after restart:\n%+v\n%+v", i, restarted[i], straight[i])
					}
				}

				// Every line of every scanned file is in some chunk; the
				// skipped files are reported and never shown.
				seen := map[string]map[int]bool{}
				skipped := map[string]string{}
				scanned := 0
				for _, ch := range straight {
					scanned += ch.Scanned
					for _, s := range ch.Skipped {
						skipped[s.Path] = s.Reason
					}
					for _, f := range ch.Files {
						if f.StartLine < 1 {
							t.Fatalf("%s: StartLine %d", f.Path, f.StartLine)
						}
						if seen[f.Path] == nil {
							seen[f.Path] = map[int]bool{}
						}
						want := splitLines(files[f.Path])
						for k, l := range splitLines(f.Content) {
							n := f.StartLine + k
							if want[n-1] != l {
								t.Fatalf("%s:%d = %q, want %q", f.Path, n, l, want[n-1])
							}
							seen[f.Path][n] = true
						}
					}
				}
				wantSkipped := map[string]string{
					"src/bin.go": SkipBinary, "src/utf.go": SkipInvalidUTF8, "src/long.go": SkipLineTooLong,
					"src/huge2.go": SkipTooLarge, "src/gone.go": SkipGone,
				}
				if budget < 500 {
					if fmt.Sprint(skipped) != fmt.Sprint(wantSkipped) {
						t.Errorf("skipped = %v, want %v", skipped, wantSkipped)
					}
				}
				for p, c := range files {
					if _, ok := skipped[p]; ok || c == "" {
						continue
					}
					for n := 1; n <= len(splitLines(c)); n++ {
						if !seen[p][n] {
							t.Fatalf("%s:%d never shown", p, n)
						}
					}
				}
				if want := len(paths) - len(skipped); scanned != want {
					t.Errorf("scanned = %d, want %d", scanned, want)
				}
			})
		}
	}
}

// A read budget running out mid-chunk cuts the chunk short at the first
// file not read. The cut moves later chunk boundaries, but the walk still
// shows every line of every scanned file and skips none of them.
func TestBuild_cutAtDeadline(t *testing.T) {
	files, errs, paths := repoFixture()
	for _, budget := range []int{60, 150, 600} {
		for _, every := range []int{2, 3, 5} {
			t.Run(fmt.Sprintf("budget=%d/cutAtRead=%d", budget, every), func(t *testing.T) {
				read := mapReader(files, errs)
				seen := map[string]map[int]bool{}
				skipped := map[string]bool{}
				scanned, cuts := 0, 0
				cur := Cursor{}
				for n := 0; ; n++ {
					if n > 10_000 {
						t.Fatal("walk did not finish")
					}
					ctx, cancel := context.WithCancel(context.Background())
					reads := 0
					ch, err := Build(ctx, paths, cur, budget, RawCost(bytesCount), func(ctx context.Context, p string) (string, error) {
						if reads++; reads == every {
							cancel() // the deadline, hit during this read
							return "", ctx.Err()
						}
						return read(ctx, p)
					}, 0)
					cancel()
					if err != nil {
						t.Fatal(err)
					}
					if ch.Cut {
						cuts++
					}
					scanned += ch.Scanned
					for _, s := range ch.Skipped {
						skipped[s.Path] = true
					}
					for _, f := range ch.Files {
						if seen[f.Path] == nil {
							seen[f.Path] = map[int]bool{}
						}
						for k := range splitLines(f.Content) {
							seen[f.Path][f.StartLine+k] = true
						}
					}
					if ch.Done {
						break
					}
					if ch.Next == cur {
						t.Fatalf("no progress at %+v", cur)
					}
					cur = ch.Next
				}
				if cuts == 0 {
					t.Fatal("no chunk was cut")
				}
				for p, c := range files {
					if skipped[p] || c == "" {
						continue
					}
					for n := 1; n <= len(splitLines(c)); n++ {
						if !seen[p][n] {
							t.Fatalf("%s:%d never shown", p, n)
						}
					}
				}
				if want := len(paths) - len(skipped); scanned != want {
					t.Errorf("scanned = %d, want %d", scanned, want)
				}
				if budget < 500 && len(skipped) != 5 {
					t.Errorf("skipped = %v, want the fixture's five", skipped)
				}
			})
		}
	}
}
