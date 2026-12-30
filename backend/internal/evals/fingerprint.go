package evals

import (
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"io/fs"
	"sync"
)

// CorpusVersion is a fingerprint of the embedded review corpus, screenshots
// included: any edit of a case is another version. The revision in
// results/README.md is the readable label, this is what decides whether two
// runs had the same cases.
var CorpusVersion = sync.OnceValue(func() string {
	h := sha256.New()
	for _, src := range []struct {
		fsys    fs.FS
		pattern string
	}{{corpusFS, "corpus/*.json"}, {screenshotFS, "corpus/screenshots/*.png"}} {
		names, err := fs.Glob(src.fsys, src.pattern)
		if err != nil {
			panic(err) // unreachable: the pattern is a constant
		}
		for _, name := range names { // sorted, as Glob reads a directory
			raw, err := fs.ReadFile(src.fsys, name)
			if err != nil {
				panic(err) // unreachable: the file is embedded
			}
			_, _ = fmt.Fprintf(h, "%s\x00%d\x00", name, len(raw))
			_, _ = h.Write(raw)
		}
	}
	return hex.EncodeToString(h.Sum(nil))[:10]
})

// PromptVersion is a fingerprint of a review prompt template, the only
// prompt a series run scores.
func PromptVersion(template string) string {
	sum := sha256.Sum256([]byte(template))
	return hex.EncodeToString(sum[:])[:10]
}
