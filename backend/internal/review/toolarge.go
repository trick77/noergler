package review

import (
	"context"
	"sort"

	"github.com/trick77/noergler/internal/bitbucket"
	"github.com/trick77/noergler/internal/diff"
	"github.com/trick77/ship/kit/logging"
)

// tooLargeFile is one file of an over-cap PR as the log reports it.
type tooLargeFile struct {
	path string
	size int  // bytes in the truncated head; 0 when the file lies past the cap
	seen bool // size is known, i.e. the file was inside the head
	// short marks the head's final file, cut mid-diff by the cap, so its
	// size is a lower bound.
	short      bool
	reviewable bool
}

// logRecord is one log line: its message and key-value pairs.
type logRecord struct {
	msg  string
	args []any
}

// tooLargeReport lists every file of a PR whose diff blew the byte cap, each
// marked reviewable or not, so the operator can tell from the log alone
// whether the PR held anything worth reviewing.
//
// The cap trips at the socket, before the diff is split into files, so nothing
// downstream can answer that. Two sources are combined:
//
//   - head: the bytes that did arrive, which carry per-file sizes. Only the
//     first Limit bytes, so on a 19.8 MB diff it covers roughly half the PR.
//   - paths: the full file list from `/changes`, which reaches past the cap
//     but carries no sizes. Empty when that call failed, and then the report
//     covers the head alone and says so.
//
// reviewable is what the review WOULD have done: true means the file would
// have gone to the model, false that the skip lists would have dropped it.
// The PR is skipped either way. A file without size_bytes lies past the cap.
//
// Returns nil when nothing can be reported. Otherwise one record per file,
// plus a totals record: the log is one JSON object per line, and a blob over
// all files could not be searched by file.
func tooLargeReport(head []byte, limit int, paths []string) []logRecord {
	files := headFiles(head)

	// Files past the cap are known by path only. Merge on path so a file the
	// head already sized is not listed twice.
	seen := make(map[string]bool, len(files))
	for _, f := range files {
		seen[f.path] = true
	}
	for _, p := range paths {
		if seen[p] {
			continue
		}
		files = append(files, tooLargeFile{path: p, reviewable: diff.PathIsReviewable(p)})
	}
	if len(files) == 0 {
		return nil
	}

	// Reviewable first: that is what the operator is looking for, and on a
	// fixture-heavy PR it would otherwise sort to the bottom. Then by size
	// descending, which names the file that blew the cap.
	sort.SliceStable(files, func(i, j int) bool {
		if files[i].reviewable != files[j].reviewable {
			return files[i].reviewable
		}
		return files[i].size > files[j].size
	})

	out := make([]logRecord, 0, len(files)+2)
	var reviewed, filtered, reviewedBytes, filteredBytes int
	for _, f := range files {
		args := []any{"file", f.path, "reviewable", f.reviewable}
		if f.seen {
			args = append(args, "size_bytes", f.size)
			if f.short {
				args = append(args, "size_cut", true)
			}
		}
		out = append(out, logRecord{"file of the too large diff", args})
		if f.reviewable {
			reviewed++
			reviewedBytes += f.size
		} else {
			filtered++
			filteredBytes += f.size
		}
	}

	// len(head) == limit whenever a head exists (it is buf[:max]), so the two
	// scopes quote the same number.
	msg := "files counted in the head of the too large diff"
	if len(paths) > 0 {
		msg = "files counted in the PR of the too large diff"
	}
	args := []any{"files", len(files), "reviewable_files", reviewed, "filtered_files", filtered, "limit_bytes", limit}
	// Byte totals only when something was actually sized. With every file past
	// the cap they would both read 0, which looks like a bug rather than the
	// absence of a measurement.
	if reviewedBytes+filteredBytes > 0 {
		args = append(args, "reviewable_bytes", reviewedBytes, "filtered_bytes", filteredBytes)
	}
	out = append(out, logRecord{msg, args})
	if reviewed == 0 {
		out = append(out, logRecord{"no reviewable files: every file would have been filtered", nil})
	}
	return out
}

// headFiles parses the arrived prefix of an over-cap diff into per-file sizes.
func headFiles(head []byte) []tooLargeFile {
	if len(head) == 0 {
		return nil
	}
	parts := diff.SplitByFile(string(head))
	var files []tooLargeFile
	for i, part := range parts {
		path := diff.ExtractPath(part)
		if path == "" {
			// Preamble before the first `diff --git `, per SplitByFile.
			continue
		}
		files = append(files, tooLargeFile{
			path: path,
			size: len(part),
			seen: true,
			// The head's final file is cut mid-diff by the cap. It is kept,
			// marked ">=", because dropping it would report nothing at all in
			// the likeliest case: one bundle or fixture big enough to fill the
			// head by itself.
			short: i == len(parts)-1,
			// Full diff text available, so the stronger check applies: it also
			// catches binary markers and extensions the path regex misses.
			reviewable: diff.IsReviewable(part),
		})
	}
	return files
}

// logDiffTooLarge reports a PR diff that exceeded its byte cap: the error, then
// every file the PR touched with its reviewable status.
//
// The file list needs `/changes`, because the head stops at the cap. That call
// is best-effort: this is already a failure path and must not become a second
// one, so a failure degrades to the head-only report and says why.
func (r *Reviewer) logDiffTooLarge(ctx context.Context, project, repo string, prID int, err error, tooLarge *bitbucket.ContentTooLarge) {
	r.log.WarnContext(ctx, "PR diff too large, skipping review", logging.Err(err))

	paths, changesErr := r.bitbucket.FetchPRChanges(ctx, project, repo, prID)
	if changesErr != nil {
		r.log.WarnContext(ctx, "full file list unavailable, reporting the head of the diff only",
			"limit_bytes", tooLarge.Limit, logging.Err(changesErr))
		paths = nil
	}

	for _, rec := range tooLargeReport(tooLarge.Head, tooLarge.Limit, paths) {
		r.log.WarnContext(ctx, rec.msg, rec.args...)
	}
}
