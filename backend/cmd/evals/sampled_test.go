package main

import (
	"context"
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"

	"github.com/trick77/noergler/internal/evals"
	"github.com/trick77/noergler/internal/prompts"
)

// sampledBlob is a three-sample report over the whole corpus from a stub
// that answers every seeded bug every time, built once and without run():
// -mix needs every corpus case in both runs, and through run() each of them
// would cost a token count per sample. The count is a stub; the template is
// the shipped one, so the stub still finds its marks.
var sampledBlob struct {
	once sync.Once
	blob []byte
}

func sampledReport(t *testing.T) string {
	t.Helper()
	sampledBlob.once.Do(func() {
		client, _ := perfectFindings(t)
		count := func(s string) int { return len(s) / 4 }
		// The stub answers a repo case only after reading its file.
		cases, _ := evals.WithTools(testCorpus(t), count)
		s := evals.RunSampled(context.Background(), client, prompts.Review, cases, count, 3, 4, nil)
		s.Model, s.Effort = "some-model", "some-level"
		blob, err := json.Marshal(s)
		if err != nil {
			t.Fatal(err)
		}
		sampledBlob.blob = blob
	})
	if sampledBlob.blob == nil {
		t.Fatal("no sampled report")
	}
	return writeFile(t, string(sampledBlob.blob))
}

func writeFile(t *testing.T, content string) string {
	t.Helper()
	path := filepath.Join(t.TempDir(), "f.json")
	if err := os.WriteFile(path, []byte(content), 0o600); err != nil {
		t.Fatal(err)
	}
	return path
}

// A sampled run is judged by the vote: a reviewer that never finds anything
// is exit 1, and the report, labelled with its pair, is on disk before that
// verdict.
func TestRun_SampledMissIsExitOneAfterTheReportIsWritten(t *testing.T) {
	t.Parallel()
	opt := baseOptions(t, stubClient{})
	opt.only, opt.samples = "nil-deref", 3
	opt.jsonOut = filepath.Join(t.TempDir(), "s.json")
	if missed, err := run(context.Background(), opt); err == nil || !missed {
		t.Fatalf("missed=%v err=%v, want a miss", missed, err)
	}
	blob, err := os.ReadFile(opt.jsonOut)
	if err != nil {
		t.Fatalf("report not written before the verdict: %v", err)
	}
	var got evals.Sampled
	if err := json.Unmarshal(blob, &got); err != nil {
		t.Fatal(err)
	}
	if got.Samples != 3 || got.Model != "some-model" || got.Effort != "some-level" {
		t.Errorf("samples %d, pair %s/%s", got.Samples, got.Model, got.Effort)
	}
}

// -mix needs no gateway: it must work with no credentials and no client.
// The secondary is the same run relabelled, and the labels show each file
// landed in its own role.
func TestRun_MixScoresTwoReportsWithoutAGateway(t *testing.T) {
	t.Parallel()
	primary := sampledReport(t)
	var run2 evals.Sampled
	if err := json.Unmarshal(sampledBlob.blob, &run2); err != nil {
		t.Fatal(err)
	}
	run2.Model = "other-model"
	blob, err := json.Marshal(run2)
	if err != nil {
		t.Fatal(err)
	}
	opt := options{
		mix:        primary + "," + writeFile(t, string(blob)),
		jsonOut:    filepath.Join(t.TempDir(), "mix.json"),
		getenv:     func(string) string { return "" },
		stdout:     &strings.Builder{},
		loadCorpus: loadedCorpus,
	}
	if missed, err := run(context.Background(), opt); err != nil || missed {
		t.Fatalf("missed=%v err=%v", missed, err)
	}
	if blob, err = os.ReadFile(opt.jsonOut); err != nil {
		t.Fatal(err)
	}
	var got evals.Mixed
	if err := json.Unmarshal(blob, &got); err != nil {
		t.Fatal(err)
	}
	if len(got.Views) != 3 || got.Seeded == 0 {
		t.Errorf("mixed report: %d view(s), %d seeded", len(got.Views), got.Seeded)
	}
	if !strings.HasPrefix(got.Primary, "some-model ") || !strings.HasPrefix(got.Secondary, "other-model ") {
		t.Errorf("primary %q, secondary %q: each file must keep its role", got.Primary, got.Secondary)
	}
}

// -rescore scores a finished report again from its own samples, with no
// gateway and no credentials.
func TestRun_RescoreReadsOnlyTheReport(t *testing.T) {
	t.Parallel()
	opt := options{
		rescore:    sampledReport(t),
		jsonOut:    filepath.Join(t.TempDir(), "again.json"),
		getenv:     func(string) string { return "" },
		stdout:     &strings.Builder{},
		loadCorpus: loadedCorpus,
	}
	if missed, err := run(context.Background(), opt); err != nil || missed {
		t.Fatalf("missed=%v err=%v", missed, err)
	}
	if out := opt.stdout.(*strings.Builder).String(); !strings.Contains(out, evals.ViewTiered3) {
		t.Errorf("stdout carries no views:\n%s", out)
	}
	if _, err := os.Stat(opt.jsonOut); err != nil {
		t.Errorf("rescored report not written: %v", err)
	}
}

// -confirm consolidates a finished report with one more call per group, on
// the client this run builds, and writes its own report.
func TestRun_ConfirmConsolidatesASampledReport(t *testing.T) {
	t.Parallel()
	client, _ := perfectFindings(t)
	// Findings only: a confirmed report, like a sampled one, does not score
	// screenshot lines.
	seeded := 0
	for _, c := range smallCases(t) {
		seeded += len(c.Expected)
	}
	opt := smallOptions(t, client)
	opt.confirm = sampledReport(t)
	opt.consolidatePath = "../../internal/evals/briefs/merge.txt"
	opt.jsonOut = filepath.Join(t.TempDir(), "c.json")
	if missed, err := run(context.Background(), opt); err != nil || missed {
		t.Fatalf("missed=%v err=%v", missed, err)
	}
	blob, err := os.ReadFile(opt.jsonOut)
	if err != nil {
		t.Fatal(err)
	}
	var got evals.Confirmed
	if err := json.Unmarshal(blob, &got); err != nil {
		t.Fatal(err)
	}
	if got.Seeded != seeded || got.Confirmer == "" || got.Groups != 1 {
		t.Errorf("seeded %d, confirmer %q, groups %d", got.Seeded, got.Confirmer, got.Groups)
	}
	for _, v := range got.Views {
		if v.AllCaught != 1 || v.ControlsClean != 1 {
			t.Errorf("%s: all-caught %.2f, controls clean %.2f on a perfect reviewer", v.Name, v.AllCaught, v.ControlsClean)
		}
	}
}
