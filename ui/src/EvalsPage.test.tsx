import {
  fireEvent,
  render,
  screen,
  waitFor,
  within,
} from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { EvalsPage } from "./EvalsPage";
import type { EvalCase, EvalRun, Evals, EvalTally } from "./api";

const tally: EvalTally = {
  cases: 2,
  deviating: 1,
  seeded: 1,
  caught: 0,
  extra: 3,
  control_extra: 1,
  controls: 1,
  controls_clean: 1,
  false_tasks: 0,
  false_fixed: 0,
  repeated: 0,
  dropped: 0,
  incomplete: 0,
};

const run = (id: string, over: Partial<EvalRun> = {}): EvalRun => ({
  id,
  origin: "shipped",
  date: "2026-11-23",
  number: 1,
  kept_at: null,
  model: "some-model",
  effort: "high",
  version: "",
  corpus: "",
  corpus_state: "not_recorded",
  prompt: "",
  prompt_state: "not_recorded",
  on_release: false,
  selection: false,
  draft: false,
  tools: false,
  seconds: null,
  cost_usd: null,
  cost_per_case_usd: null,
  output_per_case: null,
  tally,
  ...over,
});

const kase = (name: string, over: Partial<EvalCase> = {}): EvalCase => ({
  name,
  in_corpus: true,
  description: `About ${name}`,
  control: false,
  deviates: false,
  incomplete: "",
  seeded: 0,
  caught: 0,
  extra: 0,
  false_tasks: 0,
  false_fixed: [],
  repeated: [],
  expected: [],
  findings: [],
  dropped: [],
  files: [],
  changed: false,
  ...over,
});

const missed = kase("nil-deref", {
  deviates: true,
  seeded: 1,
  expected: [
    {
      id: "x",
      file: "a.go",
      lines: [2, 3],
      why: "It panics",
      found: false,
      miss: "no finding on a.go",
    },
  ],
  files: [
    {
      path: "a.go",
      text: "one\ntwo\nthree\nfour\n",
      is_diff: false,
      marks: [[2, 3]],
    },
  ],
});

const evals = (over: Partial<Evals> = {}): Evals => ({
  corpus: "c",
  prompt: "p",
  default: "here",
  runs: [
    run("here", {
      origin: "instance",
      date: "2026-12-30",
      on_release: true,
      corpus_state: "current",
      prompt_state: "current",
      seconds: 61,
      cost_usd: "1.235",
      tally: { ...tally, cases: 3 },
      tools: true,
    }),
    run("old"),
  ],
  unreadable: [],
  ...over,
});

function serve(list: Evals) {
  vi.stubGlobal(
    "fetch",
    vi.fn(async (url: string) => {
      const path = url.replace("/api/dashboard/", "");
      const body =
        path === "evals"
          ? list
          : {
              run: list.runs[0],
              groups: [
                { kind: "seeded", tally, cases: [missed] },
                {
                  kind: "control",
                  tally: { ...tally, cases: 1, deviating: 0 },
                  cases: [kase("clean-x", { control: true })],
                },
              ],
            };
      return { ok: true, status: 200, json: async () => body };
    }),
  );
}

beforeEach(() => window.history.replaceState({}, "", "/evals"));
afterEach(() => vi.unstubAllGlobals());

describe("EvalsPage", () => {
  it("shows the default run, its figures and only the deviating cases", async () => {
    serve(evals());
    render(<EvalsPage />);
    expect(await screen.findByText("nil-deref")).toBeInTheDocument();
    expect(
      screen.getByText("some-model High, run 1 of 30.12.2026"),
    ).toBeInTheDocument();
    expect(screen.queryByText("clean-x")).toBeNull();
    expect(screen.queryByText(/this release/)).toBeNull();
    const row = screen.getAllByRole("row")[1];
    expect(row).toHaveAttribute("aria-current", "true");
    expect(within(row).getByText("1.24")).toBeInTheDocument();
    expect(within(row).getByText("1m 1s")).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "All" }));
    expect(screen.getByText("clean-x")).toBeInTheDocument();
  });

  it("puts the picked run in the URL and says how it differs", async () => {
    serve(evals());
    render(<EvalsPage />);
    fireEvent.click(await screen.findByText("23.11.2026"));
    expect(window.location.search).toBe("?run=old");
    expect(
      screen.getByText("The run shown did not record its corpus and prompt."),
    ).toBeInTheDocument();
    expect(
      screen.getByRole("link", { name: "Download run.json" }),
    ).toHaveAttribute("href", "/api/dashboard/evals/old/run.json");
    await screen.findByText("nil-deref");
  });

  it("dates a run to the minute and is silent on a selection", async () => {
    const newest = run("newest", {
      origin: "instance",
      date: "2027-01-01",
      // No zone: the same wall time wherever the test runs.
      kept_at: "2027-01-01T12:41:25",
      model: "other-model",
      corpus_state: "current",
      prompt_state: "current",
      selection: true,
    });
    serve(evals({ runs: [newest, ...evals().runs] }));
    render(<EvalsPage />);
    await screen.findByText("nil-deref");
    const [, first, second] = screen.getAllByRole("row");
    expect(second).toHaveAttribute("aria-current", "true");
    expect(within(first).getByText("Selection")).toBeInTheDocument();
    fireEvent.click(first);
    expect(
      screen.getByText(/^other-model High, run 1 of 01\.01\.2027, 12:41/),
    ).toBeInTheDocument();
    expect(screen.queryByText(/the run shown/i)).toBeNull();
    await screen.findByText("nil-deref");
  });

  it("explains a tile behind its (i) and says which way is good", async () => {
    serve(evals());
    const { container } = render(<EvalsPage />);
    await screen.findByText("nil-deref");
    const text = (tile: string) => {
      const button = screen.getByRole("button", { name: `About ${tile}` });
      const id = button.getAttribute("popovertarget")!;
      return container.ownerDocument.getElementById(id)!.textContent;
    };
    expect(text("Controls clean")).toMatch(/Higher is better\.$/);
    for (const tile of ["Extra findings", "Dropped by validation"])
      expect(text(tile)).toMatch(/Lower is better\.$/);
    for (const tile of [
      "False tasks",
      "Wrongly reported fixed",
      "Repeated findings",
    ])
      expect(text(tile)).toMatch(/0 is the goal\.$/);
    expect(text("Output tokens per case")).toMatch(/cheaper, not better\.$/);
  });

  it("shows cost and output per case, a dash where not recorded", async () => {
    const counted = run("counted", {
      cost_usd: "0.079",
      cost_per_case_usd: "0.001362",
      output_per_case: 4321,
    });
    serve(evals({ runs: [counted, run("old")], default: "counted" }));
    render(<EvalsPage />);
    await screen.findByText("nil-deref");
    const [, first, second] = screen.getAllByRole("row");
    expect(within(first).getByText("0.0014")).toBeInTheDocument();
    // The value is next to the label, which also holds the (i).
    const output = () =>
      screen
        .getByRole("button", { name: "About Output tokens per case" })
        .closest("div")!.nextElementSibling;
    expect(output()).toHaveTextContent(/^4.321$/);
    fireEvent.click(second);
    expect(output()).toHaveTextContent(/^—$/);
    await screen.findByText("nil-deref");
  });

  it("filters the table by size and origin, never the run shown", async () => {
    const some = run("some", { origin: "instance", selection: true });
    serve(evals({ runs: [...evals().runs, some] }));
    render(<EvalsPage />);
    await screen.findByText("nil-deref");
    const size = within(screen.getByRole("group", { name: "Cases run" }));
    const origin = within(screen.getByRole("group", { name: "Origin" }));
    const rows = () => screen.queryAllByRole("row").slice(1).length;
    expect(screen.getByText("3 in all")).toBeInTheDocument();

    fireEvent.click(size.getByRole("button", { name: "Full" }));
    expect(rows()).toBe(2);
    fireEvent.click(origin.getByRole("button", { name: "Shipped" }));
    expect(rows()).toBe(1);
    expect(screen.getByText("1 of 3")).toBeInTheDocument();
    expect(window.location.search).toBe("?size=full&origin=shipped");
    // "here" left the table and is still the run below it.
    expect(
      screen.getByText("some-model High, run 1 of 30.12.2026"),
    ).toBeInTheDocument();

    fireEvent.click(size.getByRole("button", { name: "Selection" }));
    expect(rows()).toBe(0);
    expect(
      screen.getByText("No run matches these filters"),
    ).toBeInTheDocument();
    fireEvent.click(size.getByRole("button", { name: "All runs" }));
    fireEvent.click(origin.getByRole("button", { name: "All origins" }));
    expect(rows()).toBe(3);
    expect(window.location.search).toBe("");
  });

  it("reads the filters from the URL and ignores one it does not know", async () => {
    window.history.replaceState({}, "", "/evals?size=nope&origin=instance");
    serve(evals());
    render(<EvalsPage />);
    await screen.findByText("nil-deref");
    expect(screen.getByText("1 of 2")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "All runs" })).toHaveAttribute(
      "aria-pressed",
      "true",
    );
  });

  it("opens a case to its miss and its marked lines", async () => {
    serve(evals());
    const { container } = render(<EvalsPage />);
    const summary = await screen.findByText("nil-deref");
    const details = summary.closest("details")!;
    expect(container.querySelector("pre")).toBeNull();
    details.open = true;
    fireEvent(details, new Event("toggle"));
    await waitFor(() =>
      expect(screen.getByText("No finding on a.go")).toBeInTheDocument(),
    );
    const hits = [...container.querySelectorAll("[data-hit]")];
    expect(hits.map((h) => h.textContent)).toEqual(["2two", "3three"]);
  });

  it("says when the code shown may not be the run's", async () => {
    window.history.replaceState({}, "", "/evals?run=old");
    serve(evals());
    render(<EvalsPage />);
    const details = (await screen.findByText("nil-deref")).closest("details")!;
    details.open = true;
    fireEvent(details, new Event("toggle"));
    expect(
      await screen.findByText(/^The code as this release has it/),
    ).toBeInTheDocument();
  });

  it("names an unknown runand one that does not load", async () => {
    window.history.replaceState({}, "", "/evals?run=nope");
    serve(evals({ unreadable: [{ name: "x.json", reason: "no cases" }] }));
    render(<EvalsPage />);
    expect(await screen.findByText("No such run")).toBeInTheDocument();
    expect(
      screen.getByText("Not readable: x.json (no cases)"),
    ).toBeInTheDocument();
  });
});
