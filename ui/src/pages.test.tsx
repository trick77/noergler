import {
  fireEvent,
  render,
  screen,
  waitFor,
  within,
} from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { FaqPage } from "./FaqPage";
import { LivePage } from "./LivePage";
import { FindingOutcomes, MetricsPage } from "./MetricsPage";
import { RunsPage } from "./RunsPage";
import { TeamsPage } from "./TeamsPage";
import type { Live, Metrics, Run, SecurityScan, Team } from "./api";
import i18n from "./i18n";

/** serve answers each dashboard path from a table, so a page under test
 *  fetches exactly what it would in the browser. */
function serve(table: Record<string, unknown>) {
  vi.stubGlobal(
    "fetch",
    vi.fn(async (url: string) => {
      const path = url.replace("/api/dashboard/", "").split("?")[0];
      if (!(path in table)) {
        return { ok: false, status: 500, json: async () => ({}) };
      }
      return { ok: true, status: 200, json: async () => table[path] };
    }),
  );
}

const live: Live = {
  pool_capacity: 6,
  pool_per_team: 2,
  staged: 2,
  depth: 1,
  running: [
    {
      tag: "PAY/ledger#1",
      team: "payments",
      team_name: "Payments",
      kind: "review",
      since: new Date().toISOString(),
    },
  ],
  waiting: [
    {
      tag: "PAY/ledger#2",
      team: "payments",
      team_name: "Payments",
      since: new Date().toISOString(),
    },
  ],
  // Only teams that have run: the server leaves out disabled and idle ones.
  // Named so that name order (Ausgaben, Mobile, Search) and last-run order
  // (Search, Mobile, Ausgaben) differ: the page's own sort has to put them
  // right.
  teams: [
    {
      slug: "payments",
      name: "Ausgaben",
      prs: 4,
      last_reviewed: new Date(Date.now() - 600_000).toISOString(),
      last_run: new Date(Date.now() - 600_000).toISOString(),
      last_outcome: "ok",
    },
    // Failed and never reviewed: last run set, last reviewed "never".
    {
      slug: "mobile",
      name: "Mobile",
      prs: 1,
      last_reviewed: null,
      last_run: new Date(Date.now() - 300_000).toISOString(),
      last_outcome: "timed_out",
    },
    // A skip newer than its last success: the case one time for both hid.
    {
      slug: "search",
      name: "Search",
      prs: 2,
      last_reviewed: new Date(Date.now() - 7_200_000).toISOString(),
      last_run: new Date(Date.now() - 60_000).toISOString(),
      last_outcome: "skipped",
      last_reason: "head_unchanged",
      last_reason_label: "HEAD unchanged since last review",
    },
  ],
  bitbucket_url: "https://bitbucket.example.com",
};

const metrics: Metrics = {
  since: "2026-09-01T00:00:00",
  until: "2026-10-01T00:00:00",
  window: "month",
  lead_since: "2026-08-26T00:00:00",
  totals: {
    runs: 12,
    prompt_tokens: 1000,
    cached_tokens: 0,
    completion_tokens: 100,
    findings_posted: 5,
    cost_usd: "1.250",
    unpriced_runs: 3,
    lines_added: 1200,
    lines_removed: 340,
    lines_uncounted_runs: 0,
  },
  prs: { reviewed: 4, seen: 7 },
  by_team: [
    {
      team: "payments",
      team_name: "Payments",
      runs: 12,
      prompt_tokens: 1000,
      cached_tokens: 0,
      completion_tokens: 100,
      findings_posted: 5,
      cost_usd: "1.250",
      unpriced_runs: 3,
      lines_added: 1200,
      lines_removed: 340,
      lines_uncounted_runs: 0,
      fixes: {
        requested: 5,
        committed: 3,
        outcomes: [
          { outcome: "committed", count: 3 },
          { outcome: "no_write", count: 2 },
        ],
      },
      tasks: 1,
      engagements: 4,
    },
  ],
  daily: [
    {
      day: "2026-09-02",
      team: "payments",
      runs: 2,
      findings_posted: 5,
      cost_usd: "0.500",
      unpriced_runs: 0,
      lines: 1540,
    },
  ],
  daily_attempts: [
    { day: "2026-09-02", outcome: "ok", count: 2 },
    { day: "2026-09-02", outcome: "skipped", count: 4 },
  ],
  breakdown: [
    { outcome: "ok", count: 2 },
    {
      outcome: "skipped",
      reason: "head_unchanged",
      label: "HEAD unchanged since last review",
      count: 4,
    },
    { outcome: "error", count: 1 },
  ],
  activity_daily: [
    { day: "2026-09-02", team: "payments", kind: "finding", count: 5 },
    { day: "2026-09-02", team: "payments", kind: "task", count: 1 },
    { day: "2026-09-02", team: "payments", kind: "fix_committed", count: 3 },
    { day: "2026-09-02", team: "payments", kind: "fix_other", count: 2 },
    { day: "2026-09-02", team: "payments", kind: "engagement", count: 4 },
  ],
};

beforeEach(() => {
  vi.useFakeTimers({ shouldAdvanceTime: true });
});
afterEach(() => {
  vi.useRealTimers();
  vi.unstubAllGlobals();
  vi.unstubAllEnvs();
});

describe("LivePage", () => {
  it("draws the whole pool, not just what is running", async () => {
    serve({ live });
    render(<LivePage />);

    // Six slots, because the pool is six wide: a panel showing one row per
    // running review would report a parallel instance as serial.
    const slots = await screen.findByLabelText("2 of 6 slots busy");
    expect(slots.children).toHaveLength(6);
    expect(await screen.findByText("PAY/ledger#1")).toBeDefined();
    expect(await screen.findByText("PAY/ledger#2")).toBeDefined();
  });

  // A security scan is a live item with no pull request behind it.
  it("shows a running scan as plain text, no link", async () => {
    serve({
      live: {
        ...live,
        running: [{ ...live.running[0], tag: "PLAT/svc#scan" }],
        waiting: [{ ...live.waiting[0], tag: "platform#scan" }],
      },
    });
    render(<LivePage />);

    const scan = await screen.findByText("PLAT/svc#scan");
    expect(scan.closest("a")).toBeNull();
    expect(screen.getByText("platform#scan").closest("a")).toBeNull();
  });

  // Most recently run first, skips and failures included: the page answers
  // "what is happening", so a team that ran a minute ago outranks one whose
  // name starts with an A.
  it("orders teams by last run, not by name", async () => {
    serve({ live });
    render(<LivePage />);

    // Scoped to the Teams table: the running and queue cards carry team
    // pills with the same title attribute.
    const table = (await screen.findByText("Mobile")).closest("table");
    const names = Array.from(
      table?.querySelectorAll("tbody tr td:first-child") ?? [],
    ).map((el) => el.textContent);
    expect(names).toEqual(["Search", "Mobile", "Ausgaben"]);
  });

  // "Last run" once showed the last SUCCESS, so a team whose latest run was
  // skipped or failed looked idle since its last review. The outcome gets
  // its own column: a pill trailing a time reads as a label on the time.
  it("splits last reviewed from last run, outcome in its own column", async () => {
    serve({ live });
    render(<LivePage />);

    const row = (await screen.findByText("Search")).closest("tr");
    const cells = Array.from(row?.querySelectorAll("td") ?? []).map(
      (el) => el.textContent,
    );
    // No PR count: it says nothing about whether the team is live.
    expect(cells).toEqual(["Search", "Unchanged", "2h ago", "1m ago"]);
    expect(screen.getByText("Unchanged").getAttribute("title")).toBe(
      "HEAD unchanged since last review",
    );

    const mobile = (await screen.findByText("Mobile")).closest("tr");
    const mobileCells = Array.from(mobile?.querySelectorAll("td") ?? []).map(
      (el) => el.textContent,
    );
    expect(mobileCells).toEqual(["Mobile", "Timed out", "never", "5m ago"]);
  });

  // Once the panel has loaded, a dead instance kept its last running rows
  // and their elapsed clocks counting up: a review "stuck" for 40 minutes.
  it("says so when the refresh fails, and stops the clocks", async () => {
    let calls = 0;
    vi.stubGlobal(
      "fetch",
      vi.fn(async () => {
        calls += 1;
        if (calls > 1)
          return { ok: false, status: 503, json: async () => ({}) };
        return { ok: true, status: 200, json: async () => live };
      }),
    );
    render(<LivePage />);
    await screen.findByText("PAY/ledger#1");

    await vi.advanceTimersByTimeAsync(3000);
    expect(await screen.findByText(/Refresh failing/)).toBeDefined();
    const elapsed = screen.getByText("PAY/ledger#1").closest("tr")
      ?.lastElementChild?.textContent;
    await vi.advanceTimersByTimeAsync(60_000);
    expect(
      screen.getByText("PAY/ledger#1").closest("tr")?.lastElementChild
        ?.textContent,
    ).toBe(elapsed);
  });
});

describe("RunsPage", () => {
  const runs: Run[] = [
    {
      id: 1,
      tag: "PAY/ledger#1",
      team: "payments",
      team_name: "Payments",
      kind: "auto",
      outcome: "ok",
      elapsed_ms: 72400,
      findings: 6,
      cost_usd: "0.218",
      created_at: new Date().toISOString(),
    },
    {
      id: 2,
      tag: "PAY/ledger#2",
      team: "payments",
      team_name: "Payments",
      kind: "auto",
      outcome: "ok",
      elapsed_ms: 41000,
      findings: 0,
      cost_usd: null,
      created_at: new Date().toISOString(),
    },
    {
      id: 3,
      tag: "PAY/ledger#3",
      team: "payments",
      team_name: "Payments",
      kind: "auto",
      outcome: "skipped",
      reason: "head_unchanged",
      reason_label: "HEAD unchanged since last review",
      elapsed_ms: null,
      findings: null,
      cost_usd: null,
      created_at: new Date().toISOString(),
    },
    {
      id: 4,
      tag: "PAY/ledger#4",
      team: "payments",
      team_name: "Payments",
      kind: "auto",
      outcome: "timed_out",
      elapsed_ms: 300000,
      findings: null,
      cost_usd: null,
      created_at: new Date().toISOString(),
    },
  ];

  it("shows failures and skips beside the successes", async () => {
    serve({ runs: { runs } });
    render(<RunsPage />);

    expect(await screen.findByText("Timed out")).toBeDefined();
    // A skip's pill names its reason, not the bare outcome.
    expect(await screen.findByText("Unchanged")).toBeDefined();
    expect(screen.getAllByText("OK")).toHaveLength(2);
  });

  // A clean review's details are a dash, never "0 findings" (user,
  // 2026-11-18); its tasks still show.
  it("leaves a zero out of a review's details", async () => {
    serve({
      runs: {
        runs: [runs[1], { ...runs[1], id: 5, tag: "PAY/ledger#5", tasks: 1 }],
      },
    });
    render(<RunsPage />);

    await screen.findByText("PAY/ledger#5");
    expect(screen.queryByText(/0 findings/)).toBeNull();
    expect(screen.getByText("1 task")).toBeDefined();
  });

  it("keeps an unpriced run unpriced", async () => {
    serve({ runs: { runs } });
    render(<RunsPage />);

    expect(await screen.findByText("$0.22")).toBeDefined();
    expect(await screen.findByText("unpriced")).toBeDefined();
    // The failures have no cost at all, which is a dash, not $0.00.
    expect(screen.queryByText("$0.00")).toBeNull();
  });

  // The page is the latest 50 runs and nothing wider (user, 2026-11-10):
  // one feed, no /metrics, and the tiles count the rows on screen.
  it("counts the feed's own rows, from one request", async () => {
    serve({ runs: { runs } });
    render(<RunsPage />);

    await screen.findByText("PAY/ledger#1");
    // The label's sibling is the value; the heading and the filter pills
    // carry the same words.
    const tile = (label: string) =>
      screen
        .getAllByText(label)
        .map((el) => el.nextElementSibling)
        .find((el) => el?.className.includes("font-serif"))?.textContent;
    // No Runs tile: it would read 50 on any busy instance.
    expect(tile("Runs")).toBeUndefined();
    expect(tile("Reviewed")).toBe("2");
    expect(tile("Skipped")).toBe("1");
    expect(tile("Failed")).toBe("1");
    const calls = vi.mocked(fetch).mock.calls.map(([u]) => String(u));
    expect(calls.every((u) => u.endsWith("/runs?limit=50"))).toBe(true);
  });

  // "Failed 1" on the tile is the one row the filter shows: same rows,
  // narrowed in the browser rather than a second, wider query.
  it("filters the same rows the tiles count", async () => {
    serve({ runs: { runs } });
    render(<RunsPage />);
    await screen.findByText("PAY/ledger#1");

    fireEvent.click(screen.getByRole("button", { name: "Failed" }));
    expect(screen.getByText("PAY/ledger#4")).toBeDefined();
    expect(screen.queryByText("PAY/ledger#1")).toBeNull();
    expect(
      screen
        .getByRole("button", { name: "Failed" })
        .getAttribute("aria-pressed"),
    ).toBe("true");

    fireEvent.click(screen.getByRole("button", { name: "Skipped" }));
    expect(screen.getByText("PAY/ledger#3")).toBeDefined();
    expect(screen.queryByText("PAY/ledger#4")).toBeNull();
  });

  // A review whose run row is missing has no figures, which is a dash; an
  // engagement with an unpriced call reads unpriced, never a partial sum.
  it("keeps missing figures missing and unpriced engagements unpriced", async () => {
    serve({
      runs: {
        runs: [
          { ...runs[0], findings: null, cost_usd: "0.100" },
          {
            ...runs[0],
            id: 2,
            act: "engagement",
            tag: "PAY/ledger#9",
            outcome: "answered",
            detail: "reply",
            findings: null,
            cost_usd: null,
            unpriced: true,
          },
        ],
      },
    });
    render(<RunsPage />);

    await screen.findByText("PAY/ledger#9");
    expect(screen.queryByText(/0 findings/)).toBeNull();
    expect(screen.getByText("unpriced")).toBeDefined();
  });

  // Every act its own row (user, 2026-11-17): a review's findings and
  // tasks apart, an engagement by its trigger, a fix by its source and
  // commit, a SNAPSHOT task; every pill word starts with a capital.
  it("lists every act, each its own row, with a kind filter", async () => {
    const at = new Date().toISOString();
    const base = {
      team: "payments",
      team_name: "Payments",
      kind: "",
      created_at: at,
    };
    serve({
      runs: {
        runs: [
          { ...runs[0], tasks: 2 },
          {
            ...base,
            id: 1,
            act: "engagement",
            tag: "PAY/ledger#5",
            outcome: "answered",
            detail: "mention",
            elapsed_ms: 9100,
            findings: null,
            cost_usd: "0.031",
          },
          {
            ...base,
            id: 1,
            act: "fix",
            tag: "PAY/ledger#6",
            outcome: "committed",
            detail: "conflict",
            commit: "abc1234def",
            elapsed_ms: null,
            findings: null,
            cost_usd: null,
          },
          {
            ...base,
            id: 7,
            act: "fix",
            tag: "PAY/ledger#7",
            outcome: "error",
            detail: "finding",
            elapsed_ms: null,
            findings: null,
            cost_usd: null,
          },
          {
            ...base,
            id: 9,
            act: "task",
            tag: "PAY/ledger#8",
            outcome: "posted",
            elapsed_ms: null,
            findings: null,
            cost_usd: null,
          },
        ],
      },
    });
    render(<RunsPage />);

    expect(await screen.findByText("6 findings · 2 tasks")).toBeDefined();
    for (const word of ["Answered", "Committed", "Failed", "Posted"]) {
      expect(screen.getAllByText(word).some((el) => el.closest("span"))).toBe(
        true,
      );
    }
    expect(screen.getByText("Tagged")).toBeDefined();
    expect(screen.getByText("Merge conflict")).toBeDefined();
    expect(screen.getByText("abc1234")).toBeDefined();
    expect(screen.getByText("SNAPSHOT dependency")).toBeDefined();
    expect(screen.getByText("$0.03")).toBeDefined();

    const tile = (label: string) =>
      screen
        .getAllByText(label)
        .map((el) => el.nextElementSibling)
        .find((el) => el?.className.includes("font-serif"))?.textContent;
    expect(tile("Engagements")).toBe("1");
    expect(tile("Fixes")).toBe("2");
    expect(tile("Failed")).toBe("1");

    fireEvent.click(screen.getByRole("button", { name: "Fixes" }));
    expect(screen.getByText("PAY/ledger#6")).toBeDefined();
    expect(screen.queryByText("PAY/ledger#5")).toBeNull();
    expect(screen.queryByText("PAY/ledger#1")).toBeNull();
  });

  // The skip breakdown is the feed's skips by reason, not a window's.
  it("breaks the feed's skips down by reason", async () => {
    const skip = runs[2];
    serve({
      runs: {
        runs: [
          ...runs,
          { ...skip, id: 5 },
          { ...skip, id: 6, reason: "draft", reason_label: "Draft PR" },
        ],
      },
    });
    render(<RunsPage />);

    const head = (
      await screen.findAllByText("HEAD unchanged since last review")
    ).find((el) => el.tagName === "TD");
    expect(head?.nextElementSibling?.textContent).toBe("2");
  });

  // The ledes are gone (user, 2026-11-10: "ai slop").
  it("carries no lede", async () => {
    serve({ runs: { runs } });
    render(<RunsPage />);
    await screen.findByText("PAY/ledger#1");
    expect(screen.queryByText(/What noergler did/)).toBeNull();
  });

  // The long label beside the pill wrapped the Outcome cell into three or
  // four lines. The pill says it in a word and keeps the label on hover, so
  // the row still knows why without sending the reader to the logs.
  it("says why a run was skipped in the pill, with the label on hover", async () => {
    serve({ runs: { runs } });
    render(<RunsPage />);

    const pill = await screen.findByText("Unchanged");
    expect(pill.getAttribute("title")).toBe("HEAD unchanged since last review");
  });

  it("links a PR tag to Bitbucket", async () => {
    serve({
      runs: { runs, bitbucket_url: "https://bitbucket.example.com" },
    });
    render(<RunsPage />);

    const link = await screen.findByText("PAY/ledger#1");
    expect(link.getAttribute("href")).toBe(
      "https://bitbucket.example.com/projects/PAY/repos/ledger/pull-requests/1",
    );
  });
});

describe("FindingOutcomes", () => {
  // Teams and severities sum into one row per band; each outcome is a
  // count and its share of the band, and a band with nothing is left out.
  it("sums per confidence band with each outcome's share", () => {
    render(
      <FindingOutcomes
        rows={[
          {
            team: "a",
            severity: "issue",
            confidence_band: "95+",
            outcome: "fixed",
            count: 3,
          },
          {
            team: "b",
            severity: "suggestion",
            confidence_band: "95+",
            outcome: "open",
            count: 1,
          },
          {
            team: "a",
            severity: "issue",
            confidence_band: "<90",
            outcome: "disputed",
            count: 2,
          },
          {
            team: "b",
            severity: "issue",
            confidence_band: "95+",
            outcome: "applied",
            count: 4,
          },
        ]}
      />,
    );
    expect(screen.getByText("Applied (suggestion)")).toBeDefined();
    const cells = (name: string) =>
      within(screen.getByText(name).closest("tr") as HTMLElement)
        .getAllByRole("cell")
        .map((c) => c.textContent);
    expect(cells("95+")).toEqual([
      "95+",
      "8",
      "4 (50%)",
      "3 (38%)",
      "0 (0%)",
      "0 (0%)",
      "1 (13%)",
    ]);
    expect(cells("<90")).toEqual([
      "<90",
      "2",
      "0 (0%)",
      "0 (0%)",
      "2 (100%)",
      "0 (0%)",
      "0 (0%)",
    ]);
    expect(cells("All")).toEqual([
      "All",
      "10",
      "4 (40%)",
      "3 (30%)",
      "2 (20%)",
      "0 (0%)",
      "1 (10%)",
    ]);
    expect(screen.queryByText("90-94")).toBeNull();
  });
});

describe("MetricsPage", () => {
  it("reports unpriced runs beside the cost, never inside it", async () => {
    serve({ metrics });
    render(<MetricsPage />);

    // The cost is the priced sum, the unpriced runs a note beside it
    // rather than folded in.
    const value = (await screen.findAllByText("Cost"))[0].nextElementSibling;
    expect(value?.textContent).toBe("$1.253 runs unpriced");
    expect(screen.queryByText("Unpriced")).toBeNull();
  });

  // The change on the window before, only where both sides are whole.
  it("shows each tile's change on the window before", async () => {
    const totals = {
      ...metrics.totals,
      unpriced_runs: 0,
      lines_uncounted_runs: 0,
    };
    serve({
      metrics: {
        ...metrics,
        totals,
        previous: {
          since: "2026-08-20T00:00:00Z",
          until: "2026-09-19T10:00:00Z",
          totals: {
            ...totals,
            cost_usd: "1.000",
            findings_posted: totals.findings_posted * 2,
            lines_added: 0,
            lines_removed: 0,
          },
          prs: { reviewed: metrics.prs.reviewed, seen: 9 },
        },
      },
    });
    render(<MetricsPage />);

    expect(await screen.findByText("+25 %")).toBeDefined();
    // The change never stands between a tile's label and its value.
    const cost = screen.getAllByText("Cost")[0].nextElementSibling;
    expect(cost?.textContent).toBe("$1.25");
    expect(screen.getByText("−50 %")).toBeDefined();
    expect(screen.getByText("±0 %")).toBeDefined();
    // Coloured by direction alone, cost included; no change stays muted.
    expect(screen.getByText("+25 %").className).toBe("text-online");
    expect(screen.getByText("−50 %").className).toBe("text-danger-ink");
    expect(screen.getByText("±0 %").className).toBe("");
    // No lines before: no percentage to print.
    expect(screen.getAllByTitle(/before, up to the same time/)).toHaveLength(3);
  });

  // Requests and commits as two named columns right after the findings, the
  // outcomes of the requests on hover.
  it("shows a team's fix requests and commits beside the findings", async () => {
    serve({ metrics });
    render(<MetricsPage />);

    await screen.findByRole("columnheader", { name: "Fix requests" });
    const headers = screen
      .getAllByRole("columnheader")
      .map((h) => h.textContent);
    const at = headers.indexOf("Findings");
    expect(headers.slice(at, at + 5)).toEqual([
      "Findings",
      "Tasks",
      "Fix requests",
      "Fixes committed",
      "Engagements",
    ]);
    const row = screen.getAllByRole("row").at(-1) as HTMLElement;
    const cells = within(row)
      .getAllByRole("cell")
      .map((c) => c.textContent);
    expect(cells.slice(at, at + 5)).toEqual(["5", "1", "5", "3", "4"]);
    const requests = within(row).getAllByRole("cell")[at + 2];
    expect(requests.getAttribute("title")).toBe(
      "3 committed\n2 no write permission",
    );
  });

  // One card, one kind at a time (user, 2026-11-17): findings first, a
  // switch for the rest, kept in the URL so a view can be shared.
  it("charts one kind of activity at a time, picked by a switch", async () => {
    window.history.replaceState({}, "", "/metrics");
    serve({ metrics });
    render(<MetricsPage />);

    expect(
      await screen.findByLabelText(/^Findings per day for /),
    ).toBeDefined();
    expect(screen.getByText("Inline comments from reviews")).toBeDefined();

    fireEvent.click(screen.getByRole("button", { name: "Tasks" }));
    expect(await screen.findByLabelText(/^Tasks per day for /)).toBeDefined();
    expect(window.location.search).toBe("?activity=tasks");

    // Fixes alone stack by outcome, never by team.
    fireEvent.click(screen.getByRole("button", { name: "Fixes" }));
    expect(await screen.findByLabelText(/^Fixes per day for /)).toBeDefined();
    expect(screen.getByText("Not committed")).toBeDefined();

    fireEvent.click(screen.getByRole("button", { name: "Engagements" }));
    expect(
      await screen.findByLabelText(/^Engagements per day for /),
    ).toBeDefined();
    expect(window.location.search).toBe("?activity=engagements");
    window.history.replaceState({}, "", "/metrics");
  });

  // Tokens left the table for the cost's hover (user, 2026-11-17).
  it("puts a team's tokens on its cost's hover", async () => {
    serve({ metrics });
    render(<MetricsPage />);

    await screen.findByRole("columnheader", { name: "Cost" });
    expect(
      screen.queryByRole("columnheader", { name: "Tokens in" }),
    ).toBeNull();
    expect(
      screen.getByTitle(/^Tokens in: 1.000\s+Tokens out: 100$/),
    ).toBeDefined();
  });

  // No review run but priced replies: that is spend, shown, never hidden
  // behind a dash.
  it("shows the run-less spend of a team with no runs", async () => {
    const replies = {
      ...metrics.by_team[0],
      team: "infra",
      team_name: "Infra",
      runs: 0,
      cost_usd: "0.040",
      unpriced_runs: 0,
    };
    serve({ metrics: { ...metrics, by_team: [...metrics.by_team, replies] } });
    render(<MetricsPage />);

    const row = (await screen.findByTitle("infra")).closest("tr");
    expect(row?.lastElementChild?.textContent).toBe("$0.04");
  });

  // Reviewed counts PRs, reviewed out of seen. No runs line beneath it
  // (user, 2026-11-10); the team table still says Runs.
  it("shows reviewed PRs out of seen, without a runs line", async () => {
    serve({ metrics });
    render(<MetricsPage />);

    const value = (await screen.findByText("Reviewed")).nextElementSibling;
    expect(value?.textContent).toBe("4 / 7PRs");
    expect(screen.getByTitle("4 of 7 PRs seen got reviewed")).toBeDefined();
    expect(screen.queryByText("12 runs")).toBeNull();
    expect(screen.getByRole("columnheader", { name: "Runs" })).toBeDefined();
  });

  // + and − as one figure, compact (1.5K, not KLOC), the exact split on
  // hover, in the tile and the team row; a dash before anything ran.
  it("shows LOC reviewed as one compact figure with the split on hover", async () => {
    serve({ metrics });
    render(<MetricsPage />);

    const value = (await screen.findByText("LOC reviewed")).nextElementSibling;
    expect(value?.textContent).toBe("1.5K");
    const split =
      "1'540 LOC (+1'200 / −340): lines sent to the model, each counted once per PR";
    const cells = screen.getAllByTitle(split);
    expect(cells).toHaveLength(2);
    expect(cells[1].textContent).toBe("1.5K");
    expect(screen.getByRole("columnheader", { name: "LOC" })).toBeDefined();
  });

  // The server sends by_team ranked by spend (the charts need that to pick
  // their teams); the table never ranks teams, it reads A to Z.
  it("lists teams by name, not by spend", async () => {
    const row = metrics.by_team[0];
    serve({
      metrics: {
        ...metrics,
        by_team: [
          row,
          {
            ...row,
            team: "ausgaben",
            team_name: "Ausgaben",
            cost_usd: "0.010",
          },
        ],
      },
    });
    render(<MetricsPage />);
    const table = (await screen.findByTitle("ausgaben")).closest("table");
    const names = Array.from(
      table?.querySelectorAll("tbody tr td:first-child") ?? [],
    ).map((el) => el.textContent);
    expect(names).toEqual(["Ausgaben", "Payments"]);

    // The charts still rank by spend: the table sorts a copy, so by_team
    // keeps the order that picks the charted teams and their colours.
    const legend = screen
      .getAllByText(/^(Ausgaben|Payments)$/)
      .filter((el) => el.querySelector("i"))
      .map((el) => el.textContent);
    expect(legend.slice(0, 2)).toEqual(["Payments", "Ausgaben"]);
  });

  // Runs from before the figure existed add no lines: some of them is a
  // note beside the number, all of them a dash, never a silent low figure.
  it("says when older runs are not in lines reviewed", async () => {
    serve({
      metrics: {
        ...metrics,
        totals: { ...metrics.totals, lines_uncounted_runs: 9 },
      },
    });
    render(<MetricsPage />);
    const value = (await screen.findByText("LOC reviewed")).nextElementSibling;
    expect(value?.textContent).toBe("1.5Kwithout 9 older runs");
  });

  it("shows a dash when every run predates lines reviewed", async () => {
    serve({
      metrics: {
        ...metrics,
        totals: {
          ...metrics.totals,
          lines_added: 0,
          lines_removed: 0,
          lines_uncounted_runs: 12,
        },
      },
    });
    render(<MetricsPage />);
    const value = (await screen.findByText("LOC reviewed")).nextElementSibling;
    expect(value?.textContent).toBe("—");
  });

  // The trend averages the six lead days the API sends before the window,
  // so it starts on the window's first day; without them a 3-day window
  // would draw no trend at all. Cost trends its total; throughput trends
  // reviewed runs only, so the skips and the failure move nothing, and
  // its legend says so.
  it("averages the lead days into the trend", async () => {
    serve({
      metrics: {
        ...metrics,
        since: "2026-09-01T00:00:00Z",
        until: "2026-09-04T00:00:00Z",
        lead_since: "2026-08-26T00:00:00Z",
        window: "rolling",
        daily_attempts: [
          { day: "2026-08-30", outcome: "ok", count: 14 },
          { day: "2026-08-30", outcome: "skipped", count: 70 },
          { day: "2026-09-02", outcome: "ok", count: 7 },
          { day: "2026-09-02", outcome: "timed_out", count: 7 },
        ],
        daily: [
          {
            ...metrics.daily[0],
            day: "2026-08-28",
            cost_usd: "0.350",
            lines: 4900,
          },
          {
            ...metrics.daily[0],
            day: "2026-09-02",
            cost_usd: "0.350",
            lines: 2100,
          },
        ],
      },
    });
    render(<MetricsPage />);

    // Sep 2, the last whole day: (14 + 7) / 7 reviewed runs,
    // ($0.35 + $0.35) / 7 spend, (4,900 + 2,100) / 7 LOC.
    const runs = await screen.findByLabelText(/Runs per day/);
    expect(within(runs as HTMLElement).getByText("3")).toBeDefined();
    const cost = screen.getByLabelText(/Cost per day/);
    expect(within(cost as HTMLElement).getByText("$0.10")).toBeDefined();
    const loc = screen.getByLabelText(/LOC reviewed per day/);
    expect(within(loc as HTMLElement).getByText("1.0K")).toBeDefined();
    expect(screen.getByText("LOC (reviewed) per day")).toBeDefined();
    expect(screen.getAllByText("7-day avg")).toHaveLength(2);
    expect(screen.getByText("7-day avg, reviewed only")).toBeDefined();
  });

  // Today is still filling: its few hours would replace a whole day at the
  // week's far end and pull the line down at the right edge. The trend ends
  // on yesterday, whatever today holds.
  it("ends the trend on the last whole day", async () => {
    serve({
      metrics: {
        ...metrics,
        since: "2026-09-01T00:00:00Z",
        until: "2026-09-04T00:00:00Z",
        lead_since: "2026-08-26T00:00:00Z",
        window: "rolling",
        daily_attempts: [
          { day: "2026-08-30", outcome: "ok", count: 14 },
          { day: "2026-09-02", outcome: "ok", count: 7 },
          { day: "2026-09-03", outcome: "ok", count: 70 },
        ],
      },
    });
    render(<MetricsPage />);

    const runs = await screen.findByLabelText(/Runs per day/);
    // Sep 2: (14 + 7) / 7 = 3. Today counted would print (14 + 7 + 70) / 7 = 13.
    expect(within(runs as HTMLElement).getByText("3")).toBeDefined();
    expect(within(runs as HTMLElement).queryByText("13")).toBeNull();
  });

  it("switches the window to 90 days and back", async () => {
    window.history.replaceState({}, "", "/metrics");
    serve({ metrics });
    render(<MetricsPage />);

    const ninety = await screen.findByRole("button", { name: "90 days" });
    expect(
      screen
        .getByRole("button", { name: "30 days" })
        .getAttribute("aria-pressed"),
    ).toBe("true");
    fireEvent.click(ninety);

    await waitFor(() =>
      expect(
        vi
          .mocked(fetch)
          .mock.calls.some(([u]) => /\/metrics\?days=90$/.test(String(u))),
      ).toBe(true),
    );
    expect(window.location.search).toBe("?days=90");
    expect(ninety.getAttribute("aria-pressed")).toBe("true");

    fireEvent.click(screen.getByRole("button", { name: "30 days" }));
    expect(window.location.search).toBe("");
  });

  // A new span that fails to load kept the old span's figures dimmed under
  // the new pill, with nothing saying so, for good.
  it("says so when a new window fails to load, and stops dimming", async () => {
    window.history.replaceState({}, "", "/metrics");
    vi.stubGlobal(
      "fetch",
      vi.fn(async (url: string) =>
        /days=90/.test(url)
          ? { ok: false, status: 500, json: async () => ({}) }
          : { ok: true, status: 200, json: async () => metrics },
      ),
    );
    const { container } = render(<MetricsPage />);
    fireEvent.click(await screen.findByRole("button", { name: "90 days" }));

    expect(await screen.findByText(/Refresh failing/)).toBeDefined();
    expect(container.querySelector(".opacity-40")).toBeNull();
    // The pill names the span the figures are for, as the title does.
    expect(
      screen
        .getByRole("button", { name: "30 days" })
        .getAttribute("aria-pressed"),
    ).toBe("true");
    expect(
      screen
        .getByRole("button", { name: "90 days" })
        .getAttribute("aria-pressed"),
    ).toBe("false");
    // So does the address bar: a copied link names the window shown.
    await waitFor(() => expect(window.location.search).toBe(""));
    window.history.replaceState({}, "", "/metrics");
  });

  // A refresh that failed once is the old span's failure, not the next
  // one's: a click after it switches the pill, dims the figures while the
  // new span loads, and says nothing is failing until the new request does.
  it("takes a click after a refresh failed once", async () => {
    window.history.replaceState({}, "", "/metrics");
    let thirtyFails = false;
    let release!: (v: unknown) => void;
    const held = new Promise((r) => {
      release = r;
    });
    vi.stubGlobal(
      "fetch",
      vi.fn(async (url: string) => {
        if (/days=90/.test(url)) {
          await held;
          return { ok: true, status: 200, json: async () => metrics };
        }
        return thirtyFails
          ? { ok: false, status: 500, json: async () => ({}) }
          : { ok: true, status: 200, json: async () => metrics };
      }),
    );
    const { container } = render(<MetricsPage />);
    const ninety = await screen.findByRole("button", { name: "90 days" });

    thirtyFails = true;
    await vi.advanceTimersByTimeAsync(60_000);
    expect(await screen.findByText(/Refresh failing/)).toBeDefined();

    fireEvent.click(ninety);
    await waitFor(() =>
      expect(ninety.getAttribute("aria-pressed")).toBe("true"),
    );
    expect(screen.queryByText(/Refresh failing/)).toBeNull();
    expect(container.querySelector(".opacity-40")).not.toBeNull();
    expect(window.location.search).toBe("?days=90");

    release(null);
    await waitFor(() =>
      expect(container.querySelector(".opacity-40")).toBeNull(),
    );
    expect(ninety.getAttribute("aria-pressed")).toBe("true");
    window.history.replaceState({}, "", "/metrics");
  });

  // 7 days on request (user, 2026-11-10); 30 stays the bare path.
  it("offers 7 days, read from and written to the URL", async () => {
    window.history.replaceState({}, "", "/metrics?days=7");
    serve({ metrics });
    render(<MetricsPage />);

    const seven = await screen.findByRole("button", { name: "7 days" });
    expect(seven.getAttribute("aria-pressed")).toBe("true");
    const calls = vi.mocked(fetch).mock.calls.map(([u]) => String(u));
    expect(calls.some((u) => /\/metrics\?days=7$/.test(u))).toBe(true);

    fireEvent.click(screen.getByRole("button", { name: "30 days" }));
    expect(window.location.search).toBe("");
    fireEvent.click(screen.getByRole("button", { name: "7 days" }));
    expect(window.location.search).toBe("?days=7");
    window.history.replaceState({}, "", "/");
  });

  // Throughput, cost, LOC (user, 2026-11-11), then fix requests (user,
  // 2026-11-13), tasks beside them (user, 2026-11-16).
  // The finding outcomes come last, below the team table: a reading taken
  // at merge, not a chart of the window's days.
  it("orders the charts throughput, cost, LOC, activity", async () => {
    serve({ metrics });
    render(<MetricsPage />);

    await screen.findByText("Throughput");
    const titles = screen
      .getAllByRole("heading", { level: 3 })
      .map((h) => h.textContent);
    expect(titles).toEqual([
      "Throughput",
      "Spend",
      "Code volume",
      "Activity",
      "By confidence",
    ]);
  });

  // The page asks for the last 30 days, not the calendar month (user's
  // call), and titles itself with the window the server answered.
  it("asks for the last 30 days", async () => {
    serve({
      metrics: {
        ...metrics,
        since: "2026-09-10T00:00:00Z",
        until: "2026-10-10T00:00:00Z",
        window: "rolling",
      },
    });
    render(<MetricsPage />);

    expect(await screen.findByText("the last 30 days")).toBeDefined();
    const calls = vi.mocked(fetch).mock.calls.map(([u]) => String(u));
    expect(calls.some((u) => /\/metrics\?days=30$/.test(u))).toBe(true);
  });

  // Hovering a legend's team brings it forward in every chart; the
  // outcome chart, which draws no team, stays as it is.
  const twoTeams: Metrics = {
    ...metrics,
    by_team: [
      ...metrics.by_team,
      {
        ...metrics.by_team[0],
        team: "platform",
        team_name: "Platform",
        cost_usd: "0.500",
      },
    ],
    daily: [...metrics.daily, { ...metrics.daily[0], team: "platform" }],
  };

  it("focuses a team from its legend entry", async () => {
    serve({ metrics: twoTeams });
    render(<MetricsPage />);

    await screen.findByText("Code volume");
    const legend = screen
      .getAllByText("Payments")
      .find((el) => el.tagName === "BUTTON") as HTMLElement;
    fireEvent.mouseEnter(legend);
    const dimmed = document.querySelectorAll(
      'path.chart-line[stroke-opacity="0.15"]',
    );
    expect(dimmed.length).toBeGreaterThan(0);
    fireEvent.mouseLeave(legend);
    expect(
      document.querySelectorAll('path.chart-line[stroke-opacity="0.15"]'),
    ).toHaveLength(0);
  });

  it("sums every team in a closing row, only for more than one", async () => {
    serve({ metrics: twoTeams });
    const { unmount } = render(<MetricsPage />);

    const label = await screen.findByText("All teams");
    const row = label.closest("tr") as HTMLElement;
    expect(row.parentElement?.tagName).toBe("TFOOT");
    // Tasks summed over both teams (1 each).
    expect(
      Array.from(row.querySelectorAll("td")).map((c) => c.textContent),
    ).toContain("2");
    unmount();

    serve({ metrics });
    render(<MetricsPage />);
    await screen.findByText("Code volume");
    expect(screen.queryByText("All teams")).toBeNull();
  });

  it("says a window is empty rather than drawing an empty chart", async () => {
    serve({
      metrics: {
        ...metrics,
        totals: { ...metrics.totals, cost_usd: null, runs: 0 },
        daily: [],
        daily_attempts: [],
      },
    });
    render(<MetricsPage />);

    await waitFor(() =>
      expect(screen.getByText(/No priced runs/)).toBeDefined(),
    );
    expect(screen.getByText(/No runs in this window/)).toBeDefined();
  });

  describe("security scan cost", () => {
    const scanDaily: NonNullable<Metrics["scan_daily"]> = [
      // A lead day: drawn nowhere, counted nowhere.
      {
        day: "2026-08-28",
        team: "payments",
        cost_usd: "9.000",
        unpriced_calls: 0,
      },
      {
        day: "2026-09-03",
        team: "payments",
        cost_usd: "0.400",
        unpriced_calls: 0,
      },
      {
        day: "2026-09-04",
        team: "payments",
        cost_usd: null,
        unpriced_calls: 2,
      },
    ];
    /** The review figures the scan must never move: the cost tile and the
     *  team row's cost. */
    const reviewCost = () => [
      screen.getAllByText("Cost")[0].nextElementSibling?.textContent,
      within(screen.getByRole("row", { name: /Payments/ })).getByText("$1.25")
        .textContent,
    ];

    it("charts the scan's cost in its own card, the review cost untouched", async () => {
      serve({ metrics });
      const { unmount } = render(<MetricsPage />);
      await screen.findByText("Spend");
      const without = reviewCost();
      unmount();

      serve({ metrics: { ...metrics, scan_daily: scanDaily } });
      render(<MetricsPage />);
      const title = await screen.findByText("Security scan cost");
      const card = title.closest("section") as HTMLElement;
      // The lead day's $9 is outside the window: in no total.
      expect(card.querySelector("header")?.textContent).toBe(
        "Security scan costCost per day·Total $0.40·2 scan calls unpriced",
      );
      expect(
        within(card).getByRole("img", { name: /Security scan cost per day/ }),
      ).toBeDefined();
      expect(reviewCost()).toEqual(without);
      expect(without[0]).toBe("$1.253 runs unpriced");
    });

    it("has no card without a scan row in the window", async () => {
      for (const scan_daily of [undefined, [], [scanDaily[0]]]) {
        serve({ metrics: { ...metrics, scan_daily } });
        const { unmount } = render(<MetricsPage />);
        await screen.findByText("Spend");
        expect(screen.queryByText("Security scan cost")).toBeNull();
        unmount();
      }
    });

    it("reads an all-unpriced window as unpriced, never $0", async () => {
      serve({ metrics: { ...metrics, scan_daily: [scanDaily[2]] } });
      render(<MetricsPage />);
      const card = (await screen.findByText("Security scan cost")).closest(
        "section",
      ) as HTMLElement;
      expect(card.querySelector("header")?.textContent).toContain(
        "Total unpriced",
      );
      expect(card.textContent).not.toContain("$0");
      expect(within(card).getByText(/No priced scan calls/)).toBeDefined();
    });

    it("words the card in German", async () => {
      await i18n.changeLanguage("de");
      try {
        serve({ metrics: { ...metrics, scan_daily: scanDaily } });
        render(<MetricsPage />);
        const card = (await screen.findByText("Security-Scan-Kosten")).closest(
          "section",
        ) as HTMLElement;
        expect(card.querySelector("header")?.textContent).toContain(
          "2 Scan-Aufrufe ohne Preis",
        );
      } finally {
        await i18n.changeLanguage("en");
      }
    });
  });
});

describe("TeamsPage", () => {
  // The page reads its team and its search off the URL, so every test
  // starts on the bare page whatever the one before left behind.
  beforeEach(() => {
    window.history.replaceState({}, "", "/teams");
  });

  /** fullText matches an element whose whole text is `text`, across the
   *  <mark> a search hit splits it into. */
  const fullText = (text: string) => (_: string, el: Element | null) =>
    el?.textContent === text &&
    !Array.from(el.children).some((c) => c.textContent === text);

  const teams: Team[] = [
    {
      slug: "payments",
      // Deliberately out of slug order against "mobile" below, so the page's
      // own sort is what puts them right.
      name: "Zahlungen",
      enabled: true,
      state: "ready",
      repos: -1,
      prs: 9,
      last_reviewed: new Date().toISOString(),
      last_run: new Date().toISOString(),
      claims: [{ project: "PAY" }, { project: "SHARED", repo: "billing-lib" }],
      auto_review_authors: 3,
      ignore_authors: 1,
      exclude_repos: ["*-infra"],
      exclude_source_branches: ["dependabot/*", "wip/*"],
      exclude_target_branches: [],
      model: "gpt-5.5-high",
      model_source: "default",
      riptide: "failing",
      almanach: "ok",
      bitbucket_account: {
        source: "team",
        username: "pay-bot",
        status: "rejected",
        since: new Date().toISOString(),
      },
      jira_account: {
        source: "team",
        status: "ok",
        since: new Date().toISOString(),
      },
    },
    {
      slug: "mobile",
      name: "Mobile",
      enabled: false,
      state: "disabled",
      repos: 0,
      prs: 0,
      last_reviewed: null,
      last_run: null,
      claims: [],
      auto_review_authors: 0,
      ignore_authors: 0,
      exclude_repos: [],
      exclude_source_branches: [],
      exclude_target_branches: [],
      bitbucket_account: null,
      jira_account: null,
    },
  ];

  // A team on its own bot or Jira token is tagged, a broken one says so in
  // the server's fixed word. Not the bot's name: whether the team runs on its
  // own account is what matters (user, 2026-10-26). The same pills sit in
  // the collapsed summary and in the open list, hence two of each.
  it("tags a team's own accounts and their health", async () => {
    serve({ teams: { teams } });
    render(<TeamsPage />);

    const bots = await screen.findAllByText("Own bot: rejected");
    expect(bots).toHaveLength(2);
    expect(bots[0].getAttribute("title")).toMatch(
      /PUT \/teams\/payments\/credentials/,
    );
    expect(screen.getAllByText("Own Jira token")).toHaveLength(2);
    expect(screen.getAllByText("Riptide: failing")).toHaveLength(2);
    expect(screen.getAllByTitle(/Almanach took the last call/)).toHaveLength(2);
    expect(screen.queryByText(/pay-bot/)).toBeNull();
  });

  // Not set up is a state, shown as one: a team on the shared accounts
  // without riptide says so instead of showing nothing.
  it("shows shared accounts and riptide off", async () => {
    const shared: Team = {
      ...teams[0],
      slug: "hotspot",
      name: "Hotspot",
      riptide: "off",
      almanach: "off",
      model_source: "team",
      bitbucket_account: {
        source: "shared",
        username: "noergler",
        status: null,
        since: null,
      },
      jira_account: { source: "shared", status: null, since: null },
    };
    serve({ teams: { teams: [shared] } });
    render(<TeamsPage />);

    expect(await screen.findAllByText("Shared bot")).toHaveLength(2);
    expect(screen.getAllByText("Shared Jira token")).toHaveLength(2);
    expect(screen.getAllByText("Riptide off")).toHaveLength(2);
    expect(screen.getAllByText("Almanach off")).toHaveLength(2);
    expect(screen.getByText("Team")).toBeDefined();
    expect(screen.queryByText("noergler")).toBeNull();
  });

  // Almanach is a forwarder like riptide and shows with the same words and
  // tones; a team the server reports nothing for is off.
  it("shows the almanach feed beside riptide", async () => {
    serve({
      teams: {
        teams: [
          { ...teams[0], almanach: "rejected" },
          { ...teams[0], slug: "data", name: "Data", almanach: undefined },
        ],
      },
    });
    render(<TeamsPage />);

    const pills = await screen.findAllByText("Almanach: rejected");
    expect(pills).toHaveLength(2);
    expect(pills[0].className).toMatch(/danger/);
    expect(pills[0].getAttribute("title")).toMatch(/token/);
    expect(screen.getAllByText("Almanach off")).toHaveLength(2);
  });

  const scan: SecurityScan = {
    status: "on",
    last_day: "2026-12-13",
    counts: { critical: 2, not_critical: 5, dropped: 1 },
    cost_30d_usd: "1.234",
    unpriced_calls: 0,
    recent: [
      {
        day: "2026-12-13",
        project: "PAY",
        repo: "ledger",
        files_scanned: 40,
        files_total: 120,
        critical: 2,
        pr_url:
          "https://bitbucket.example.com/projects/PAY/repos/ledger/pull-requests/7",
      },
      {
        day: "2026-12-12",
        project: "PAY",
        repo: "gateway",
        files_scanned: 12,
        files_total: 12,
        critical: 0,
        pr_url: null,
      },
    ],
  };

  // Off, on and no permission, in the summary and the open list alike; a
  // server that sends no scan block reads as off.
  it("shows the security scan pill in every state", async () => {
    serve({
      teams: {
        teams: [
          { ...teams[0], security_scan: scan },
          {
            ...teams[0],
            slug: "data",
            name: "Data",
            security_scan: { ...scan, status: "no_permission", recent: [] },
          },
          {
            ...teams[0],
            slug: "web",
            name: "Web",
            security_scan: { ...scan, status: "off", recent: [] },
          },
          { ...teams[0], slug: "ops", name: "Ops" },
        ],
      },
    });
    render(<TeamsPage />);

    const on = await screen.findAllByText("Security scan", {
      selector: "span",
    });
    // The pill twice, plus the config row's label (a dt).
    expect(on).toHaveLength(2);
    expect(on[0].className).toMatch(/online/);
    expect(on[0].getAttribute("title")).toMatch(/default reviewers/);
    const denied = screen.getAllByText("Security scan: no permission");
    expect(denied).toHaveLength(2);
    expect(denied[0].className).toMatch(/ochre/);
    expect(denied[0].getAttribute("title")).toMatch(/write permission/);
    const off = screen.getAllByText("Security scan off");
    expect(off).toHaveLength(4);
    expect(off[0].getAttribute("title")).toMatch(
      /PUT \/teams\/(web|ops)\/settings/,
    );
    expect(
      screen.getAllByText("Security scan", { selector: "dt" }),
    ).toHaveLength(4);
  });

  // Counts and cost, never a finding: unpriced is a word, never $0.00.
  it("shows the last scan day, counters and cost", async () => {
    serve({
      teams: {
        teams: [
          { ...teams[0], security_scan: scan },
          {
            ...teams[0],
            slug: "data",
            name: "Data",
            security_scan: {
              ...scan,
              counts: { critical: 1, not_critical: 0, dropped: 0 },
              cost_30d_usd: null,
              unpriced_calls: 3,
            },
          },
          {
            ...teams[0],
            slug: "web",
            name: "Web",
            security_scan: { ...scan, last_day: null, recent: [] },
          },
        ],
      },
    });
    render(<TeamsPage />);

    const last = await screen.findAllByText("last scan 13 Dec");
    // Web has not scanned yet: no line for it.
    expect(last).toHaveLength(2);
    // Cards by name: Data before Zahlungen.
    const [data, pay] = last.map((el) => el.parentElement?.textContent ?? "");
    expect(pay).toContain("2 critical · 5 not critical · 1 dropped · $1.23");
    expect(data).toContain(
      "1 critical · 0 not critical · 0 dropped · unpriced",
    );
    expect(data).not.toContain("$0.00");
    // A null cost says unpriced already; no call count after it.
    expect(data).not.toContain("calls unpriced");
  });

  it("lists recent scans, with and without a pull request", async () => {
    serve({
      teams: {
        teams: [
          { ...teams[0], security_scan: scan },
          {
            ...teams[0],
            slug: "data",
            name: "Data",
            security_scan: { ...scan, recent: [] },
          },
        ],
      },
    });
    render(<TeamsPage />);

    // Only the team with scans gets the table.
    const headings = await screen.findAllByText("Recent scans");
    expect(headings).toHaveLength(1);
    const rows = Array.from(
      headings[0].parentElement?.querySelectorAll("tbody tr") ?? [],
    ).map((r) =>
      Array.from(r.querySelectorAll("td")).map((c) => c.textContent),
    );
    expect(rows).toEqual([
      ["13 Dec", "PAY/ledger", "40 / 120", "2", "Open"],
      ["12 Dec", "PAY/gateway", "12 / 12", "0", "—"],
    ]);
    const link = screen.getByRole("link", { name: "Open" });
    expect(link.getAttribute("href")).toBe(scan.recent[0].pr_url);
    expect(link.getAttribute("rel")).toBe("noopener");
  });

  it("words the security scan in German", async () => {
    await i18n.changeLanguage("de");
    try {
      serve({
        teams: {
          teams: [
            { ...teams[0], security_scan: scan },
            {
              ...teams[0],
              slug: "data",
              name: "Data",
              security_scan: { ...scan, status: "no_permission" },
            },
          ],
        },
      });
      render(<TeamsPage />);

      expect(
        await screen.findAllByText("Security-Scan: keine Berechtigung"),
      ).toHaveLength(2);
      expect(screen.getAllByText("Letzte Scans")).toHaveLength(2);
      const last = screen.getAllByText(/^letzter Scan /);
      expect(last[0].parentElement?.textContent).toContain(
        "2 kritisch · 5 nicht kritisch · 1 verworfen",
      );
    } finally {
      await i18n.changeLanguage("en");
    }
  });

  // Collapsed by default: the list is there to open, the summary pills are
  // what a passing reader sees.
  it("collapses the configuration", async () => {
    serve({ teams: { teams } });
    const { container } = render(<TeamsPage />);

    await screen.findByRole("heading", { name: "Zahlungen" });
    const details = container.querySelectorAll("details");
    expect(details).toHaveLength(1);
    expect(details[0].open).toBe(false);
  });

  it("distinguishes a whole-project claim from a repo one", async () => {
    serve({ teams: { teams } });
    render(<TeamsPage />);

    expect(await screen.findByText("PAY")).toBeDefined();
    expect(await screen.findByText("project")).toBeDefined();
    expect(await screen.findByText("SHARED/billing-lib")).toBeDefined();
  });

  // Name and slug side by side read as the same team twice. The slug stays
  // on hover: the disabled note sends the reader to its team= log line.
  it("names a team by its display name, the slug on hover", async () => {
    serve({ teams: { teams } });
    render(<TeamsPage />);

    const name = await screen.findByRole("heading", { name: "Zahlungen" });
    expect(name.getAttribute("title")).toBe("payments");
    expect(screen.queryByText(/\bpayments\b/)).toBeNull();
  });

  // The rail lists every team under its state, so the roster is one glance
  // and one click; the card count stays the rail's, not a second copy.
  it("indexes the teams by state in the rail", async () => {
    serve({ teams: { teams } });
    render(<TeamsPage />);

    const rail = await screen.findByRole("navigation", { name: "Teams" });
    const rows = within(rail).getAllByRole("link");
    // The name alone: the PR count (9) is the card's, never the rail's.
    expect(rows.map((r) => r.textContent)).toEqual(["Zahlungen", "Mobile"]);
    expect(rows[0].getAttribute("href")).toBe("/teams/payments");
    expect(within(rail).getByText("Ready")).toBeDefined();
    expect(within(rail).getByText("Disabled")).toBeDefined();
  });

  // The search is over everything a reader might know a team by: its name,
  // its slug, a claim, or a repo it excludes. The miss is dimmed in the
  // rail, not dropped, and its card goes; the hit says what matched.
  it("filters by claim and names the hit in the rail", async () => {
    serve({ teams: { teams } });
    render(<TeamsPage />);

    const box = await screen.findByRole("searchbox");
    fireEvent.change(box, { target: { value: "billing" } });

    expect(screen.getAllByRole("heading", { level: 3 })).toHaveLength(1);
    expect(screen.getByText(fullText("SHARED/billing-lib"))).toBeDefined();
    const rail = screen.getByRole("navigation", { name: "Teams" });
    expect(
      within(rail).getByText(fullText("↳ SHARED/billing-lib")),
    ).toBeDefined();
    expect(within(rail).getByText("1 of 2 teams match")).toBeDefined();
    expect(window.location.search).toBe("?q=billing");
  });

  // A hit in the excluded repos sits behind the collapsed configuration,
  // so the card opens it: a hit nobody can see is not a hit.
  it("opens the configuration for a hit in the excluded repos", async () => {
    serve({ teams: { teams } });
    const { container } = render(<TeamsPage />);

    const box = await screen.findByRole("searchbox");
    fireEvent.change(box, { target: { value: "infra" } });

    expect(screen.getAllByRole("heading", { level: 3 })).toHaveLength(1);
    expect(container.querySelector("details")?.open).toBe(true);
    expect(screen.getByText(fullText("↳ excluded: *-infra"))).toBeDefined();
  });

  // /teams/{slug} is the page scrolled to that team, its configuration
  // open and its rail row current; the # on the card copies that link.
  it("opens the team a link names and copies the link back", async () => {
    window.history.pushState({}, "", "/teams/payments");
    const writeText = vi.fn(async () => {});
    vi.stubGlobal("navigator", { ...navigator, clipboard: { writeText } });
    serve({ teams: { teams } });
    const { container } = render(<TeamsPage />);

    await screen.findByRole("heading", { name: "Zahlungen" });
    expect(container.querySelector("#team-payments")).not.toBeNull();
    expect(container.querySelector("details")?.open).toBe(true);
    const rail = screen.getByRole("navigation", { name: "Teams" });
    expect(
      within(rail)
        .getByRole("link", { name: /Zahlungen/ })
        .getAttribute("aria-current"),
    ).toBe("true");

    fireEvent.click(
      screen.getByRole("button", { name: /Copy link to Zahlungen/ }),
    );
    expect(writeText).toHaveBeenCalledWith(
      `${window.location.origin}/teams/payments`,
    );
    // Said once the clipboard took it, not before.
    expect(await screen.findByText("copied")).toBeDefined();
  });

  // Clicking the team already open scrolls back to it and clears a search,
  // but the URL keeps naming the team: it is still the page of that team,
  // and a link copied off the address bar must open it again.
  it("keeps the team's path on a rail click to the open team", async () => {
    window.history.pushState({}, "", "/teams/payments?q=mob");
    serve({ teams: { teams } });
    render(<TeamsPage />);

    const rail = await screen.findByRole("navigation", { name: "Teams" });
    fireEvent.click(within(rail).getByRole("link", { name: /Zahlungen/ }));

    expect(window.location.pathname).toBe("/teams/payments");
    expect(window.location.search).toBe("");
    // The search really cleared: empty box, the team's card back.
    expect((screen.getByRole("searchbox") as HTMLInputElement).value).toBe("");
    expect(
      await screen.findByRole("heading", { name: "Zahlungen" }),
    ).toBeDefined();
  });

  // A stale link says so rather than scrolling nowhere in silence.
  it("reports a slug no team has", async () => {
    window.history.pushState({}, "", "/teams/gone");
    serve({ teams: { teams } });
    render(<TeamsPage />);

    expect(await screen.findByText(/No team/)).toBeDefined();
    expect(screen.getByText("gone")).toBeDefined();
  });

  const rigi: Team = { ...teams[1], slug: "rigi", name: "Rigi" };
  const stanserhorn: Team = {
    ...teams[0],
    slug: "stanserhorn",
    name: "Stanserhorn",
  };

  // Cards in the rail's order, grouped by state then by name: alphabetical
  // cards under a grouped rail put neighbours from different groups side by
  // side (user, 2026-11-10).
  it("orders the cards like the rail", async () => {
    serve({ teams: { teams: [...teams, rigi, stanserhorn] } });
    render(<TeamsPage />);

    await screen.findByRole("heading", { name: "Rigi" });
    const cards = screen
      .getAllByRole("heading", { level: 3 })
      .map((h) => h.textContent);
    const rail = within(screen.getByRole("navigation", { name: "Teams" }))
      .getAllByRole("link")
      .map((a) => a.textContent);
    expect(cards).toEqual(["Stanserhorn", "Zahlungen", "Mobile", "Rigi"]);
    expect(rail.map((r) => r?.trim())).toEqual(cards);
  });

  /** layout fakes what jsdom cannot: an 800px viewport over 2000px of
   *  page (scrollTop 1200 is the end), each card 300px tall at the top
   *  given. Cards top to bottom: Stanserhorn, Zahlungen, Mobile, Rigi. */
  async function layout(path: string) {
    window.history.pushState({}, "", path);
    serve({ teams: { teams: [...teams, rigi, stanserhorn] } });
    const { container } = render(<TeamsPage />);
    await screen.findByRole("heading", { name: "Rigi" });
    const tops: Record<string, number> = {};
    const rect = vi
      .spyOn(Element.prototype, "getBoundingClientRect")
      .mockImplementation(function (this: Element) {
        const card = this.id.startsWith("team-");
        const top = card ? (tops[this.id] ?? 2000) : 0;
        const height = card ? 300 : 800;
        return {
          top,
          bottom: top + height,
          left: 0,
          right: 0,
          width: 0,
          height,
          x: 0,
          y: top,
          toJSON: () => ({}),
        } as DOMRect;
      });
    const scroller = container.firstElementChild as HTMLElement;
    let scrollTop = 0;
    Object.defineProperty(scroller, "scrollTop", { get: () => scrollTop });
    Object.defineProperty(scroller, "clientHeight", { get: () => 800 });
    Object.defineProperty(scroller, "scrollHeight", { get: () => 2000 });
    const rail = within(screen.getByRole("navigation", { name: "Teams" }));
    return {
      /** scrollTo moves the page and fires its scroll event. */
      scrollTo(y: number, s: number, z: number, m: number, r: number) {
        scrollTop = y;
        tops["team-stanserhorn"] = s;
        tops["team-payments"] = z;
        tops["team-mobile"] = m;
        tops["team-rigi"] = r;
        fireEvent.scroll(scroller);
      },
      marked: () =>
        rail
          .getAllByRole("link")
          .filter((a) => a.getAttribute("aria-current") === "true")
          .map((a) => a.textContent?.trim()),
      restore: () => rect.mockRestore(),
    };
  }

  // The focused card in the last screenful cannot reach the top, so the
  // scroll to it ended with the card above it on the spy's line and the
  // rail marked that one too: clicking Stanserhorn lit up Rigi (user,
  // 2026-11-10). The focus keeps the marker until the reader scrolls.
  it("keeps the rail marker on the focused team at the page's end", async () => {
    const page = await layout("/teams/rigi");

    // The page's own scroll bottoms out: Mobile on the spy's line.
    page.scrollTo(1200, -1000, -600, 40, 400);
    expect(page.marked()).toEqual(["Rigi"]);

    // The reader scrolls up 100px, Rigi still on screen: the card at
    // the top has the marker now.
    fireEvent.wheel(window);
    page.scrollTo(1100, -900, -500, 140, 500);
    expect(page.marked()).toEqual(["Zahlungen"]);
    page.restore();
  });

  // A rail click is a navigation: the path becomes the team's, so the URL
  // bar is a copyable link too.
  it("sets the team's path on a rail click", async () => {
    serve({ teams: { teams } });
    render(<TeamsPage />);

    const rail = await screen.findByRole("navigation", { name: "Teams" });
    fireEvent.click(within(rail).getByRole("link", { name: /Mobile/ }));
    expect(window.location.pathname).toBe("/teams/mobile");
  });

  // The column lists project keys and project/repo pairs (user, 2026-10-27).
  it("heads the claims column Project / repository", async () => {
    serve({ teams: { teams } });
    render(<TeamsPage />);

    expect(
      await screen.findByRole("columnheader", { name: "Project / repository" }),
    ).toBeDefined();
  });

  // Unauthenticated and cross-team, so it reports that authors are
  // configured without handing out the roster of who they are.
  it("counts the author lists rather than naming them", async () => {
    serve({ teams: { teams } });
    render(<TeamsPage />);

    const label = await screen.findByText("Auto-review authors");
    expect(label.nextElementSibling?.textContent).toBe("3");
    expect(screen.queryByText(/renovate/)).toBeNull();
  });

  it("points at the log for a disable reason instead of showing one", async () => {
    serve({ teams: { teams } });
    render(<TeamsPage />);

    // The log line to look at, not the reason itself: a disable reason can
    // name an environment variable and this page is unauthenticated.
    expect(await screen.findByText("team_disabled")).toBeDefined();
    expect(screen.queryByText(/OPENAI_API_KEY|WEBHOOK_SECRET/)).toBeNull();
    // Nothing about a disabled team's configuration is known.
    expect(screen.getAllByText("Configuration")).toHaveLength(1);
  });
});

// Static prose: no endpoint, nothing per-instance. What it must not do is
// drift from the reasons the pipeline actually reports.
describe("FaqPage", () => {
  it("answers the question the runs page raises", async () => {
    render(<FaqPage />);

    expect(screen.getByText("Why wasn't my PR reviewed?")).toBeDefined();
    // Worded as review.SkipReason.Label() words them, so the FAQ and a runs
    // row say the same thing.
    expect(screen.getByText("AGENTS.md missing")).toBeDefined();
    expect(screen.getByText("HEAD unchanged since last review")).toBeDefined();
    expect(screen.getByText("PR cost cap reached")).toBeDefined();
    expect(
      screen.getByText("PR ignored: too large for the AI model"),
    ).toBeDefined();
    expect(
      screen.getByText("Why does noergler ignore my PR for good?"),
    ).toBeDefined();
  });

  it("names the opt-out keyword", () => {
    render(<FaqPage />);

    expect(screen.getByText("noergloff")).toBeDefined();
  });

  // The page is for developers, not operators: a reader here cannot set env
  // vars, and naming them would send them to the wrong person.
  it("does not hand out env var names", () => {
    const { container } = render(<FaqPage />);
    expect(container.textContent).not.toMatch(/REVIEW_[A-Z_]+/);
    expect(container.textContent).not.toMatch(/BITBUCKET_[A-Z_]+/);
  });

  // A stamped build links the tag it was built from, so the footer and the
  // release it names are one thing.
  it("links a release build's tag to its release", () => {
    vi.stubEnv("VITE_VERSION", "0.3.76");
    const { container } = render(<FaqPage />);

    const footer = container.querySelector("footer");
    expect(footer?.textContent).toContain("noergler 0.3.76");
    const links = Array.from(footer?.querySelectorAll("a") ?? []);
    expect(links.map((a) => a.getAttribute("href"))).toEqual([
      "https://github.com/trick77/noergler/releases/tag/0.3.76",
      "https://github.com/trick77/noergler",
    ]);
  });
});
