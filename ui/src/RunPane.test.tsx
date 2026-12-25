import { fireEvent, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import type { RunDetail } from "./api";
import i18n from "./i18n";
import { RunPane } from "./RunPane";
import { onNav, pageFromPath, prRouteFromPath } from "./routing";

const TOK = "AAAAAAAAAAAAAAAAAAAAAA";

function serve(path: string, body: unknown) {
  vi.stubGlobal(
    "fetch",
    vi.fn(async (url: string) => {
      if (url !== `/api/dashboard/${path}`) {
        return { ok: false, status: 404, json: async () => ({}) };
      }
      return { ok: true, status: 200, json: async () => body };
    }),
  );
}

afterEach(() => {
  vi.unstubAllGlobals();
  window.history.replaceState({}, "", "/");
});

const RUN = `prs/${TOK}/runs/2`;

const detail: RunDetail = {
  n: 2,
  tag: "PAY/checkout#1482",
  title: "Retry captures on gateway timeout",
  team: "payments",
  team_name: "Payments",
  kind: "auto",
  outcome: "ok",
  elapsed_ms: 73100,
  created_at: "2026-10-18T13:48:12Z",
  cost_usd: "0.048",
  run: {
    incremental: true,
    from_commit: "9f8e7d6aaaa",
    to_commit: "3c41a0bbbbb",
    model: "gpt-5.5-medium",
    prompt_tokens: 41210,
    cached_tokens: 28416,
    completion_tokens: 2830,
    findings_posted: 1,
    lines_added: 312,
    lines_removed: 48,
    files_changed: 9,
  },
  call: {
    profile: "gpt-5.5-medium",
    model: "gpt-5.5-2026-08-06",
    input_tokens: 41210,
    input_uncached_tokens: 12794,
    cache_read_tokens: 28416,
    cache_write_tokens: null,
    output_tokens: 2830,
    reasoning_tokens: 1920,
    cost_usd: "0.048",
    cost_input_usd: "0.015993",
    cost_cache_read_usd: "0.003552",
    cost_cache_write_usd: null,
    cost_output_usd: "0.028300",
    cost_reasoning_usd: "0.019200",
    cost_tool_usage_usd: null,
    key_spend_usd: "812.400",
    headers_ms: 58310,
    total_ms: 58420,
    warnings: [],
  },
  findings: [
    {
      severity: "issue",
      confidence: 92,
      file: "retry.go",
      line: 88,
      headline: "Capture is retried without its idempotency key",
      comment: "`RetryPolicy.run` retries the capture with a new key.",
      suggestion: "Reuse the key from the first attempt.",
      dispute: "The gateway dedupes by order id.",
      comment_id: 555,
      replied: true,
      fixed: false,
    },
  ],
  fixed: [],
  bitbucket_url: "https://bb.example.com",
  detail: null,
};

const record: NonNullable<RunDetail["detail"]> = {
  stages: [
    { name: "diff", ms: 1400 },
    { name: "gateway", ms: 58420 },
    { name: "queued", ms: 3100 },
  ],
  prompt: {
    template: 4520,
    files: 22480,
    cumulative_diff: 9870,
    previously_posted: 2150,
    repo_instructions: 1240,
    ticket: 610,
    pr_description: 340,
    total: 41210,
    budget: 628000,
  },
  files: [
    {
      path: "retry.go",
      sent: "full",
      added: 142,
      removed: 18,
      tokens: 6820,
    },
    {
      path: "services/payments/go.sum",
      sent: "not_reviewable",
      added: 2,
      removed: 0,
      tokens: 0,
    },
  ],
  cross_file: ["CaptureClient"],
  agents_md: { found: true, tokens: 1240, warn_tokens: 4000 },
  ticket: "PAY-2291",
  previously_posted: { shown: 6, total: 8 },
  decisions: [
    {
      file: "config.go",
      line: 203,
      severity: "issue",
      headline: "MaxRetries can go negative",
      decision: "dropped",
      reason: "evidence_not_found",
    },
  ],
  moved: [{ file: "retry.go", from: 85, to: 88 }],
  commit: "3c41a0bbbbbbbbbb",
  pre_existing: [
    {
      file: "client/pool.go",
      line: 42,
      headline: "Pool never closes idle connections",
      explanation: "Idle connections pile up until the process restarts.",
      evidence: ["p.idle = append(p.idle, conn)"],
    },
  ],
  verdict: { model: "request_changes", posted: "approve_with_followups" },
  http: [{ upstream: "bitbucket", calls: 14 }],
};

describe("onNav", () => {
  // A modified click is the browser's (new tab, new window); only a plain
  // one stays in the SPA.
  it("leaves modified clicks to the browser", () => {
    window.history.replaceState({}, "", "/runs");
    const click = (mods: Partial<MouseEvent>) => {
      const e = {
        metaKey: false,
        ctrlKey: false,
        shiftKey: false,
        altKey: false,
        button: 0,
        preventDefault: vi.fn(),
        ...mods,
      };
      onNav("/runs/7")(e);
      return e.preventDefault;
    };
    expect(click({ metaKey: true })).not.toHaveBeenCalled();
    expect(window.location.pathname).toBe("/runs");
    expect(click({})).toHaveBeenCalled();
    expect(window.location.pathname).toBe("/runs/7");
  });
});

describe("routing to a PR and its runs", () => {
  it("reads the link token and the run number off the path", () => {
    expect(pageFromPath(`/prs/${TOK}`)).toBe("pr");
    expect(prRouteFromPath(`/prs/${TOK}`)).toEqual({ token: TOK, n: null });
    expect(prRouteFromPath(`/prs/${TOK}/runs/12`)).toEqual({
      token: TOK,
      n: 12,
    });
    // Mirrors the Go allowlist: no other spelling of a run, and an old
    // /runs/{token} link is no page.
    for (const path of [
      "/prs",
      `/prs/${TOK}A`,
      `/prs/${TOK}/runs/0`,
      `/prs/${TOK}/runs/01`,
      `/prs/${TOK}/runs`,
      `/runs/${TOK}`,
    ]) {
      expect(prRouteFromPath(path)).toBeNull();
    }
    expect(pageFromPath(`/runs/${TOK}`)).toBe("runs");
  });
});

describe("RunPane", () => {
  // The pane starts at the run's own line: the PR's title, team and link
  // are the shell's around it.
  it("leads with the run's summary", async () => {
    serve(RUN, detail);
    const { container } = render(<RunPane token={TOK} n={2} />);

    const head = await screen.findByRole("heading", { name: "Run 2" });
    // The run's line: outcome, kind, mode, commits and when.
    expect(head.parentElement?.textContent).toContain("OK");
    expect(head.parentElement?.textContent).toContain("auto");
    expect(head.parentElement?.textContent).toContain("incremental");
    expect(head.parentElement?.textContent).toContain("9f8e7d6 → 3c41a0b");
    // Cents, like every amount on the dashboard.
    expect(screen.getAllByText("$0.05").length).toBeGreaterThan(0);
    expect(screen.queryByText("Retry captures on gateway timeout")).toBeNull();
    for (const a of container.querySelectorAll("a")) {
      expect(a.getAttribute("href") ?? "").not.toMatch(/^\/runs\/./);
    }
  });

  // A post is a finding or a task (user, 2026-11-17): the tile counts the
  // findings and names the tasks beside them.
  it("names the run's tasks beside its findings", async () => {
    serve(RUN, { ...detail, run: { ...detail.run, tasks_posted: 2 } });
    render(<RunPane token={TOK} n={2} />);

    expect(await screen.findByText("plus 2 blocking tasks")).toBeDefined();
  });

  // The headline only: the full text is on the PR, behind the link.
  it("shows a finding's headline and links its comment", async () => {
    window.history.replaceState({}, "", `/${RUN}#findings`);
    serve(RUN, detail);
    render(<RunPane token={TOK} n={2} />);

    expect(
      await screen.findByText("Capture is retried without its idempotency key"),
    ).toBeDefined();
    for (const text of [
      "`RetryPolicy.run` retries the capture with a new key.",
      "Reuse the key from the first attempt.",
      "The gateway dedupes by order id.",
    ]) {
      expect(screen.queryByText(text, { exact: false })).toBeNull();
    }
    expect(
      screen.getAllByRole("tab").map((tab) => tab.textContent?.split(/\d/)[0]),
    ).toEqual(["Overview", "Findings", "Tokens and cost", "Prompt and files"]);
    expect(screen.getByText("retry.go:88 ↗").getAttribute("href")).toBe(
      "https://bb.example.com/projects/PAY/repos/checkout/pull-requests/1482/overview?commentId=555",
    );
    expect(screen.getByText("author replied")).toBeDefined();
  });

  // A lane the gateway did not send reads "not sent", never $0.
  it("keeps absent lanes absent and lanes in cents", async () => {
    serve(RUN, detail);
    render(<RunPane token={TOK} n={2} />);
    fireEvent.click(
      await screen.findByRole("tab", { name: /Tokens and cost/ }),
    );

    const row = (lane: string) =>
      screen.getByText(lane).closest("tr")?.textContent ?? "";
    // 0.003552 rounds to cents like every other amount.
    expect(row("Cache read")).toContain("$0.00");
    expect(row("Cache write")).toContain("not sent");
    expect(row("Cache write")).not.toContain("$");
    expect(window.location.hash).toBe("#cost");
  });

  // The review's own record: stages on the timeline, the findings that
  // were not posted with why, and the prompt and files tab.
  it("shows the pipeline record", async () => {
    serve(RUN, { ...detail, detail: record });
    render(<RunPane token={TOK} n={2} />);

    expect((await screen.findAllByText("AI Gateway call")).length).toBe(2);
    expect(screen.getByText("Waiting for the AI Gateway")).toBeDefined();
    // Captioned with the stages' own sum, not the run's elapsed time.
    expect(screen.getByText("1m 3s")).toBeDefined();
    expect(screen.getByText("PAY-2291")).toBeDefined();
    expect(screen.getByText("1'240 of 4'000 tokens (31%)")).toBeDefined();
    // An old run carries no nested lists: no rows for them.
    expect(screen.queryByText("AGENTS.md files")).toBeNull();
    expect(screen.queryByText("AGENTS.md left out")).toBeNull();

    fireEvent.click(screen.getByRole("tab", { name: /Findings/ }));
    expect(screen.getByText("MaxRetries can go negative")).toBeDefined();
    // Not posted, so the page says it: the problem, the quoted code and a
    // link to the line at the reviewed commit.
    expect(screen.getByText("client/pool.go:42 ↗").getAttribute("href")).toBe(
      "https://bb.example.com/projects/PAY/repos/checkout/browse/client/pool.go?at=3c41a0bbbbbbbbbb#42",
    );
    expect(
      screen.getByText("Idle connections pile up until the process restarts."),
    ).toBeDefined();
    expect(screen.getByText("p.idle = append(p.idle, conn)")).toBeDefined();
    // A drop reason reads as words, not its code.
    expect(screen.getByText("quoted code that is not there")).toBeDefined();
    expect(screen.getByText("moved from :85")).toBeDefined();
    expect(
      // The summary's words, quoted: a label of several words reads as one.
      screen.getByText(
        /Verdict lowered from “Request changes” to “Approve with follow-ups”/,
      ),
    ).toBeDefined();

    fireEvent.click(screen.getByRole("tab", { name: /Prompt and files/ }));
    expect(screen.getByText("Cumulative PR diff")).toBeDefined();
    expect(screen.getByText("not reviewed, binary or generated")).toBeDefined();
    expect(
      screen.getByText("go.sum").closest("td")?.getAttribute("title"),
    ).toBe("services/payments/go.sum");
  });

  // A team that keeps its rules in REVIEW.md sees that name on the root row.
  it("names the team's rules file", async () => {
    serve(RUN, {
      ...detail,
      detail: {
        ...record,
        agents_md: {
          found: true,
          tokens: 1240,
          warn_tokens: 4000,
          name: "REVIEW.md",
          nested: [{ path: "services/pay/REVIEW.md", tokens: 760 }],
        },
      },
    });
    render(<RunPane token={TOK} n={2} />);

    expect(await screen.findByText("REVIEW.md")).toBeDefined();
    expect(screen.getByText("services/pay/REVIEW.md")).toBeDefined();
  });

  // The nested AGENTS.md files the prompt carried, with their tokens, and
  // the ones left out with why; the size row counts them all.
  it("lists the nested AGENTS.md files", async () => {
    serve(RUN, {
      ...detail,
      detail: {
        ...record,
        agents_md: {
          found: true,
          tokens: 1240,
          warn_tokens: 4000,
          nested: [{ path: "services/pay/AGENTS.md", tokens: 760 }],
          left_out: [{ path: "web/AGENTS.md", reason: "oversize" }],
          incomplete: "unreadable",
        },
      },
    });
    render(<RunPane token={TOK} n={2} />);

    expect(
      await screen.findByText("2'000 of 4'000 tokens (50%)"),
    ).toBeDefined();
    expect(screen.getByText("AGENTS.md files")).toBeDefined();
    expect(screen.getByText("services/pay/AGENTS.md")).toBeDefined();
    expect(screen.getByText("AGENTS.md left out")).toBeDefined();
    expect(
      screen.getByText("web/AGENTS.md").parentElement?.textContent,
    ).toContain("file too large");
    // A lookup cut short is one row, never a list of paths.
    expect(screen.getByText("AGENTS.md lookup")).toBeDefined();
    expect(screen.getByText("stopped, Bitbucket error")).toBeDefined();
  });

  // "My rule does not block": where the root rules were read, each rule
  // with its file, and every claim with what code made of it.
  it("shows the blocking rules and claims", async () => {
    serve(RUN, {
      ...detail,
      detail: {
        ...record,
        blocking: {
          branch: "main",
          root_read: "ok",
          rules: [
            { id: "B1", text: "No SQL in controllers." },
            {
              id: "B2",
              text: "Money is integer cents.",
              dir: "services/pay/",
              path: "services/pay/AGENTS.md",
            },
          ],
          over: 1,
          claims: [
            {
              file: "a.go",
              line: 2,
              rule: "B1",
              rule_text: "No SQL in controllers.",
              severity: "issue",
              confidence: 85,
              outcome: "downgraded_confidence",
              posted: "posted",
            },
          ],
        },
      },
    });
    render(<RunPane token={TOK} n={2} />);

    expect(await screen.findByText("Blocking rules")).toBeDefined();
    expect(screen.getByText("2 rules (1 root, 1 nested)")).toBeDefined();
    expect(
      screen.getByText("1 more past the cap of 10, left plain"),
    ).toBeDefined();
    expect(screen.getByText("No SQL in controllers.")).toBeDefined();
    expect(
      screen.getByText(
        "services/pay/AGENTS.md at the PR head, covers services/pay/ only",
      ),
    ).toBeDefined();
    expect(screen.getByText("a.go:2")).toBeDefined();
    expect(screen.getByText("comment: confidence under 90")).toBeDefined();
  });

  // A target branch without the file says so; with no rule there is no
  // claims line.
  it("says the rules file is missing on the target", async () => {
    serve(RUN, {
      ...detail,
      detail: {
        ...record,
        blocking: {
          branch: "main",
          root_read: "missing",
          rules: [],
          over: 0,
          claims: [],
        },
      },
    });
    render(<RunPane token={TOK} n={2} />);

    expect(await screen.findByText("AGENTS.md missing on main")).toBeDefined();
    expect(screen.getByText("none marked [blocking]")).toBeDefined();
    expect(
      screen.queryByText("The model tied no finding to a blocking rule."),
    ).toBeNull();
  });

  // The model never answered: its rules, but no word on claims.
  it("says nothing about claims on an unanswered run", async () => {
    serve(RUN, {
      ...detail,
      detail: {
        ...record,
        blocking: {
          branch: "main",
          root_read: "ok",
          rules: [{ id: "B1", text: "No SQL in controllers." }],
          over: 0,
          claims: null,
        },
      },
    });
    render(<RunPane token={TOK} n={2} />);

    expect(await screen.findByText("No SQL in controllers.")).toBeDefined();
    expect(
      screen.queryByText("The model tied no finding to a blocking rule."),
    ).toBeNull();
  });

  it("shows no blocking card on a record from before it", async () => {
    serve(RUN, { ...detail, detail: record });
    render(<RunPane token={TOK} n={2} />);

    expect(await screen.findByText("Context")).toBeDefined();
    expect(screen.queryByText("Blocking rules")).toBeNull();
  });

  // The summary shows only proven requirements; this card is the one place a
  // requirement the model called unmet, or proved with a removed line, is
  // seen, with its reason in words.
  it("lists every ticket requirement and what became of it", async () => {
    window.history.replaceState({}, "", `/${RUN}#findings`);
    serve(RUN, {
      ...detail,
      detail: {
        ...record,
        compliance: [
          {
            requirement: "Captures are idempotent",
            file: "retry.go",
            quote: "key := attempt.IdempotencyKey()",
          },
          { requirement: "Config encrypted on deploy", drop: "not_met" },
          {
            requirement: "Old client removed",
            file: "client.go",
            quote: "func legacyCapture() {}",
            drop: "quote_removed",
          },
        ],
      },
    });
    render(<RunPane token={TOK} n={2} />);

    expect(await screen.findByText("Ticket requirements")).toBeDefined();
    expect(screen.getByText("key := attempt.IdempotencyKey()")).toBeDefined();
    expect(screen.getByText("shown")).toBeDefined();
    expect(screen.getAllByText("left out").length).toBe(2);
    expect(
      screen.getByText("called unmet, which a PR cannot prove"),
    ).toBeDefined();
    expect(screen.getByText("quoted a line the PR removed")).toBeDefined();
  });

  // An earlier finding still open raises the posted verdict: the note says
  // raised, never "lowered after findings were dropped".
  it("says a verdict was raised by open earlier findings", async () => {
    window.history.replaceState({}, "", `/${RUN}#findings`);
    serve(RUN, {
      ...detail,
      detail: {
        ...record,
        decisions: [],
        verdict: { model: "approve", posted: "request_changes" },
      },
    });
    render(<RunPane token={TOK} n={2} />);

    expect(
      await screen.findByText(
        /Verdict raised from “Approve” to “Request changes” to match the PR.s open findings/,
      ),
    ).toBeDefined();
    expect(screen.queryByText(/Verdict lowered/)).toBeNull();
  });

  // In German the summary's German words; an unknown code reads as approve,
  // as the posted summary renders it.
  it("words the verdict in German, an unknown one as approve", async () => {
    await i18n.changeLanguage("de");
    window.history.replaceState({}, "", `/${RUN}#findings`);
    serve(RUN, {
      ...detail,
      detail: {
        ...record,
        decisions: [],
        verdict: { model: "request_changes", posted: "comment" },
      },
    });
    render(<RunPane token={TOK} n={2} />);

    expect(
      await screen.findByText(
        /Urteil von «Änderungen nötig» auf «Freigeben» herabgestuft/,
      ),
    ).toBeDefined();
  });

  it("says why a skipped run has nothing else", async () => {
    serve(RUN, {
      ...detail,
      n: 3,
      outcome: "skipped",
      reason: "head_unchanged",
      cost_usd: null,
      run: null,
      call: null,
      findings: [],
    });
    render(<RunPane token={TOK} n={2} />);
    expect(
      await screen.findByText("HEAD unchanged since last review"),
    ).toBeDefined();
    // No call was made, so nothing went unpriced: a dash, not "unpriced".
    expect(screen.queryByText("unpriced")).toBeNull();
    expect(screen.getByText("Cost").nextElementSibling?.textContent).toBe("—");
  });

  // An ok run whose call row is missing (a refused write, a run from before
  // llm_calls) and whose price is unknown was a real call: unpriced.
  it("keeps an ok run without a call row unpriced", async () => {
    serve(RUN, { ...detail, outcome: "ok", cost_usd: null, call: null });
    render(<RunPane token={TOK} n={2} />);
    await screen.findByText("Cost");
    expect(screen.getByText("Cost").nextElementSibling?.textContent).toBe(
      "unpriced",
    );
  });

  // The tool lane is billed per call: no token count, a dash, never the
  // "not sent" of a lane the gateway left out. Found by its flag, so the
  // dash holds in either language.
  it("dashes the tool lane's tokens in either language", async () => {
    serve(RUN, {
      ...detail,
      call: {
        ...(detail.call as NonNullable<RunDetail["call"]>),
        cost_tool_usage_usd: "0.002000",
      },
    });
    window.history.replaceState({}, "", `/prs/${TOK}/runs/2#cost`);
    try {
      for (const [lng, lane, absent] of [
        ["en", "Tool usage", "not sent"],
        [
          "de",
          i18n.getFixedT("de")("run.laneTool"),
          i18n.getFixedT("de")("run.absent"),
        ],
      ] as const) {
        await i18n.changeLanguage(lng);
        const { unmount } = render(<RunPane token={TOK} n={2} />);
        const tool = (await screen.findByText(lane)).closest("tr");
        expect(tool?.children[1].textContent).toBe("—");
        const write = screen
          .getAllByRole("row")
          .find((r) => r.children[1]?.textContent === absent);
        expect(write).toBeDefined();
        unmount();
      }
    } finally {
      await i18n.changeLanguage("en");
    }
  });

  const call = detail.call as NonNullable<RunDetail["call"]>;

  // A review with tools: the totals stay, each round and each read the
  // model asked for is listed under them.
  it("lists the rounds and the tool calls", async () => {
    window.history.replaceState({}, "", `/${RUN}#cost`);
    serve(RUN, {
      ...detail,
      calls: [
        {
          ...call,
          input_tokens: 11000,
          cache_read_tokens: null,
          output_tokens: 130,
          cost_usd: "0.018",
          total_ms: 8000,
        },
        {
          ...call,
          input_tokens: 30210,
          output_tokens: 2700,
          cost_usd: null,
          total_ms: 50420,
        },
      ],
      detail: {
        ...record,
        stages: [
          { name: "queued", ms: 100 },
          { name: "gateway", ms: 8000 },
          { name: "tools", ms: 900 },
          { name: "queued", ms: 200 },
          { name: "gateway", ms: 50420 },
        ],
        tool_calls: [
          {
            tool: "read_file",
            target: "a.go:1-80",
            outcome: "ok",
            tokens: 912,
          },
          {
            tool: "search_code",
            target: "RetryPolicy",
            outcome: "not_found",
            tokens: 9,
          },
          { tool: "list_dir", target: "", outcome: "rate_limited", tokens: 0 },
        ],
        // A reason never contradicts the calls that were made.
        tools_off: "no room",
      },
    });
    render(<RunPane token={TOK} n={2} />);

    const rows = (title: string) =>
      [
        ...(screen
          .getByRole("heading", { name: title })
          .closest("section")
          ?.querySelectorAll("tbody tr") ?? []),
      ].map((r) => [...r.children].map((c) => c.textContent));
    await screen.findByRole("heading", { name: "Rounds" });
    expect(rows("Rounds")).toEqual([
      ["1", "11'000", "not sent", "130", "$0.02", "8.0s"],
      ["2", "30'210", "28'416", "2'700", "unpriced", "50.4s"],
    ]);
    // An outcome this build does not know still reads as a pill word.
    expect(rows("Tool calls")).toEqual([
      ["read_file", "a.go:1-80", "OK", "912"],
      ["search_code", "RetryPolicy", "Not found", "9"],
      ["list_dir", "—", "Rate limited", "0"],
    ]);
    expect(screen.queryByText(/Reviewed in one call/)).toBeNull();

    // On the timeline a repeated stage carries its round.
    fireEvent.click(screen.getByRole("tab", { name: /Overview/ }));
    expect(screen.getByTitle("AI Gateway call 2: 50.4s")).toBeDefined();
    expect(screen.getByTitle("Tools: 900ms")).toBeDefined();
  });

  it("shows no rounds and no tool calls for a single call", async () => {
    window.history.replaceState({}, "", `/${RUN}#cost`);
    serve(RUN, { ...detail, calls: [call], detail: record });
    render(<RunPane token={TOK} n={2} />);

    expect(
      await screen.findByRole("heading", { name: "AI Gateway call" }),
    ).toBeDefined();
    expect(screen.queryByRole("heading", { name: "Rounds" })).toBeNull();
    expect(screen.queryByRole("heading", { name: "Tool calls" })).toBeNull();
    expect(screen.queryByText(/Reviewed in one call/)).toBeNull();
  });

  it("says why a review ran without tools", async () => {
    window.history.replaceState({}, "", `/${RUN}#cost`);
    serve(RUN, {
      ...detail,
      calls: [call],
      detail: {
        ...record,
        tools_off: "the model's profile has no tool support",
      },
    });
    render(<RunPane token={TOK} n={2} />);

    expect(
      await screen.findByText(
        "Reviewed in one call: the model's profile has no tool support",
      ),
    ).toBeDefined();
    expect(screen.queryByRole("heading", { name: "Tool calls" })).toBeNull();
  });

  // Arrow keys move along the strip, wrapping, and the hash follows.
  it("moves between tabs with the arrow keys", async () => {
    serve(RUN, detail);
    window.history.replaceState({}, "", `/prs/${TOK}/runs/2`);
    render(<RunPane token={TOK} n={2} />);
    const overview = await screen.findByRole("tab", { name: /Overview/ });
    fireEvent.keyDown(overview, { key: "ArrowLeft" });
    const input = screen.getByRole("tab", { name: /Prompt and files/ });
    expect(input.getAttribute("aria-selected")).toBe("true");
    expect(document.activeElement).toBe(input);
    expect(window.location.hash).toBe("#input");
    fireEvent.keyDown(input, { key: "ArrowRight" });
    expect(overview.getAttribute("aria-selected")).toBe("true");
    expect(window.location.hash).toBe("");
    expect(screen.getByRole("tabpanel").id).toBe("run-panel-overview");
  });
});
