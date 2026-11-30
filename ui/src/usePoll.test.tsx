import { render, screen, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { usePoll } from "./usePoll";

function Probe({ interval }: { interval?: number }) {
  const { data, failed } = usePoll<{ n: number }>("live", interval);
  if (failed) return <p>failed</p>;
  if (!data) return <p>loading</p>;
  return <p>n={data.n}</p>;
}

/** PathProbe reports the data AND whether it still belongs to the path being
 *  asked for, so a path change can be observed mid-flight. */
function PathProbe({ path }: { path: string }) {
  const { data, stale } = usePoll<{ n: number }>(path);
  if (!data) return <p>loading</p>;
  return (
    <p>
      n={data.n} {stale ? "stale" : "fresh"}
    </p>
  );
}

/** SleepProbe shows the count and whether the hook calls its data asleep. */
function SleepProbe({ interval }: { interval: number }) {
  const { data, asleep } = usePoll<{ n: number }>("live", interval);
  if (!data) return <p>loading</p>;
  return (
    <p>
      n={data.n} {asleep ? "asleep" : "awake"}
    </p>
  );
}

let visibility: DocumentVisibilityState = "visible";
function setVisibility(v: DocumentVisibilityState) {
  visibility = v;
  document.dispatchEvent(new Event("visibilitychange"));
}

afterEach(() => {
  vi.useRealTimers();
  vi.unstubAllGlobals();
  visibility = "visible";
  // @ts-expect-error: the tests' own property, removed after each
  delete document.visibilityState;
});
beforeEach(() => {
  vi.useFakeTimers({ shouldAdvanceTime: true });
});

describe("usePoll", () => {
  // The bug this exists for: every tick used to abort the request in flight,
  // so a response slower than the interval was cancelled a moment before it
  // arrived, every time. The AbortError path returns before setFailed, so
  // the page sat on its skeleton forever and never said anything was wrong.
  it("lets a response slower than the interval land", async () => {
    let resolve!: (v: unknown) => void;
    const slow = new Promise((r) => {
      resolve = r;
    });
    let calls = 0;

    vi.stubGlobal(
      "fetch",
      vi.fn(async (_url: string, init?: { signal?: AbortSignal }) => {
        calls += 1;
        await slow;
        if (init?.signal?.aborted)
          throw Object.assign(new Error("aborted"), { name: "AbortError" });
        return { ok: true, status: 200, json: async () => ({ n: calls }) };
      }),
    );

    render(<Probe interval={50} />);
    expect(screen.getByText("loading")).toBeDefined();

    // Several intervals pass while the first request is still outstanding.
    await vi.advanceTimersByTimeAsync(250);
    // Skipped, not stacked: one request is in flight, not six.
    expect(calls).toBe(1);

    resolve(null);
    await waitFor(() => expect(screen.getByText("n=1")).toBeDefined());
  });

  it("keeps polling after a slow response lands", async () => {
    let calls = 0;
    vi.stubGlobal(
      "fetch",
      vi.fn(async () => {
        calls += 1;
        return { ok: true, status: 200, json: async () => ({ n: calls }) };
      }),
    );

    render(<Probe interval={50} />);
    await waitFor(() => expect(screen.getByText("n=1")).toBeDefined());

    await vi.advanceTimersByTimeAsync(120);
    await waitFor(() => expect(calls).toBeGreaterThan(1));
  });

  // A dropped request says so, rather than showing stale data as current or
  // hanging on the skeleton.
  it("reports a failure", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn(async () => ({ ok: false, status: 500, json: async () => ({}) })),
    );

    render(<Probe />);
    await waitFor(() => expect(screen.getByText("failed")).toBeDefined());
  });

  // A refresh that fails keeps the last good reading on screen: a live panel
  // showing a value a few seconds old beats one that blanks itself.
  it("keeps the last good data when a refresh fails", async () => {
    let calls = 0;
    vi.stubGlobal(
      "fetch",
      vi.fn(async () => {
        calls += 1;
        if (calls === 1)
          return { ok: true, status: 200, json: async () => ({ n: 1 }) };
        return { ok: false, status: 500, json: async () => ({}) };
      }),
    );

    render(<Probe interval={50} />);
    await waitFor(() => expect(screen.getByText("n=1")).toBeDefined());

    await vi.advanceTimersByTimeAsync(120);
    await waitFor(() => expect(calls).toBeGreaterThan(1));
    // Still the reading, not a blank.
    expect(screen.queryByText("loading")).toBeNull();
  });
  // Switching a filter asks a different question. The old answer stays on
  // screen (blanking swaps the whole page for a skeleton) but must not be
  // presented as the answer to the new one: ok rows under a Failed filter.
  it("marks data stale while the path it came from is no longer the one asked for", async () => {
    let release!: (v: unknown) => void;
    const held = new Promise((r) => {
      release = r;
    });
    let calls = 0;
    vi.stubGlobal(
      "fetch",
      vi.fn(async () => {
        calls += 1;
        if (calls === 1)
          return { ok: true, status: 200, json: async () => ({ n: 1 }) };
        await held;
        return { ok: true, status: 200, json: async () => ({ n: 2 }) };
      }),
    );

    const { rerender } = render(<PathProbe path="runs" />);
    await waitFor(() => expect(screen.getByText(/n=1 fresh/)).toBeDefined());

    // Ask a different question; the second response has not landed yet.
    rerender(<PathProbe path="runs?outcome=failed" />);
    await waitFor(() => expect(screen.getByText(/n=1 stale/)).toBeDefined());

    release(null);
    await waitFor(() => expect(screen.getByText(/n=2 fresh/)).toBeDefined());
  });

  // A hidden tab reads nothing: /live is a database read every 3 s, and a
  // dashboard left open in a background tab ran it all day. Back in view,
  // it refreshes at once rather than waiting out the interval.
  it("skips ticks while the tab is hidden and refreshes on return", async () => {
    let calls = 0;
    vi.stubGlobal(
      "fetch",
      vi.fn(async () => {
        calls += 1;
        return { ok: true, status: 200, json: async () => ({ n: calls }) };
      }),
    );
    Object.defineProperty(document, "visibilityState", {
      configurable: true,
      get: () => visibility,
    });

    // An interval far past waitFor's second: only the return can explain a
    // second request.
    render(<SleepProbe interval={60_000} />);
    await waitFor(() => expect(screen.getByText("n=1 awake")).toBeDefined());

    setVisibility("hidden");
    await waitFor(() => expect(screen.getByText("n=1 asleep")).toBeDefined());
    await vi.advanceTimersByTimeAsync(300_000);
    expect(calls).toBe(1);

    setVisibility("visible");
    await waitFor(() => expect(screen.getByText("n=2 awake")).toBeDefined());
    expect(calls).toBe(2);
  });

  // A failure belongs to the path that failed. A flag left over from the
  // old path read as the new path's failure until a request landed: the
  // page took back the span just clicked and showed a stale note for a
  // request that had not failed.
  it("does not carry a failure over to a new path", async () => {
    let release!: (v: unknown) => void;
    const held = new Promise((r) => {
      release = r;
    });
    let newPathFails = false;
    // The first path loads, then its refreshes fail.
    let aFails = false;
    const answer = (ok: boolean, n: number) =>
      ok
        ? { ok: true, status: 200, json: async () => ({ n }) }
        : { ok: false, status: 500, json: async () => ({}) };
    vi.stubGlobal(
      "fetch",
      vi.fn(async (url: string) => {
        if (url.endsWith("/a")) return answer(!aFails, 1);
        await held;
        return answer(!newPathFails, 2);
      }),
    );
    function FailProbe({ path }: { path: string }) {
      const { data, failed, stale } = usePoll<{ n: number }>(path, 50);
      return (
        <p>
          n={data?.n ?? "-"} {failed ? "failed" : "ok"}{" "}
          {stale ? "stale" : "fresh"}
        </p>
      );
    }
    const { rerender } = render(<FailProbe path="a" />);
    await waitFor(() => expect(screen.getByText("n=1 ok fresh")).toBeDefined());
    aFails = true;
    await vi.advanceTimersByTimeAsync(60);
    await waitFor(() =>
      expect(screen.getByText("n=1 failed fresh")).toBeDefined(),
    );

    // A new path, still loading: not failed, only stale.
    rerender(<FailProbe path="b" />);
    await waitFor(() => expect(screen.getByText("n=1 ok stale")).toBeDefined());

    // Its own failure is.
    newPathFails = true;
    release(null);
    await waitFor(() =>
      expect(screen.getByText("n=1 failed stale")).toBeDefined(),
    );
  });

  // A refresh of the SAME path is not stale: it is the same question, and
  // dimming the table on every tick would be a flicker.
  it("does not mark a plain refresh stale", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn(async () => ({
        ok: true,
        status: 200,
        json: async () => ({ n: 7 }),
      })),
    );

    render(<PathProbe path="runs" />);
    await waitFor(() => expect(screen.getByText(/n=7 fresh/)).toBeDefined());
    expect(screen.queryByText(/stale/)).toBeNull();
  });
});
