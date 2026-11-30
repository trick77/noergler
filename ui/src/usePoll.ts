import { useEffect, useRef, useState } from "react";
import { get } from "./api";

export interface Poll<T> {
  data: T | null;
  /** The last request for the CURRENT path failed. A failure of a path the
   *  caller has since changed away from is not this one's. */
  failed: boolean;
  /** True while data belongs to a path the caller has since changed away
   *  from, so the caller can show it as on its way out rather than as the
   *  answer to what is now being asked. */
  stale: boolean;
  /** When data last arrived (ms epoch), null before the first. A caller
   *  showing a clock against stale data reads it off this, not the wall. */
  updatedAt: number | null;
  /** True from the moment a polling tab is hidden until the first refresh
   *  after it is back: the data is as old as the hide, and a clock counting
   *  on against it would show a finished review as running for hours. A
   *  caller freezes its clock on it, as on failed. */
  asleep: boolean;
}

/** usePoll fetches one endpoint and, when intervalMs is given, keeps it
 *  fresh.
 *
 *  A failed refresh keeps the last good data on screen and only flags the
 *  failure: a live panel that blanks itself on one dropped request is less
 *  useful than one showing a reading a few seconds old. The blank state is
 *  reserved for having nothing at all.
 *
 *  Every request is aborted on unmount and before the next one, so a slow
 *  response cannot land after the component is gone or overwrite a newer one. */
export function usePoll<T>(path: string, intervalMs?: number): Poll<T> {
  const [data, setData] = useState<T | null>(null);
  // Which path's last request failed, null when it succeeded. Tied to the
  // path, not a bare flag: a flag set by the old path read as the new
  // path's failure on every path change until a request landed, so a page
  // showed a stale note (and took back its pill) for a span still loading.
  const [failedPath, setFailedPath] = useState<string | null>(null);
  const failed = failedPath === path;
  const [updatedAt, setUpdatedAt] = useState<number | null>(null);
  const [asleep, setAsleep] = useState(false);
  // Held in a ref so the effect does not re-run when data arrives, which
  // would restart the interval on every tick.
  const alive = useRef(true);

  // Which path the data on screen came from. A caller that changes the path
  // - a filter, say - is asking a different question, and the old answer is
  // no longer an answer to it.
  //
  // The data is NOT cleared: a page renders its skeleton for a null, so
  // clearing would swap the whole page, tiles and controls included, on
  // every filter click. It is reported as stale instead, and the caller
  // dims what it is still showing.
  const [dataPath, setDataPath] = useState<string | null>(null);
  const stale = data !== null && dataPath !== path;

  useEffect(() => {
    alive.current = true;
    let controller: AbortController | null = null;
    let inFlight = false;

    const run = async () => {
      // A tick while a request is still running is SKIPPED, not a reason to
      // abort and retry. Aborting each time meant a response slower than the
      // interval never landed: the AbortError returns below before
      // setFailed, so the page sat on its loading skeleton forever while
      // every request was cancelled a moment before it arrived. /live does a
      // DB read on every poll, so 3s is well within reach.
      if (inFlight) return;
      inFlight = true;
      controller = new AbortController();
      try {
        const next = await get<T>(path, controller.signal);
        if (!alive.current) return;
        setData(next);
        setDataPath(path);
        setUpdatedAt(Date.now());
        setFailedPath(null);
        setAsleep(false);
      } catch (err) {
        if ((err as Error).name === "AbortError" || !alive.current) return;
        setFailedPath(path);
      } finally {
        inFlight = false;
      }
    };

    // A hidden tab skips its ticks: /live is a database read every 3 s, and
    // a dashboard left in a background tab ran it all day for nobody. Back
    // in view it refreshes at once, and the interval starts over from there,
    // so the next tick is a full interval later, not a second read at once.
    const hidden = () => document.visibilityState === "hidden";
    const tick = () => {
      if (!hidden()) void run();
    };
    let id: number | undefined;
    const arm = () => {
      if (id) window.clearInterval(id);
      id = intervalMs ? window.setInterval(tick, intervalMs) : undefined;
    };
    const onVisibility = () => {
      if (hidden()) {
        setAsleep(true);
        return;
      }
      void run();
      arm();
    };

    void run();
    arm();
    if (intervalMs) document.addEventListener("visibilitychange", onVisibility);
    return () => {
      // Unmount still aborts: that request's result has nowhere to go.
      alive.current = false;
      controller?.abort();
      if (id) window.clearInterval(id);
      document.removeEventListener("visibilitychange", onVisibility);
    };
  }, [path, intervalMs]);

  return { data, failed, stale, updatedAt, asleep };
}

/** useNow ticks a clock so an elapsed display advances without refetching.
 *  ../rongo's 500ms tick, for the same reason: the data has not changed, only
 *  how long ago it was. */
export function useNow(ms = 1000): number {
  const [now, setNow] = useState(() => Date.now());
  useEffect(() => {
    const id = window.setInterval(() => setNow(Date.now()), ms);
    return () => window.clearInterval(id);
  }, [ms]);
  return now;
}
