// A page's view state that rides the URL: a query parameter (a span, a
// search) or the hash (a tab), so a view can be shared and a reload keeps
// it. Every write is replaceState: a click or a keystroke is no history
// entry.

/** readParam is ?name= as the URL carries it, "" when absent. */
export function readParam(name: string): string {
  return new URLSearchParams(window.location.search).get(name) ?? "";
}

/** writeParam puts ?name=value in the URL, touching only that parameter:
 *  the default is its absence, and any other parameter stays as it was.
 *  path is the page's path, the current one unless the caller moves it. */
export function writeParam(
  name: string,
  value: string,
  dflt: string,
  path: string = window.location.pathname,
) {
  const params = new URLSearchParams(window.location.search);
  if (value === dflt) params.delete(name);
  else params.set(name, value);
  // encodeURIComponent, not URLSearchParams' form encoding: a space is %20
  // in the address bar, never "+".
  const search = [...params]
    .map(([k, v]) => `${encodeURIComponent(k)}=${encodeURIComponent(v)}`)
    .join("&");
  // The hash (a tab) is another piece of view state: it stays.
  const url = path + (search ? `?${search}` : "") + window.location.hash;
  const { pathname, search: was, hash } = window.location;
  if (pathname + was + hash !== url) {
    window.history.replaceState({}, "", url);
  }
}

/** hashValue is the hash when it names one of `options`, else `dflt`. */
export function hashValue<T extends string>(options: readonly T[], dflt: T): T {
  const h = window.location.hash.slice(1);
  return (options as readonly string[]).includes(h) ? (h as T) : dflt;
}

/** writeHash puts `next` in the hash; the default is no hash. The path and
 *  the query (a span, a search) stay as they are. */
export function writeHash(next: string, dflt: string) {
  const { pathname, search } = window.location;
  window.history.replaceState(
    {},
    "",
    pathname + search + (next === dflt ? "" : `#${next}`),
  );
}
