// Formatters. Every number a person reads passes through one of these, so
// the page never decides locally how money or a duration looks. Their words
// come from the i18n catalog; the shapes of numbers do not change with it.
import type { Metrics } from "./api";
import i18n from "./i18n";
import { en, type Catalog } from "./i18n/en";

/** locale is the Intl locale of every count and date on the page: Swiss in
 *  either language, only the words translated (user, 2026-11-15). en-CH
 *  keeps 1'540 and 02.10.2026, 14:05, and only a month name follows the
 *  language: "2 Oct" next to de-CH's "2. Okt.". Never the browser's locale,
 *  so the header's switch is the only thing that changes a word. Money is
 *  not here: it is rounded as a string (money) and stays ungrouped. */
export function locale(): "de-CH" | "en-CH" {
  return i18n.language === "de" ? "de-CH" : "en-CH";
}

/** num is a count for a person to read, grouped the Swiss way; a dash for
 *  none. */
export function num(n: number | null | undefined): string {
  return n === null || n === undefined ? "—" : n.toLocaleString(locale());
}

/** calendarDay reads the Y-M-D the server wrote, as a UTC timestamp, with no
 *  reference to the viewer's zone. Returns null for anything unparseable, so
 *  a bad pair renders an empty window rather than 400 wrong days. */
export function calendarDay(iso: string): number | null {
  const m = /^(\d{4})-(\d{2})-(\d{2})/.exec(iso);
  if (m === null) return null;
  return Date.UTC(Number(m[1]), Number(m[2]) - 1, Number(m[3]));
}

/** dayMonth is a "YYYY-MM-DD" day as day and short month, e.g. "2 Oct", read
 *  off the string in UTC: through the viewer's clock a +02:00 server's day
 *  shifts back one in New York. */
export function dayMonth(day: string): string {
  const d = calendarDay(day);
  if (d === null) return day;
  return new Intl.DateTimeFormat(locale(), {
    day: "numeric",
    month: "short",
    timeZone: "UTC",
  }).format(new Date(d));
}

/** weekdayDay is a "YYYY-MM-DD" day with its weekday, e.g. "Wed, 11 Nov",
 *  read off the string in UTC like dayMonth. */
export function weekdayDay(day: string): string {
  const d = calendarDay(day);
  if (d === null) return day;
  return new Intl.DateTimeFormat(locale(), {
    weekday: "short",
    day: "numeric",
    month: "short",
    timeZone: "UTC",
  }).format(new Date(d));
}

/** date is a "YYYY-MM-DD" day as when() prints one, 02.10.2026, read off the
 *  string in UTC like dayMonth. */
export function date(day: string): string {
  const d = calendarDay(day);
  if (d === null) return day;
  return new Date(d).toLocaleDateString(locale(), {
    day: "2-digit",
    month: "2-digit",
    year: "numeric",
    timeZone: "UTC",
  });
}

/** sentence is a server's text with its first letter a capital. */
export function sentence(s: string): string {
  return s.charAt(0).toUpperCase() + s.slice(1);
}

/** isWeekend sayswhether a "YYYY-MM-DD" day is a Saturday or Sunday. */
export function isWeekend(day: string): boolean {
  const d = calendarDay(day);
  if (d === null) return false;
  const dow = new Date(d).getUTCDay();
  return dow === 0 || dow === 6;
}

/** changePct is the step from `before` to `now` in whole percent, or null
 *  where a zero before has no percentage. A caller colouring the change
 *  reads its sign here, never off change()'s text. */
export function changePct(now: number, before: number): number | null {
  if (!(before > 0) || !Number.isFinite(now)) return null;
  return Math.round(((now - before) / before) * 100);
}

/** change prints a changePct as a signed whole percent ("+13 %", "−4 %",
 *  "±0 %"). */
export function change(pct: number): string {
  const sign = pct > 0 ? "+" : pct < 0 ? "−" : "±";
  return `${sign}${num(Math.abs(pct))} %`;
}

/** windowTitle names the window the API actually answered with, rather than
 *  the one the page assumed it asked for: "the last 30 days". The page
 *  always asks with ?days=, so the server's month window never reaches it. */
export function windowTitle(m: Pick<Metrics, "since" | "until">): string {
  // Server days off the strings, like calendarDay's other callers; a bad
  // pair counts zero rather than guessing.
  const start = calendarDay(m.since);
  const end = calendarDay(m.until);
  const count =
    start === null || end === null || end < start
      ? 0
      : Math.round((end - start) / 86_400_000);
  return i18n.t("metrics.lastDays", { count });
}

/** money renders the API's decimal string, rounded to cents.
 *
 *  null is "unpriced", never $0.00: a run the gateway did not price is not a
 *  free run, and showing a zero invents a fact. A priced sub-cent run does
 *  read $0.00, which is what rounding to cents means; the two stay
 *  distinguishable because only one of them says "unpriced".
 *
 *  Rounding happens HERE, at render, and nowhere else: the wire keeps its
 *  exact decimal string, the DB stays BIGINT nano-USD and the riptide edge
 *  keeps every digit. The string is rounded AS a string rather than parsed,
 *  because a float cannot hold it: Number("1.005") is 1.00499..., so
 *  toFixed(2) answers $1.00. A 3-decimal string ending in 5 is the common
 *  case here, not a corner. */
export function money(usd: string | null): string {
  if (usd === null) return i18n.t("common.unpriced");
  return `$${roundTo(usd, 2)}`;
}

/** moneyFine is money at four decimals, for an eval run's cost per case: at
 *  cents a cheap model would read $0.00. */
export function moneyFine(usd: string | null): string {
  if (usd === null) return i18n.t("common.unpriced");
  return `$${roundTo(usd, 4)}`;
}

/** moneyTick formats a cost axis with the fewest decimals (at least two, at
 *  most six) that print every tick exactly: a fixed toFixed(2) printed every
 *  tick of a sub-cent axis as $0.00, and a step of 0.0075 needs four.
 *  Ticks are axis positions, not amounts, so a float is fine. */
export function moneyTick(ticks: number[]): (v: number) => string {
  let decimals = 2;
  const exact = (v: number) =>
    Math.abs(Number(v.toFixed(decimals)) - v) < 1e-12;
  while (decimals < 6 && !ticks.every(exact)) decimals++;
  return (v) => `$${v.toFixed(decimals)}`;
}

/** roundTo rounds a decimal string half-up, on the digits. A string that is
 *  not a plain decimal is returned unchanged rather than mangled: it came
 *  from the API, and inventing a number for it would be worse than showing
 *  what arrived. */
function roundTo(usd: string, places: number): string {
  const m = /^(-?)(\d+)(?:\.(\d*))?$/.exec(usd.trim());
  if (m === null) return usd;
  const [, sign, whole, frac = ""] = m;

  // The first decimal cut off decides. A digit beyond it cannot change a
  // half-up rounding it has already settled, so the rest is not consulted.
  const units = BigInt(whole + frac.padEnd(places, "0").slice(0, places));
  const rounded = frac.charCodeAt(places) >= 53 ? units + 1n : units;

  const digits = rounded.toString().padStart(places + 1, "0");
  return `${sign}${digits.slice(0, -places)}.${digits.slice(-places)}`;
}

/** when is a timestamp in the viewer's zone, 02.10.2026, 14:05, with the
 *  seconds for a run's own header. Fields spelled out, never dateStyle: a
 *  style picks a different shape per locale (de-CH short has a two-digit
 *  year, en-CH medium spells the month), and the switch must not change
 *  how a date looks. */
export function when(iso: string, seconds = false): string {
  return new Date(iso).toLocaleString(locale(), {
    day: "2-digit",
    month: "2-digit",
    year: "numeric",
    hour: "2-digit",
    minute: "2-digit",
    ...(seconds ? { second: "2-digit" } : {}),
  });
}

/** duration is a wall-clock span for a table cell. */
export function duration(ms: number | null): string {
  if (ms === null) return "—";
  if (ms < 1000) return `${ms}ms`;
  const s = ms / 1000;
  // Compared after rounding to the tenth it prints with: 59960ms is 59.96s,
  // under a minute, and printed "60.0s".
  const tenths = Math.round(ms / 100) / 10;
  if (tenths < 60) return `${tenths.toFixed(1)}s`;
  // Round to whole seconds FIRST, then split. Rounding the remainder
  // independently of the minutes prints "1m 60s" for 119500ms: the minutes
  // floor to 1 while the 59.5s remainder rounds up to 60.
  const total = Math.round(s);
  return `${Math.floor(total / 60)}m ${total % 60}s`;
}

/** ago is a coarse relative time. Coarse on purpose: a live panel that
 *  re-renders a seconds counter every tick draws the eye to the clock rather
 *  than to what changed. */
export function ago(iso: string | null, now: number = Date.now()): string {
  if (iso === null) return i18n.t("common.never");
  const then = new Date(iso).getTime();
  if (Number.isNaN(then)) return "—";
  const s = Math.max(0, Math.round((now - then) / 1000));
  if (s < 10) return i18n.t("common.justNow");
  if (s < 60) return i18n.t("common.secondsAgo", { count: s });
  const m = Math.floor(s / 60);
  if (m < 60) return i18n.t("common.minutesAgo", { count: m });
  const h = Math.floor(m / 60);
  if (h < 24) return i18n.t("common.hoursAgo", { count: h });
  return i18n.t("common.daysAgo", { count: Math.floor(h / 24) });
}

/** pollClock is the clock a polled page reads its ages against: frozen at
 *  the last reading while the refresh fails or the tab sleeps, so rows that
 *  are not being refreshed do not age on as if they were live. */
export function pollClock(
  p: { failed: boolean; asleep: boolean; updatedAt: number | null },
  wall: number,
): number {
  return (p.failed || p.asleep) && p.updatedAt !== null ? p.updatedAt : wall;
}

/** commitRange is a run's commits as short hashes, "from → to", or the
 *  head alone; null without a head. */
export function commitRange(run: {
  from_commit?: string;
  to_commit?: string;
}): string | null {
  if (!run.to_commit) return null;
  const from = run.from_commit ? `${run.from_commit.slice(0, 7)} → ` : "";
  return from + run.to_commit.slice(0, 7);
}

/** runKindWord is what started a run: a mention, else noergler on its own. */
export function runKindWord(kind: string): string {
  return kind === "mention" ? i18n.t("run.mention") : i18n.t("run.auto");
}

/** elapsedSince is the live "running for" figure. */
export function elapsedSince(iso: string, now: number = Date.now()): string {
  const then = new Date(iso).getTime();
  if (Number.isNaN(then)) return "—";
  return duration(Math.max(0, now - then));
}

/** compact abbreviates a count (tokens, LOC). Thousands separators at this
 *  magnitude make a table column that is mostly punctuation. The suffix is
 *  picked after rounding: 999,960 is 1.0M, never 1000.0K. */
export function compact(n: number): string {
  if (n < 1000) return String(n);
  const k = (n / 1000).toFixed(1);
  if (Number(k) < 1000) return `${k}K`;
  return `${(n / 1_000_000).toFixed(1)}M`;
}

/** outcomeTone maps an outcome to its pill. Four tones, not one per
 *  outcome: ok, a decision the pipeline made, something that went wrong, and
 *  none for no value at all (a team that never ran), grey because it is none
 *  of the three. Only outcomeTone uses none: teamTone keeps an empty state
 *  red on purpose, since the server always names one. The pill always
 *  carries the word too, because the
 *  ok/skip/fail hues sit at dE 7.6 under protanopia and colour alone would
 *  not separate them. A fifth, quiet, is the Teams page's "not set up" (a
 *  shared account, riptide off): a fact, not a state that wants attention. */
export type Tone = "ok" | "skip" | "fail" | "none" | "quiet";

export function outcomeTone(outcome: string): Tone {
  if (outcome === "ok") return "ok";
  if (outcome === "") return "none";
  if (outcome === "skipped") return "skip";
  return "fail";
}

/** outcomeWord is the word on a run's outcome pill. A skip names its reason;
 *  a skip whose reason this build does not know still says "skipped", so a
 *  row written by a newer binary never renders blank. Every skip keeps the
 *  skip tone, so the Skipped filter and counts still read as one group. */
export function outcomeWord(outcome: string, reason?: string): string {
  if (outcome !== "skipped") {
    return known("outcome", outcome)
      ? i18n.t(`outcome.${outcome}`)
      : readable(outcome);
  }
  return reason && known("skipWord", reason)
    ? i18n.t(`skipWord.${reason}`)
    : i18n.t("outcome.skipped");
}

/** actWord is the pill word of a feed row that is no review (an
 *  engagement, a fix, a SNAPSHOT task), capitalised like every pill word
 *  (user, 2026-11-17). A fix's "refused" is Bitbucket's, an engagement's
 *  the cost cap's: two words for one code. A code this build lacks reads
 *  as readable() does. */
export function actWord(act: string, outcome: string): string {
  const key = act === "fix" && outcome === "refused" ? "refused_fix" : outcome;
  return Object.hasOwn(en.runs.actOutcome, key)
    ? i18n.t(`runs.actOutcome.${key as keyof Catalog["runs"]["actOutcome"]}`)
    : readable(outcome);
}

/** readable is the one fallback for a code this build has no word for (a
 *  newer binary wrote it): the code with spaces for underscores, capitalised
 *  like every pill word, and a dash for no code at all, so a pill is never
 *  blank. */
function readable(code: string): string {
  if (code === "") return "—";
  const words = code.replaceAll("_", " ");
  return words.charAt(0).toUpperCase() + words.slice(1);
}

/** outcomeTitle is the pill's tooltip: a skip's long reason, and for a
 *  failure the stored code (too_large), which is what the log and the
 *  database say. The pill shows a reader's word; the code an operator greps
 *  for stays one hover away, marked as a code so a German reader does not
 *  take it for a missed translation. */
export function outcomeTitle(
  outcome: string,
  reason?: string,
  serverLabel?: string,
): string | undefined {
  if (outcome === "ok" || outcome === "") return undefined;
  if (outcome === "skipped") return reasonLabel(reason, serverLabel);
  return codeText(outcome);
}

/** codeText marks a stored code as one ("Code: too_large") wherever the UI
 *  shows a code: on a failure's tooltip next to its word, or in place of a
 *  word this build lacks. The thing to grep for, never mistaken for a missed
 *  translation. */
function codeText(code: string): string {
  return i18n.t("common.code", { code });
}

/** known narrows a stored code to a key of its catalog group, so the lookup
 *  below it stays type-checked: a renamed group or a misspelt prefix fails
 *  the build instead of every pill quietly falling back. A code the catalog
 *  does not know (a newer binary wrote it) answers false and takes the
 *  caller's fallback. Asked of en: de mirrors its keys exactly (satisfies
 *  Catalog), so the answer holds for either language.
 *
 *  Only the plain code -> word groups qualify. A nested group (faq) or one
 *  with {{placeholders}} (common) would let a caller render an object or a
 *  raw template. */
type CodeGroup =
  | "outcome"
  | "skipWord"
  | "reason"
  | "teamState"
  | "severity"
  | "stage"
  | "sent"
  | "decision"
  | "blockingOutcome"
  | "claimPosted"
  | "dropReason"
  | "complianceDrop"
  | "callKind"
  | "prState"
  | "verdict";

/** known tells a code the catalog has from one a newer binary wrote, which
 *  the page prints as it came. */
export function known<G extends CodeGroup>(
  group: G,
  code: string,
): code is Extract<keyof Catalog[G], string> {
  return Object.hasOwn(en[group], code);
}

/** reasonLabel is the long form of a skip reason, for a tooltip or a
 *  table. Keys are review.SkipReason values, stored and stable; a code this
 *  build does not know falls back to the label the server sent, then to the
 *  code, marked as one (codeText): what an operator greps for. */
export function reasonLabel(
  reason?: string,
  serverLabel?: string,
): string | undefined {
  if (!reason) return serverLabel || undefined;
  return known("reason", reason)
    ? i18n.t(`reason.${reason}`)
    : serverLabel || codeText(reason);
}

/** severityWord is a finding's severity as the reader's word. The stored
 *  value is the model's own, so an unexpected one prints readably. */
export function severityWord(severity: string): string {
  return known("severity", severity)
    ? i18n.t(`severity.${severity}`)
    : readable(severity);
}

/** severityTone: red for an issue, grey for a suggestion (the model's two
 *  severities, review.txt) and for anything else. The word on the pill keeps
 *  it from being colour alone. */
export function severityTone(severity: string): Tone {
  return severity === "issue" ? "fail" : "none";
}

/** teamTone maps a team's state to its pill.
 *
 *  no_repos is ochre, not green and not red: the team is configured and
 *  running, and it is also reviewing nothing. Green would claim it is
 *  working; red would claim it is broken. Ochre is "your move", which is
 *  exactly right, because somebody has to claim a repository. */
export function teamTone(state: string): Tone {
  // No "" case: the server always names the state, so an empty one is a
  // broken contract and stays red like any unknown state. (An empty outcome
  // is different: a team that never ran really has none.)
  if (state === "ready") return "ok";
  if (state === "no_repos") return "skip";
  return "fail";
}

/** teamStateLabel is the word on the pill. An unknown state prints readably
 *  (readable) rather than rendering blank, and teamStateTitle keeps its
 *  stored code on the tooltip. */
export function teamStateLabel(state: string): string {
  return known("teamState", state)
    ? i18n.t(`teamState.${state}`)
    : readable(state);
}

/** teamStateTitle is the code of a state this build has no word for, the
 *  thing to grep for; a known state needs no tooltip. */
export function teamStateTitle(state: string): string | undefined {
  // An empty state is a broken contract (teamTone paints it red), so it
  // gets a tooltip too, naming the empty value.
  return known("teamState", state) ? undefined : codeText(state || '""');
}

/** repoUrl is the repo a PR tag names, and the PR's id; null without a
 *  Bitbucket base or a parseable tag. prUrl and sourceUrl both build on it. */
function repoUrl(
  tag: string,
  base: string,
): { repo: string; id: string } | null {
  if (base === "") return null;
  const m = /^([^/]+)\/([^#]+)#(\d+)$/.exec(tag);
  if (m === null) return null;
  const [, project, repo, id] = m;
  return {
    repo: `${base}/projects/${encodeURIComponent(project)}/repos/${encodeURIComponent(repo)}`,
    id,
  };
}

/** prUrl turns a PROJECT/repo#id tag into its Bitbucket URL, or null when it
 *  cannot: an empty base (BITBUCKET_URL unset) or a tag that does not have
 *  that shape. The caller renders plain text for a null rather than a broken
 *  href.
 *
 *  The tag is built by string formatting on the server, not by a parser, so
 *  this one must not assume it parses.
 *
 *  This is the BROWSER url, which is why it carries no /rest/api/1.0: the
 *  Go client's prPath builds the REST path for the same pull request and is
 *  deliberately a different shape. */
export function prUrl(tag: string, base: string): string | null {
  const r = repoUrl(tag, base);
  return r === null ? null : `${r.repo}/pull-requests/${r.id}`;
}

/** commentUrl is a finding's or a call's comment on the PR, null without
 *  one or without the PR's URL. */
export function commentUrl(
  pr: string | null,
  f: { comment_id: number | null },
): string | null {
  if (pr === null || f.comment_id === null) return null;
  return `${pr}/overview?commentId=${f.comment_id}`;
}

/** sourceUrl is a file at a commit, scrolled to a line, in Bitbucket's
 *  browser; null without a Bitbucket base, a parseable tag or a commit. */
export function sourceUrl(
  tag: string,
  base: string,
  file: string,
  line: number,
  commit: string | undefined,
): string | null {
  const r = repoUrl(tag, base);
  if (r === null || !commit) return null;
  const path = file.split("/").map(encodeURIComponent).join("/");
  return `${r.repo}/browse/${path}?at=${encodeURIComponent(commit)}#${line}`;
}

/** compareNames orders two team display names the way the page reads them:
 *  case and accents folded, so "Diecibärg" files under D rather than after
 *  Z, and digits as numbers, so "Squad 2" comes before "Squad 10". */
function compareNames(a: string, b: string): number {
  return collator(true).compare(a, b);
}

/** compareText orders plain strings (slugs, labels) in the page's locale. */
export function compareText(a: string, b: string): number {
  return collator(false).compare(a, b);
}

/** One Intl.Collator per locale and kind, built once: localeCompare with an
 *  explicit locale builds a new one on every comparison, and the tables sort
 *  on every poll. The page's Swiss locale, never the browser's. */
const collators = new Map<string, Intl.Collator>();
function collator(names: boolean): Intl.Collator {
  const key = `${locale()}:${names}`;
  let c = collators.get(key);
  if (!c) {
    c = new Intl.Collator(
      locale(),
      names ? { sensitivity: "base", numeric: true } : undefined,
    );
    collators.set(key, c);
  }
  return c;
}

/** sortedByName is the order of every team table: by display name, never
 *  ranked by spend or activity, which are columns. The live page is time
 *  based (byLastRun); the Teams page groups by state first, then by name.
 *
 *  Equal names fall back to the id (slug): two teams may display the same
 *  name, and without the tie-break they keep whatever order the server sent,
 *  which for by_team moves with spend, so rows swapped between polls.
 *
 *  A COPY, never in place: the array comes from the poller and is reused
 *  between renders, so sorting it where it lies mutates state React is
 *  holding (by_team's own spend order picks the charted teams). */
export function sortedByName<T>(
  rows: T[],
  name: (r: T) => string,
  id: (r: T) => string,
): T[] {
  return [...rows].sort(
    (a, b) => compareNames(name(a), name(b)) || compareText(id(a), id(b)),
  );
}

/** byName is sortedByName for the roster. The server's own order is by
 *  slug, which looks arbitrary once the page stops printing slugs. */
export function byName<T extends { name: string; slug?: string }>(
  teams: T[],
): T[] {
  return sortedByName(
    teams,
    (t) => t.name,
    (t) => t.slug ?? "",
  );
}

/** byLastRun sorts teams most-recently-active first, which is the order the
 *  live page wants: it answers "what is happening", and a team that ran a
 *  minute ago is more interesting than one that starts with an A.
 *
 *  A team that has never run sorts last rather than first: null is "no
 *  activity", not "infinitely old". Ties fall back to the name, then the
 *  slug, so the order is stable across polls instead of wandering with
 *  whatever the server happened to emit first.
 *
 *  A COPY, as byName: the array belongs to the poller. */
export function byLastRun<
  T extends { name: string; slug: string; last_run: string | null },
>(teams: T[]): T[] {
  const at = (t: T) =>
    t.last_run === null ? -Infinity : new Date(t.last_run).getTime();
  return [...teams].sort((a, b) => {
    const diff = at(b) - at(a);
    if (diff !== 0 && !Number.isNaN(diff)) return diff;
    return compareNames(a.name, b.name) || compareText(a.slug, b.slug);
  });
}
