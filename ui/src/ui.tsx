// The small shared vocabulary. Class strings are hoisted to named consts
// rather than wrapped in components where a component would add nothing: the
// page reads as markup, and a change lands in one place.
import {
  useEffect,
  useId,
  useRef,
  useState,
  type KeyboardEvent,
  type ReactNode,
} from "react";
import { useTranslation } from "react-i18next";
import { ago, prUrl, severityTone, severityWord, type Tone } from "./format";
import { setLanguage, type UiLanguage } from "./i18n";
import { useNow } from "./usePoll";

/** LanguageSwitch is the header's globe and the active language's code; a
 *  click switches to the other one and keeps the choice (setLanguage). A
 *  plain word like the rest of the bar, no box. */
export function LanguageSwitch() {
  const { t, i18n } = useTranslation();
  const next: UiLanguage = i18n.language === "de" ? "en" : "de";
  return (
    <button
      type="button"
      onClick={() => setLanguage(next)}
      aria-label={t("lang.switch")}
      title={t("lang.switch")}
      className="inline-flex h-8 shrink-0 items-center gap-1.5 text-[13px] text-muted transition-colors hover:text-ink"
    >
      <svg
        aria-hidden="true"
        width="15"
        height="15"
        viewBox="0 0 24 24"
        fill="none"
        stroke="currentColor"
        strokeWidth="1.8"
        strokeLinecap="round"
        strokeLinejoin="round"
      >
        <circle cx="12" cy="12" r="9" />
        <path d="M3 12h18" />
        <path d="M12 3a14 14 0 0 1 0 18a14 14 0 0 1 0-18z" />
      </svg>
      {t("lang.code")}
    </button>
  );
}

/** The project's own GitHub page. One const because the header and the footer
 *  both link it: a second literal would drift. */
export const REPO_URL = "https://github.com/trick77/noergler";

/** GitHubMark is the header's way into the repo: the mark needs no word, so
 *  it reads the same in both languages and the link's title carries the
 *  label. currentColor and a caller-set size, so it sits beside the language
 *  switch's globe rather than looking heavier than it. Path is the octicon
 *  mark, unchanged from ../ovh-restock. */
export function GitHubMark({ size }: { size: number }) {
  return (
    <svg
      aria-hidden="true"
      viewBox="0 0 16 16"
      width={size}
      height={size}
      fill="currentColor"
    >
      <path d="M8 0C3.58 0 0 3.58 0 8c0 3.54 2.29 6.53 5.47 7.59.4.07.55-.17.55-.38 0-.19-.01-.82-.01-1.49-2.01.37-2.53-.49-2.69-.94-.09-.23-.48-.94-.82-1.13-.28-.15-.68-.52-.01-.53.63-.01 1.08.58 1.23.82.72 1.21 1.87.87 2.33.66.07-.52.28-.87.51-1.07-1.78-.2-3.64-.89-3.64-3.95 0-.87.31-1.59.82-2.15-.08-.2-.36-1.02.08-2.12 0 0 .67-.21 2.2.82.64-.18 1.32-.27 2-.27.68 0 1.36.09 2 .27 1.53-1.04 2.2-.82 2.2-.82.44 1.1.16 1.92.08 2.12.51.56.82 1.27.82 2.15 0 3.07-1.87 3.75-3.65 3.95.29.25.54.73.54 1.48 0 1.07-.01 1.93-.01 2.2 0 .21.15.46.55.38A8.013 8.013 0 0016 8c0-4.42-3.58-8-8-8z" />
    </svg>
  );
}

/** Footer closes every page with what this build is: "noergler", the release
 *  tag the image was stamped with (VITE_VERSION, set by the Containerfile),
 *  and the way to the source. Only a release tag gets a link, to that
 *  release's page: "dev" names no release, so a link on it would go nowhere.
 *  inset lines it up with a page's right-hand column when a left rail sits
 *  beside it (Teams). */
export function Footer({ inset = false }: { inset?: boolean } = {}) {
  const { t } = useTranslation();
  // ?? keeps an empty stamp empty, as kit/version does: a broken release
  // stamp has to stay visible, never pass as "dev".
  const v = import.meta.env.VITE_VERSION ?? "dev";
  const link =
    "hover:underline focus-visible:outline-2 focus-visible:outline-accent";
  return (
    <footer className="mx-auto max-w-[1400px] px-4 pb-7 text-[12px] text-faint sm:px-6 lg:px-10">
      <div className={inset ? "lg:pl-[calc(240px+--spacing(7))]" : undefined}>
        noergler{" "}
        {/^\d+\.\d+\.\d+$/.test(v) ? (
          <a href={`${REPO_URL}/releases/tag/${v}`} className={link}>
            {v}
          </a>
        ) : (
          v
        )}
        <Sep />
        <a href={REPO_URL} className={link}>
          {t("nav.source")}
        </a>
      </div>
    </footer>
  );
}

/** Sep is the dot between the clauses of a note or a heading.
 *
 *  An ELEMENT with CSS margins, not a string with Unicode spaces around it.
 *  U+2009 and U+2002 were both tried and neither is enough: a Unicode space
 *  is a fraction of the font size, so at the 12.5px a note renders at the
 *  gap comes out barely wider than the ordinary space it replaced, and the
 *  dot still reads as jammed against the words.
 *
 *  max() of a floor and a ratio: 7px is generous in a 12.5px note and tight
 *  beside a 28px heading, so the gap grows with the text but never collapses
 *  below what the small case needs.
 *
 *  aria-hidden: it is punctuation. A screen reader announcing "middle dot"
 *  between every clause is worse than the pause it already takes there. */
export function Sep() {
  return (
    <span aria-hidden className="mx-[max(7px,0.32em)] text-faint">
      ·
    </span>
  );
}

export const page = "h-full overflow-auto";
export const column = "mx-auto max-w-[1400px] px-4 py-7 sm:px-6 lg:px-10";
export const h2 =
  "font-serif text-[22px] font-medium leading-tight tracking-tight text-ink sm:text-[28px]";
/** The page's own title, with the gap to what follows. The ledes that sat
 *  under it are gone (user, 2026-11-10: "ai slop"). */
export const pageTitle = h2 + " mb-6";
/** The one small label: over a column, a figure, a group. Sentence case and
 *  muted, never tracked-out capitals in faint: those were the least readable
 *  text on every page. */
export const fieldLabel = "text-[12.5px] text-muted";

const toneClass: Record<Tone, string> = {
  ok: "bg-online/15 text-[#82c491]",
  skip: "bg-ochre-wash text-ochre",
  fail: "bg-danger/15 text-danger-ink",
  none: "bg-elevated text-ink-dim",
  // Outlined, no fill: muted clears AA on the panel (6.1:1) and on a card
  // header (5.0:1).
  quiet: "text-muted ring-1 ring-inset ring-elevated-border",
};
/** dotClass is a tone's dot: the Pill's, and the Teams rail's state dots. */
export const dotClass: Record<Tone, string> = {
  ok: "bg-online",
  skip: "bg-ochre",
  fail: "bg-danger",
  none: "bg-muted",
  quiet: "bg-faint",
};

/** Pill always carries its word. The ok/skip/fail hues sit at dE 7.6 under
 *  protanopia, so the dot is a second cue and never the only one. none sits
 *  on the elevated fill: bg-active is already a card header, a chip and the
 *  loading skeleton. Its text is ink-dim, because muted on that fill misses
 *  AA (4.31:1). */
export function Pill({
  tone,
  title,
  children,
}: {
  tone: Tone;
  /** The long form, on hover, when the word on the pill is a short one. */
  title?: string;
  children: ReactNode;
}) {
  return (
    <span
      title={title}
      className={
        // nowrap: a two-word label ("no repos") otherwise wraps inside the
        // pill and stretches its row taller than every other one.
        "inline-flex items-center gap-1.5 rounded-full px-2.5 py-0.5 text-xs font-medium whitespace-nowrap " +
        toneClass[tone]
      }
    >
      <span
        aria-hidden
        className={"h-1.5 w-1.5 rounded-full " + dotClass[tone]}
      />
      {children}
    </span>
  );
}

/** FilterTrack is one filter (a span, an outcome): its choices as pills in
 *  one track. Every filter in this UI is a FilterTrack (user, 2026-11-11,
 *  picked from a mock of four): a new one takes this, not a look of its own.
 *  The pills are drawn here, never on their own: without the track a pill
 *  at rest is a bare word.
 *
 *  One track, not loose pills: the bordered loose pills before it were the
 *  only control here with an edge at rest, and their accent edge on the
 *  chosen one spoke the focus ring's and the deep-link ring's language, so
 *  it read as focused rather than chosen. The shape is ../rongo's
 *  turn/thread switch, same token family. The track is bg-panel on every
 *  surface: darker than the page and than a card header, so it sinks on
 *  both. It wraps rather than overflow a narrow card header (Card clips);
 *  a fixed radius, not rounded-full, so a wrapped track keeps its corners.
 *
 *  A pill has no edge and no fill at rest, like the top nav. Chosen:
 *  bg-elevated with an elevated-border edge, ink and medium weight. The fill
 *  alone is faint (1.42:1 on the track), and a fill-only chosen state at
 *  about 1.05:1 could not be seen at all (user, 2026-11-10), so the text
 *  change and the edge carry it. No accent at rest: never a solid accent
 *  fill (an inverted fill "read as too loud" in ../peeq). Hover brightens
 *  the text only, so a hovered pill never looks chosen. The focus ring sits
 *  inside the pill: outside it would cover the neighbour across the 2px gap.
 *
 *  The second, invisible span reserves the medium-weight width, so the row
 *  does not shift when the choice moves. */
export function FilterTrack<T extends string | number>({
  label,
  options,
  value,
  onChange,
}: {
  /** The group's name for a screen reader ("Window", "Outcome"). */
  label: string;
  options: readonly { value: T; label: string }[];
  value: T;
  onChange: (value: T) => void;
}) {
  return (
    <span
      role="group"
      aria-label={label}
      className="inline-flex max-w-full flex-wrap gap-0.5 rounded-[16px] border border-border bg-panel p-0.5"
    >
      {options.map((o) => (
        <button
          key={o.value}
          type="button"
          aria-pressed={value === o.value}
          onClick={() => onChange(o.value)}
          className={
            "inline-grid justify-items-center rounded-full px-3 py-1 text-[13px] leading-tight whitespace-nowrap transition-[color,background-color,box-shadow] duration-[120ms] focus-visible:outline-2 focus-visible:-outline-offset-2 focus-visible:outline-accent " +
            (value === o.value
              ? "bg-elevated font-medium text-ink ring-1 ring-elevated-border ring-inset"
              : "text-muted hover:text-ink")
          }
        >
          <span>{o.label}</span>
          <span
            aria-hidden
            className="invisible h-0 overflow-hidden font-medium"
          >
            {o.label}
          </span>
        </button>
      ))}
    </span>
  );
}

/** PrTag renders a PROJECT/repo#id tag, as a link to the pull request when
 *  the instance told us its Bitbucket base. Same tab: the dashboard and
 *  Bitbucket are the same service to the person reading this.
 *
 *  A tag that does not parse, or a missing base, renders as plain text
 *  rather than a link that goes nowhere. */
export function PrTag({ tag, base }: { tag: string; base: string }) {
  const href = prUrl(tag, base);
  if (href === null) return <>{tag}</>;
  return (
    <a href={href} rel="noopener" className="hover:text-ink hover:underline">
      {tag}
    </a>
  );
}

/** TeamPill prints the team's display name and keeps the slug on hover: the
 *  slug is what the logs, the webhook path and every team= line use, so it
 *  has to stay reachable even once the page stops leading with it. Not mono
 *  any more - a name is prose, and a proportional face sets it better. */
export function TeamPill({ name, slug }: { name: string; slug: string }) {
  return (
    <span
      title={slug}
      className="rounded-full bg-active px-2.5 py-0.5 text-[11.5px] whitespace-nowrap text-ink-dim"
    >
      {name}
    </span>
  );
}

/** Card is a titled section: the title and its controls sit on the page, the
 *  panel under them holds only content. framed puts both in one border, with
 *  the title on a bar: for a card that is itself the thing (a team), which
 *  the deep-link ring has to go around. bare has no panel, for content that
 *  draws its own (the pool's slots). */
export function Card({
  id,
  title,
  hint,
  titleMark,
  afterTitle,
  note,
  right,
  className = "",
  framed = false,
  bare = false,
  children,
}: {
  /** An anchor id, for a card a path names (the Teams page's cards). */
  id?: string;
  title?: string;
  /** Hover text on the title, e.g. the slug behind a display name. */
  hint?: string;
  /** The title rendered with marks (a search hit); `title` stays the
   *  plain text for the heading's name. */
  titleMark?: ReactNode;
  /** A control right after the title, e.g. a copy-link glyph. */
  afterTitle?: ReactNode;
  note?: ReactNode;
  right?: ReactNode;
  /** Extra classes on the section, e.g. the deep-link ring. */
  className?: string;
  framed?: boolean;
  bare?: boolean;
  children: ReactNode;
}) {
  const panel = "overflow-hidden rounded-ui border border-border bg-panel ";
  return (
    <section
      id={id}
      className={
        "group/card " + (framed ? "mb-5 " + panel : "mb-8 ") + className
      }
    >
      {(title || right) && (
        <header
          className={
            "flex flex-wrap gap-x-2.5 gap-y-1.5 " +
            // One height with or without a filter on the right, so the
            // panels of two cards in a row start level.
            (framed
              ? "items-baseline border-b border-border bg-active px-3.5 py-2.5"
              : "box-content min-h-8 content-center items-center pb-2")
          }
        >
          {title && (
            <h3
              title={hint}
              className="font-serif text-[18px] leading-tight font-medium tracking-tight text-ink"
            >
              {titleMark ?? title}
            </h3>
          )}
          {afterTitle}
          {note && <span className="text-[12.5px] text-muted">{note}</span>}
          {right && <span className="ml-auto">{right}</span>}
        </header>
      )}
      {bare ? (
        children
      ) : (
        <div className={(framed ? "" : panel) + "px-3.5 py-3"}>{children}</div>
      )}
    </section>
  );
}

/** Tiles is the hairline stat grid: negative margins on the grid and a
 *  border on every cell, so adjacent cells share one rule instead of
 *  drawing two. */
export function Tiles({
  cols = 4,
  children,
}: {
  /** Tiles per row from sm up. */
  cols?: 3 | 4;
  children: ReactNode;
}) {
  return (
    <div className="overflow-hidden rounded-ui border border-border bg-panel">
      <div
        className={
          "-mr-px -mb-px grid " +
          (cols === 3
            ? "grid-cols-1 sm:grid-cols-3"
            : "grid-cols-2 sm:grid-cols-4")
        }
      >
        {children}
      </div>
    </div>
  );
}

/** Info is an (i) after a label, its text in a popover: a click, so it works
 *  on a phone, where a title attribute shows nothing. The browser's own
 *  popover: it lies over everything (Tiles clips), closes on Escape and on a
 *  click elsewhere, and only one is open at a time. */
function Info({ about, children }: { about: string; children: ReactNode }) {
  const { t } = useTranslation();
  const id = useId();
  const button = useRef<HTMLButtonElement>(null);
  const box = useRef<HTMLSpanElement>(null);
  const width = 288;
  // On the side of the button with more room, and never past the window's
  // edge: a text longer than that room scrolls in its box.
  const place = () => {
    const at = button.current!.getBoundingClientRect();
    const s = box.current!.style;
    const left = Math.min(at.left, window.innerWidth - width - 8);
    s.left = `${Math.max(8, left)}px`;
    const below = window.innerHeight - at.bottom;
    const above = at.top > below;
    s.maxHeight = `${Math.max(at.top, below) - 14}px`;
    s.top = above ? "auto" : `${at.bottom + 6}px`;
    s.bottom = above ? `${window.innerHeight - at.top + 6}px` : "auto";
  };
  // It is placed once, so it goes when the page moves under it.
  const [open, setOpen] = useState(false);
  useEffect(() => {
    if (!open) return;
    const hide = (e: Event) => {
      if (e.target !== box.current) box.current?.hidePopover();
    };
    window.addEventListener("scroll", hide, true);
    window.addEventListener("resize", hide);
    return () => {
      window.removeEventListener("scroll", hide, true);
      window.removeEventListener("resize", hide);
    };
  }, [open]);
  return (
    <>
      <button
        ref={button}
        type="button"
        popoverTarget={id}
        aria-label={t("common.about", { what: about })}
        className="ml-1.5 inline-grid h-[15px] w-[15px] place-items-center rounded-full align-middle text-muted ring-1 ring-elevated-border ring-inset hover:text-ink focus-visible:outline-2 focus-visible:outline-accent"
      >
        <span aria-hidden className="font-serif text-[10.5px] leading-none">
          i
        </span>
      </button>
      <span
        ref={box}
        id={id}
        popover="auto"
        onBeforeToggle={(e) => e.newState === "open" && place()}
        onToggle={(e) => setOpen(e.newState === "open")}
        style={{ width }}
        className="fixed m-0 overflow-y-auto rounded-ui border border-elevated-border bg-elevated px-3.5 py-3 text-[13px] leading-normal text-ink-dim shadow-panel"
      >
        {children}
      </span>
    </>
  );
}

export function Tile({
  label,
  info,
  value,
  note,
  warn,
  aside,
  children,
}: {
  label: string;
  /** What the figure counts and which way is good, behind an (i). */
  info?: ReactNode;
  value: ReactNode;
  note?: string;
  /** Something about the value that needs a look (runs left unpriced):
   *  ochre, the skip hue, never red. */
  warn?: string;
  /** Small text right of the label, e.g. the change on the window before. */
  aside?: ReactNode;
  children?: ReactNode;
}) {
  // The aside is placed, and comes last: the value stays the label's next
  // element, which is how the label names it.
  return (
    <div className="relative min-w-0 border-r border-b border-border px-3.5 py-3">
      <div className={fieldLabel + (aside ? " pr-14" : "")}>
        {label}
        {info && <Info about={label}>{info}</Info>}
      </div>
      <div className="mt-1 font-serif text-[21px] leading-tight tabular-nums text-ink sm:text-[26px]">
        {value}
        {note && (
          <small className="ml-1.5 font-sans text-[12.5px] text-muted">
            {note}
          </small>
        )}
        {warn && (
          <small className="ml-1.5 font-sans text-[12.5px] text-ochre">
            {warn}
          </small>
        )}
      </div>
      {children}
      {aside && (
        <div className="absolute top-3 right-3.5 font-mono text-[11.5px] leading-[16.5px] whitespace-nowrap text-muted">
          {aside}
        </div>
      )}
    </div>
  );
}

// The row under the pointer is lit on every table; a row marked by a link
// (aria-current) keeps its own fill. The first cell is inset so that fill
// never touches the text. The panel closes the table, so the last row draws
// no rule of its own. The inset is all :where(), so it has no specificity and
// a cell's own padding (a sub-lane's indent) wins over it.
export const table =
  "w-full border-separate border-spacing-0 text-[13.5px] " +
  "[:where(&_tr>*:first-child)]:pl-2 " +
  "[&>tbody>tr:not([aria-current]):hover]:bg-active/50 " +
  "[&>:last-child>tr:last-child>td]:border-b-0";
export const th =
  "border-b border-border pb-2 pr-2.5 text-left font-normal " + fieldLabel;
export const thNum = th + " text-right";
export const td = "border-b border-border-soft py-2 pr-2.5 text-ink-dim";
// nowrap: "12m ago" or "1.2s" split over two lines reads as two values.
export const tdNum =
  td + " text-right font-mono tabular-nums text-muted whitespace-nowrap";
export const tdTag = td + " font-mono text-[12.5px] whitespace-nowrap";
// A cell with more behind its hover says so: a dotted underline, else
// nobody finds the tokens in the cost cell (user, 2026-11-18).
export const hint =
  " underline decoration-dotted decoration-faint underline-offset-3";

/** TableScroll lets a wide table scroll sideways inside its card rather
 *  than widen the page; the scroll stays in it, never chained to the page. */
export function TableScroll({ children }: { children: ReactNode }) {
  return <div className="overflow-x-auto overscroll-x-contain">{children}</div>;
}

/** SeverityCell is a finding's severity, as a pill in its own cell. */
export function SeverityCell({ severity }: { severity: string }) {
  return (
    <td className={td}>
      <Pill tone={severityTone(severity)}>{severityWord(severity)}</Pill>
    </td>
  );
}

interface WhereProps {
  file: string;
  line: number;
  href: string | null;
  newTab?: boolean;
}

/** Where is a finding's file:line, linked to where it can be read when
 *  there is a link: its comment on the PR, or the line at the reviewed
 *  commit (newTab). */
export function Where({ file, line, href, newTab = false }: WhereProps) {
  const where = `${file}:${line}`;
  if (!href) return <>{where}</>;
  return (
    <a
      href={href}
      {...(newTab
        ? { target: "_blank", rel: "noreferrer" }
        : { rel: "noopener" })}
      className="hover:text-ink hover:underline"
    >
      {where} ↗
    </a>
  );
}

/** WhereCell is Where in its own table cell. */
export function WhereCell(props: WhereProps) {
  return (
    <td className={tdTag}>
      <Where {...props} />
    </td>
  );
}

/** Tabs is a pane's tab strip and the panel under it. The active tab rides
 *  the hash (hashValue, writeHash), so the caller owns it. Arrow keys move
 *  between tabs, wrapping, and take the focus along. idPrefix keeps two
 *  strips' ids apart. */
export function Tabs<T extends string>({
  tabs,
  value,
  onPick,
  idPrefix,
  label,
  labels,
  counts,
  children,
}: {
  tabs: readonly T[];
  value: T;
  onPick: (next: T) => void;
  idPrefix: string;
  /** The strip's name for a screen reader. */
  label: string;
  labels: Record<T, string>;
  /** A count beside a tab's label; null for none. */
  counts: Record<T, ReactNode>;
  children: ReactNode;
}) {
  const onKey = (e: KeyboardEvent, i: number) => {
    const step = e.key === "ArrowRight" ? 1 : e.key === "ArrowLeft" ? -1 : 0;
    if (step === 0) return;
    e.preventDefault();
    const n = tabs[(i + step + tabs.length) % tabs.length];
    onPick(n);
    document.getElementById(`${idPrefix}-tab-${n}`)?.focus();
  };
  return (
    <>
      <div
        role="tablist"
        aria-label={label}
        className="sticky top-0 z-10 mt-6 mb-4 flex gap-0.5 overflow-x-auto border-b border-border bg-bg [scrollbar-width:none]"
      >
        {tabs.map((k, i) => (
          <button
            key={k}
            id={`${idPrefix}-tab-${k}`}
            type="button"
            role="tab"
            aria-selected={value === k}
            aria-controls={`${idPrefix}-panel-${k}`}
            tabIndex={value === k ? 0 : -1}
            onClick={() => onPick(k)}
            onKeyDown={(e) => onKey(e, i)}
            className={
              "-mb-px inline-flex items-baseline gap-1.5 border-b-2 px-3 pt-2 pb-2.5 text-sm whitespace-nowrap transition-colors " +
              (value === k
                ? "border-accent-strong text-ink"
                : "border-transparent text-muted hover:text-ink")
            }
          >
            {labels[k]}
            {counts[k] !== null && (
              <span className="rounded-full bg-active px-1.5 font-mono text-[12px] text-ink-dim">
                {counts[k]}
              </span>
            )}
          </button>
        ))}
      </div>

      <div
        role="tabpanel"
        id={`${idPrefix}-panel-${value}`}
        aria-labelledby={`${idPrefix}-tab-${value}`}
      >
        {children}
      </div>
    </>
  );
}

/** KV is a label/value pair in a two-column key list (run pane, pipeline). */
export function KV({
  k,
  v,
  mono,
}: {
  k: string;
  v: ReactNode;
  mono?: boolean;
}) {
  return (
    <div className="flex min-w-0 justify-between gap-3 border-b border-border-soft py-1.5 text-[13.5px]">
      <dt className="whitespace-nowrap text-muted">{k}</dt>
      <dd
        className={
          "min-w-0 text-right break-words text-ink-dim " +
          (mono ? "font-mono text-[12.5px]" : "")
        }
      >
        {v}
      </dd>
    </div>
  );
}

/** Empty is what a panel says when there is nothing, which is a real state
 *  here: an idle instance is healthy, not broken. */
export function Empty({ children }: { children: ReactNode }) {
  return <p className="py-1.5 text-[13.5px] text-faint">{children}</p>;
}

export function Note({ children }: { children: ReactNode }) {
  return <p className="mt-2.5 text-[12.5px] text-faint">{children}</p>;
}

/** RefreshFailing is a polled page's last reading going stale: the rows
 *  stay, and this says how old they are, so a dead instance does not read
 *  as a live one.
 *
 *  It keeps its own clock, so only the note ticks, and only while it is
 *  shown: a page clock just for this note re-rendered a healthy page every
 *  10 s. A page that runs a clock anyway (Live, Runs) passes it as `now`. */
export function RefreshFailing({ at, now }: { at: number; now?: number }) {
  const { t } = useTranslation();
  const own = useNow(10000);
  return (
    <div className="mb-3.5 rounded-ui border border-border bg-panel px-3.5 py-3 text-[13.5px] text-muted">
      {t("common.refreshFailing", {
        ago: ago(new Date(at).toISOString(), now ?? own),
      })}
    </div>
  );
}

/** PageLoading is a polled page before its first reading: the page's title
 *  over a skeleton, or over Failed once the first fetch has failed.
 *  titleClass is the title's own class where the page uses another. */
export function PageLoading({
  title,
  failed,
  what,
  titleClass = pageTitle,
}: {
  title: string;
  failed: boolean;
  /** Failed's `what`, already translated. */
  what: string;
  titleClass?: string;
}) {
  return (
    <div className={page}>
      <div className={column}>
        <h2 className={titleClass}>{title}</h2>
        {failed ? (
          <Failed what={what} />
        ) : (
          <div className="skeleton h-24 rounded-ui" />
        )}
      </div>
      <Footer />
    </div>
  );
}

/** Failed takes `what` already translated, in the case the sentence needs
 *  ("the live panel", "das Live-Panel"). */
export function Failed({ what }: { what: string }) {
  const { t } = useTranslation();
  return (
    <div className="rounded-ui border border-border bg-panel px-3.5 py-3 text-[13.5px] text-muted">
      {t("common.failed", { what })}
    </div>
  );
}
