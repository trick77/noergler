import { useEffect, useRef, useState } from "react";
import { useTranslation } from "react-i18next";
import { EvalsPage } from "./EvalsPage";
import { FaqPage } from "./FaqPage";
import { LivePage } from "./LivePage";
import { MetricsPage } from "./MetricsPage";
import { PRPage } from "./PRPage";
import { RunsPage } from "./RunsPage";
import { TeamsPage } from "./TeamsPage";
import { GitHubMark, LanguageSwitch, REPO_URL } from "./ui";
import {
  PAGES,
  navigate,
  onNav,
  pageFromPath,
  prRouteFromPath,
  type Page,
} from "./routing";

const focusRing =
  "focus-visible:outline-2 focus-visible:-outline-offset-2 focus-visible:outline-accent ";
/** A nav entry: a word, with a line under the active one (../radar). */
const navItem =
  "shrink-0 px-2.5 text-sm leading-8 transition-colors " + focusRing;

/** The shell: a fixed header over one scrolling page. No sidebar; the four
 *  pages sit in the header as a top nav, which is where ../rongo's rail rows
 *  would have been. */
export default function App() {
  const { t } = useTranslation();
  const [route, setRoute] = useState<Page>(() =>
    pageFromPath(window.location.pathname),
  );
  const [pr, setPR] = useState(() => prRouteFromPath(window.location.pathname));

  useEffect(() => {
    const onPop = () => {
      setRoute(pageFromPath(window.location.pathname));
      setPR(prRouteFromPath(window.location.pathname));
    };
    window.addEventListener("popstate", onPop);
    return () => window.removeEventListener("popstate", onPop);
  }, []);

  useEffect(() => {
    const name =
      route === "pr"
        ? pr?.n == null
          ? t("pr.title")
          : t("run.title")
        : // The tab names the page as its heading does; the nav says
          // only "Metrics" (user, 2026-11-20).
          route === "metrics"
          ? t("metrics.title")
          : t(`nav.${route}`);
    // An en space each side of the middot: plain spaces read cramped.
    const en = String.fromCharCode(0x2002);
    document.title = `${name}${en}·${en}noergler`;
  }, [route, pr, t]);

  // On a phone the active entry may lie outside the scrolled nav.
  const nav = useRef<HTMLElement>(null);
  useEffect(() => {
    const on = nav.current?.querySelector<HTMLElement>("[aria-current]");
    if (nav.current && on)
      nav.current.scrollLeft =
        on.offsetLeft - nav.current.offsetLeft - nav.current.clientWidth / 3;
  }, [route]);

  const go = (page: Exclude<Page, "pr">) => {
    navigate(page);
    setRoute(page);
  };

  return (
    // h-dvh, not h-screen: iOS Safari counts the collapsed toolbar into 100vh.
    // minmax(0,1fr): the implicit column grew to the header's min-content
    // (569px at a 375px phone) and took main with it.
    <div className="grid h-dvh grid-cols-[minmax(0,1fr)] grid-rows-[56px_1fr]">
      {/* ../radar's top bar: on the page's own ground, in line with its
          column. Unlike radar's it stays while the page scrolls, so it keeps
          a hairline for the content to end at. */}
      <header className="border-b border-border">
        <div className="mx-auto flex h-full max-w-[1400px] items-center gap-4 px-4 sm:gap-5 sm:px-6 lg:px-10">
          <h1 className="shrink-0 font-serif text-[22px] leading-8 font-normal whitespace-nowrap text-ink">
            <a href="/" onClick={onNav("/")} className={focusRing}>
              noergler
            </a>
          </h1>
          {/* At phone width the pages do not fit: the nav scrolls on its own,
            so the language switch after it stays on screen and the page
            never scrolls sideways. The fade says that it goes on. */}
          <nav
            className="flex min-w-0 flex-1 items-center gap-1 overflow-x-auto [scrollbar-width:none] max-sm:pr-6 max-sm:[mask-image:linear-gradient(to_right,black_calc(100%-24px),transparent)]"
            aria-label={t("nav.label")}
            ref={nav}
          >
            {PAGES.map((p) => (
              <button
                key={p}
                type="button"
                onClick={() => go(p)}
                aria-current={p === route ? "page" : undefined}
                className={
                  navItem +
                  // A PR page belongs to Runs: highlighted, not current.
                  (p === route || (p === "runs" && route === "pr")
                    ? "text-ink shadow-[inset_0_-2px_0_var(--color-accent)]"
                    : "text-muted hover:text-ink")
                }
              >
                {t(`nav.${p}`)}
              </button>
            ))}
            {/* An <a>, not a button: /api/docs is served by Go, outside this
              SPA, so it is a real navigation rather than a route switch. It
              is therefore not in PAGES, not in routing.ts and not in the
              embed allowlist, and it never carries aria-current. Same tab:
              it is part of the same service. */}
            <a
              href="/api/docs"
              className={navItem + "text-muted hover:text-ink"}
            >
              {t("nav.api")}
            </a>
          </nav>
          <LanguageSwitch />
          {/* Same tab, as ../ovh-restock links its source.
            shrink-0 so the scrolling nav can never squeeze it away; the gap
            to the switch is the header's own. */}
          <a
            href={REPO_URL}
            title={t("nav.source")}
            aria-label={t("nav.source")}
            className="inline-flex shrink-0 text-muted transition-colors hover:text-ink"
          >
            <GitHubMark size={18} />
          </a>
        </div>
      </header>

      <main className="min-h-0 min-w-0">
        {route === "live" && <LivePage />}
        {route === "runs" && <RunsPage />}
        {/* keyed by the token: a new PR is a new page, never the previous
            one's data under the next URL while it loads (or after it
            fails). A run of the same PR is a pane inside it. */}
        {route === "pr" && pr !== null && (
          <PRPage key={pr.token} token={pr.token} n={pr.n} />
        )}
        {route === "teams" && <TeamsPage />}
        {route === "metrics" && <MetricsPage />}
        {route === "evals" && <EvalsPage />}
        {route === "faq" && <FaqPage />}
      </main>
    </div>
  );
}
