import { useEffect, useState } from "react";
import { useTranslation } from "react-i18next";
import { EvalsPage } from "./EvalsPage";
import { FaqPage } from "./FaqPage";
import { LivePage } from "./LivePage";
import { MetricsPage } from "./MetricsPage";
import { PRPage } from "./PRPage";
import { RunsPage } from "./RunsPage";
import { TeamsPage } from "./TeamsPage";
import mascot from "./assets/noergler.webp";
import { GitHubMark, LanguageSwitch, REPO_URL } from "./ui";
import {
  PAGES,
  navigate,
  pageFromPath,
  prRouteFromPath,
  type Page,
} from "./routing";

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

  const go = (page: Exclude<Page, "pr">) => {
    navigate(page);
    setRoute(page);
  };

  return (
    // h-dvh, not h-screen: iOS Safari counts the collapsed toolbar into 100vh.
    // minmax(0,1fr): the implicit column grew to the header's min-content
    // (569px at a 375px phone) and took main with it.
    <div className="grid h-dvh grid-cols-[minmax(0,1fr)] grid-rows-[56px_1fr]">
      <header className="flex items-center gap-4 border-b border-border bg-panel px-4 sm:gap-6 sm:px-5">
        <h1 className="flex shrink-0 items-center gap-2 font-serif text-[21px] leading-7 font-medium whitespace-nowrap text-wordmark">
          {/* The word beside it is the name; the head is decoration. On a
              phone the head stands alone, so the nav keeps the width. */}
          <img src={mascot} alt="" width={34} height={34} />
          <span className="max-sm:sr-only">noergler</span>
        </h1>
        {/* At phone width the pages do not fit: the nav scrolls on its own,
            so the language switch after it stays on screen and the page
            never scrolls sideways. */}
        <nav
          className="flex min-w-0 flex-1 items-center gap-0.5 overflow-x-auto"
          aria-label={t("nav.label")}
        >
          {PAGES.map((p) => (
            <button
              key={p}
              type="button"
              onClick={() => go(p)}
              aria-current={p === route ? "page" : undefined}
              className={
                "shrink-0 rounded-ui-sm px-3 py-1.5 text-sm transition-colors " +
                // A PR page belongs to Runs: highlighted, not current.
                (p === route || (p === "runs" && route === "pr")
                  ? "bg-active text-ink"
                  : "text-muted hover:bg-active hover:text-ink")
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
            className="shrink-0 rounded-ui-sm px-3 py-1.5 text-sm text-muted transition-colors hover:bg-active hover:text-ink"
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
