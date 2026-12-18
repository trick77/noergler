// The developer-facing page: what somebody asks when noergler did something
// surprising to THEIR pull request. Everything here is behaviour the code
// already has; nothing on this page is configuration advice for operators,
// which lives in CONFIGURATION.md.
//
// Static prose, no endpoint: none of it is per-instance data. Where a value
// is a per-team default it says so, because teams.yaml can override almost
// all of it and a flat number here would be wrong for somebody.
import { Trans, useTranslation } from "react-i18next";
import { reasonLabel } from "./format";
import { RUNS_LIMIT } from "./runsLimit";
import { Card, Footer, Note, column, page, pageTitle } from "./ui";

function Q({ q, children }: { q: string; children: React.ReactNode }) {
  return (
    <Card title={q}>
      <div className="space-y-2.5 text-[13.5px] leading-relaxed text-ink-dim">
        {children}
      </div>
    </Card>
  );
}

/** Code is a literal a reader might type or search for. */
// children optional: <Trans> fills it from the catalog.
function Code({ children }: { children?: React.ReactNode }) {
  return (
    <code className="rounded-ui-sm bg-active px-1 py-0.5 font-mono text-[12.5px] text-ink">
      {children}
    </code>
  );
}

// The fourteen pre-flight exits, as review.SkipReason codes, in the order
// prepare reaches them. The label is the reason catalog's; the why is
// faq.skipWhy.
export const SKIPS = [
  "agents_md_missing",
  "agents_md_too_large",
  "not_auto_review_author",
  "ignored_author",
  "branch_opt_out",
  "pr_ignored",
  "pr_stopped",
  "pr_rate_limited",
  "pr_cost_cap",
  "no_reviewable_files",
  "empty_diff",
  "head_unchanged",
  "pr_diff_unchanged",
  "diff_too_large",
] as const;

type MarkupKey =
  | "faq.whyNotA"
  | "faq.stopA1"
  | "faq.stopA2"
  | "faq.stopA3"
  | "faq.filesA2"
  | "faq.agentsWhyA1";

/** The ETH Zurich study on AGENTS.md (arXiv 2602.11988), often quoted as
 *  "AGENTS.md is useless": what it found is that generated files did not
 *  help. Fixed here, never from the catalog. */
const ETH_STUDY = "https://arxiv.org/abs/2602.11988";

/** T renders a catalog entry that carries markup: <code>, <strong> and
 *  <study> map to the page's own elements, so a translation can move them
 *  around the sentence without touching JSX. */
function T({ k, values }: { k: MarkupKey; values?: Record<string, unknown> }) {
  return (
    <Trans
      i18nKey={k}
      values={values}
      components={{
        code: <Code />,
        strong: <strong />,
        study: (
          <a
            href={ETH_STUDY}
            target="_blank"
            rel="noreferrer"
            className="text-ink underline underline-offset-2"
          />
        ),
      }}
    />
  );
}

export function FaqPage() {
  const { t } = useTranslation();
  return (
    <div className={page}>
      <div className={column}>
        <h2 className={pageTitle}>{t("nav.faq")}</h2>

        <Q q={t("faq.whyNotQ")}>
          <p>
            <T k="faq.whyNotA" values={{ n: RUNS_LIMIT }} />
          </p>
          <ul className="mt-1 space-y-1.5">
            {SKIPS.map((code) => (
              <li key={code}>
                <span className="text-ink">{reasonLabel(code)}</span>
                <span className="text-muted">
                  {" "}
                  — {t(`faq.skipWhy.${code}`)}
                </span>
              </li>
            ))}
          </ul>
          <Note>{t("faq.whyNotNote")}</Note>
        </Q>

        <Q q={t("faq.agentsQ")}>
          <p>{t("faq.agentsA1")}</p>
          <p>{t("faq.agentsA2")}</p>
          <p>{t("faq.agentsA3")}</p>
        </Q>

        <Q q={t("faq.agentsWhyQ")}>
          <p>
            <T k="faq.agentsWhyA1" />
          </p>
          <p>{t("faq.agentsWhyA2")}</p>
        </Q>

        <Q q={t("faq.stopQ")}>
          <p>
            <T k="faq.stopA1" />
          </p>
          <p>
            <T k="faq.stopA2" />
          </p>
          <p>
            <T k="faq.stopA3" />
          </p>
        </Q>

        <Q q={t("faq.askQ")}>
          <p>{t("faq.askA1")}</p>
          <p>{t("faq.askA2")}</p>
        </Q>

        <Q q={t("faq.stoppedQ")}>
          <p>{t("faq.stoppedA")}</p>
        </Q>

        <Q q={t("faq.rateLimitedQ")}>
          <p>{t("faq.rateLimitedA")}</p>
        </Q>

        <Q q={t("faq.filesQ")}>
          <p>{t("faq.filesA1")}</p>
          <p>
            <T k="faq.filesA2" />
          </p>
        </Q>
      </div>
      <Footer />
    </div>
  );
}
