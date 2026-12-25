// The run pane: one attempt of a PR and everything recorded about it, in
// tabs so the summary is never below a page of detail. Shown inside the
// PR's shell (PRPage), beside the rail of its runs, so the PR's title,
// history, cost and calls are the shell's; the pane starts at the run's
// own line. Reached only through the PR's summary comment, so it shows the
// full text.
import { useEffect, useState, type ReactNode } from "react";
import type { TFunction } from "i18next";
import { useTranslation } from "react-i18next";
import type { RunCall, RunDetail, RunFinding, RunPipeline } from "./api";
import {
  commitRange,
  duration,
  known,
  money,
  num,
  outcomeTitle,
  outcomeTone,
  outcomeWord,
  prUrl,
  runKindWord,
  when,
  type Tone,
} from "./format";
import {
  ComplianceCard,
  BlockingCard,
  ContextCard,
  InputTab,
  NotPostedCard,
  PreExistingCard,
  StageTimeline,
} from "./RunPipeline";
import { FindingList } from "./FindingList";
import { usePoll } from "./usePoll";
import { hashValue, writeHash } from "./urlState";
import {
  Card,
  Empty,
  Failed,
  KV,
  RefreshFailing,
  Note,
  Pill,
  Sep,
  TableScroll,
  Tabs,
  Tile,
  Tiles,
  table,
  td,
  tdNum,
  tdTag,
  th,
  thNum,
} from "./ui";

type Tab = "overview" | "findings" | "cost" | "input";
const TABS: Tab[] = ["overview", "findings", "cost", "input"];

/** The tab lives in the hash (#findings), so a link can open one and a
 *  reload keeps it. */
function tabFromHash(): Tab {
  return hashValue(TABS, "overview");
}

/** Strictness of a verdict, as the backend ranks it: an unknown one ranks as
 *  approve. Drops lower the posted verdict, open earlier findings raise it. */
const VERDICTS = ["approve", "approve_with_followups", "request_changes"];
function verdictRank(v: string): number {
  return Math.max(0, VERDICTS.indexOf(v));
}

/** verdictWord is a verdict as the posted summary words it. An unknown code
 *  reads as approve, as the summary renders it and verdictRank ranks it, so
 *  the run page never says what the PR does not. */
function verdictWord(t: TFunction, v: string): string {
  return known("verdict", v) ? t(`verdict.${v}`) : t("verdict.approve");
}

export function RunPane({
  token,
  n,
  shellFailing = false,
}: {
  token: string;
  n: number;
  /** The shell's own poll is failing and already says so: one note on the
   *  page, not two. */
  shellFailing?: boolean;
}) {
  const { t } = useTranslation();
  // A finished run does not change; the slow poll only picks up a run that
  // was still being recorded when the page opened.
  const { data, failed, updatedAt } = usePoll<RunDetail>(
    `prs/${token}/runs/${n}`,
    60000,
  );
  const [tab, setTab] = useState<Tab>(tabFromHash);

  useEffect(() => {
    const onHash = () => setTab(tabFromHash());
    window.addEventListener("hashchange", onHash);
    return () => window.removeEventListener("hashchange", onHash);
  }, []);

  const pick = (next: Tab) => {
    setTab(next);
    writeHash(next, "overview");
  };

  if (!data) {
    return failed ? (
      <Failed what={t("run.failedWhat")} />
    ) : (
      <div className="skeleton h-24 rounded-ui" />
    );
  }

  const d = data;
  const pr = prUrl(d.tag, d.bitbucket_url);
  const call = d.call;
  const inTokens = call?.input_tokens ?? d.run?.prompt_tokens ?? null;
  const outTokens = call?.output_tokens ?? d.run?.completion_tokens ?? null;
  const cached = call?.cache_read_tokens ?? d.run?.cached_tokens ?? null;

  const counts: Record<Tab, ReactNode> = {
    overview: null,
    findings: d.run ? d.findings.length : null,
    cost: null,
    input: d.detail ? d.detail.files.length : null,
  };
  const labels: Record<Tab, string> = {
    overview: t("run.tabOverview"),
    findings: t("run.tabFindings"),
    cost: t("run.tabCost"),
    input: t("run.tabInput"),
  };

  const range = d.run ? commitRange(d.run) : null;

  return (
    <>
      {failed && !shellFailing && updatedAt !== null && (
        <RefreshFailing at={updatedAt} />
      )}
      <div className="flex flex-wrap items-baseline gap-x-3.5 gap-y-1">
        <h3 className="font-serif text-[20px] leading-tight font-medium tracking-tight text-ink">
          {t("run.crumb", { n: d.n })}
        </h3>
        <div className="flex flex-wrap items-center gap-x-2.5 gap-y-1.5 text-[13.5px] text-muted">
          <Pill
            tone={outcomeTone(d.outcome)}
            title={outcomeTitle(d.outcome, d.reason, d.reason_label)}
          >
            {outcomeWord(d.outcome, d.reason)}
          </Pill>
          <span>
            {runKindWord(d.kind)}
            {d.run && (
              <>
                <Sep />
                {d.run.incremental ? t("run.incremental") : t("run.full")}
                {range && (
                  <span className="ml-1.5 font-mono text-[12.5px]">
                    {range}
                  </span>
                )}
              </>
            )}
          </span>
          <Sep />
          <span>{when(d.created_at, true)}</span>
        </div>
      </div>

      <div className="mt-5">
        <Tiles>
          {/* A skip with no call and no cost asked nothing of the model, so
            nothing went unpriced. A failure or an ok run without a call row
            (a timeout, a refused write, a run before llm_calls) may have
            been billed: unpriced, as the Runs page says. */}
          <Tile
            label={t("run.cost")}
            value={
              d.outcome === "skipped" && call === null && d.cost_usd == null
                ? "—"
                : money(d.cost_usd ?? null)
            }
          />
          <Tile label={t("run.elapsed")} value={duration(d.elapsed_ms)}>
            {/* total, not headers: a stream's headers come with the first
                byte, so headers_ms is no longer the model's time. */}
            {call?.total_ms != null && (
              <div className="mt-0.5 text-[12px] text-faint">
                {t("run.inModel", { time: duration(call.total_ms) })}
              </div>
            )}
          </Tile>
          <Tile
            label={t("run.findings")}
            value={d.run ? d.run.findings_posted : "—"}
          >
            {/* Beside the findings, never in them: a post is a finding or
                a task (user, 2026-11-17). */}
            {(d.run?.tasks_posted ?? 0) > 0 && (
              <div className="mt-0.5 text-[12px] text-faint">
                {t("run.tasksPosted", { count: d.run?.tasks_posted })}
              </div>
            )}
            {d.fixed.length > 0 && (
              <div className="mt-0.5 text-[12px] text-faint">
                {t("run.fixedEarlier", { count: d.fixed.length })}
              </div>
            )}
          </Tile>
          <Tile
            label={t("run.tokens")}
            value={
              inTokens === null && outTokens === null
                ? "—"
                : num((inTokens ?? 0) + (outTokens ?? 0))
            }
          >
            {inTokens ? (
              <div className="mt-0.5 text-[12px] text-faint">
                {t("run.fromCache", {
                  pct: Math.round(((cached ?? 0) / inTokens) * 100),
                })}
              </div>
            ) : null}
          </Tile>
        </Tiles>
      </div>

      <Tabs
        tabs={TABS}
        value={tab}
        onPick={pick}
        idPrefix="run"
        label={t("run.tabsLabel")}
        labels={labels}
        counts={counts}
      >
        {tab === "overview" && <Overview d={d} />}
        {tab === "findings" && <Findings d={d} pr={pr} />}
        {tab === "cost" && <CostTab d={d} />}
        {tab === "input" && <InputTab p={d.detail} />}
      </Tabs>
    </>
  );
}

const kvGrid = "grid grid-cols-1 gap-x-7 sm:grid-cols-2";

function Overview({ d }: { d: RunDetail }) {
  const { t } = useTranslation();
  const total = d.elapsed_ms;
  const gw = d.call?.total_ms ?? null;
  const stages = d.detail?.stages ?? [];
  // The stages run past the elapsed time (recording comes after it), so a
  // timeline is captioned with its own sum.
  const stagesMs = stages.reduce((s, x) => s + x.ms, 0);

  if (d.outcome === "skipped") {
    return (
      <Card title={t("run.skippedTitle")}>
        <p className="text-[14px] text-ink-dim">
          {outcomeTitle(d.outcome, d.reason, d.reason_label)}
        </p>
      </Card>
    );
  }

  return (
    <>
      <Card
        title={t("run.timeTitle")}
        note={
          d.detail && stagesMs > 0
            ? duration(stagesMs)
            : total !== null
              ? t("run.timeNote", { time: duration(total) })
              : undefined
        }
      >
        {d.detail && stagesMs > 0 ? (
          <StageTimeline p={d.detail} />
        ) : total !== null && gw !== null && gw <= total ? (
          <>
            <TimeBar
              label={t("run.timeNoergler")}
              ms={total - gw}
              total={total}
              cls="bg-s1"
            />
            <TimeBar
              label={t("run.timeGateway")}
              ms={gw}
              total={total}
              cls="bg-s3"
            />
          </>
        ) : (
          <Empty>{t("run.noCallTime")}</Empty>
        )}
      </Card>
      {d.detail && <ContextCard p={d.detail} />}
      {d.detail && <BlockingCard p={d.detail} />}
      {d.run && (
        <Card title={t("run.factsTitle")}>
          <dl className={kvGrid}>
            <KV
              k={t("run.mode")}
              v={d.run.incremental ? t("run.incremental") : t("run.full")}
            />
            <KV k={t("run.commits")} mono v={commitRange(d.run) ?? "—"} />
            <KV k={t("run.profile")} mono v={d.run.model} />
            <KV k={t("run.filesChanged")} v={num(d.run.files_changed)} />
            <KV
              k={t("run.lines")}
              mono
              v={`+${num(d.run.lines_added)} / −${num(d.run.lines_removed)}`}
            />
          </dl>
        </Card>
      )}
    </>
  );
}

function TimeBar({
  label,
  ms,
  total,
  cls,
}: {
  label: string;
  ms: number;
  total: number;
  cls: string;
}) {
  const pct = total > 0 ? Math.max(0.5, (ms / total) * 100) : 0;
  return (
    <div className="mb-2 grid grid-cols-[minmax(110px,190px)_1fr_64px] items-center gap-3 text-[13px]">
      <span className="truncate text-ink-dim">{label}</span>
      <div className="relative h-3.5 rounded-[3px] bg-border-soft">
        <div
          className={"absolute inset-y-0 left-0 rounded-[3px] " + cls}
          style={{ width: `${pct}%` }}
          title={`${label}: ${duration(ms)}`}
        />
      </div>
      <span className="text-right font-mono text-[12.5px] text-muted tabular-nums">
        {duration(ms)}
      </span>
    </div>
  );
}

/** PostedFindings is what this run posted, each with what came after: a
 *  reply, a later fix. moved is validation's moves, matched to a finding by
 *  file and new line. */
function PostedFindings({
  rows,
  pr,
  moved,
}: {
  rows: RunFinding[];
  pr: string | null;
  moved: { file: string; from: number; to: number }[];
}) {
  const { t } = useTranslation();
  return (
    <FindingList
      rows={rows}
      pr={pr}
      meta={(f) =>
        moved
          .filter((m) => m.file === f.file && m.to === f.line)
          .map((m) => t("run.movedFrom", { line: m.from }))
          .join(", ")
      }
      status={(f) => (
        <>
          {f.fixed && <div className="text-online">{t("run.fixedLater")}</div>}
          {f.replied && <div>{t("run.replied")}</div>}
        </>
      )}
    />
  );
}

function Findings({ d, pr }: { d: RunDetail; pr: string | null }) {
  const { t } = useTranslation();
  if (!d.run) {
    return (
      <Card>
        <Empty>{t("run.noRun")}</Empty>
      </Card>
    );
  }
  return (
    <>
      <Card title={t("run.tabFindings")}>
        {d.findings.length === 0 ? (
          <Empty>{t("run.noFindings")}</Empty>
        ) : (
          <PostedFindings
            rows={d.findings}
            pr={pr}
            moved={d.detail?.moved ?? []}
          />
        )}
        {d.detail?.verdict &&
          verdictRank(d.detail.verdict.model) !==
            verdictRank(d.detail.verdict.posted) && (
            <Note>
              {t(
                verdictRank(d.detail.verdict.posted) >
                  verdictRank(d.detail.verdict.model)
                  ? "run.verdictRaised"
                  : "run.verdictLowered",
                {
                  model: verdictWord(t, d.detail.verdict.model),
                  posted: verdictWord(t, d.detail.verdict.posted),
                },
              )}
            </Note>
          )}
      </Card>
      {d.detail && <NotPostedCard p={d.detail} />}
      {d.detail && (
        <PreExistingCard p={d.detail} tag={d.tag} base={d.bitbucket_url} />
      )}
      {d.detail && <ComplianceCard p={d.detail} />}
      {d.fixed.length > 0 && (
        <Card title={t("run.fixedTitle")}>
          <FindingList rows={d.fixed} pr={pr} />
        </Card>
      )}
    </>
  );
}

/** Seg is one segment of a stacked token bar; zero or absent draws nothing. */
function Seg({
  v,
  cls,
  title,
}: {
  v: number | null;
  cls: string;
  title: string;
}) {
  if (!v) return null;
  return <div className={"h-full " + cls} style={{ flex: v }} title={title} />;
}

/** RoundsCard is each gateway call of a review that used the tools; the
 *  cards above it hold their totals. */
function RoundsCard({ calls }: { calls: RunCall[] }) {
  const { t } = useTranslation();
  const tokens = (v: number | null) => (
    <td className={tdNum + (v === null ? " italic text-faint" : "")}>
      {v === null ? t("run.absent") : num(v)}
    </td>
  );
  return (
    <Card title={t("run.roundsTitle")}>
      <TableScroll>
        <table className={table}>
          <thead>
            <tr>
              <th className={th}>{t("run.round")}</th>
              <th className={thNum}>{t("run.input")}</th>
              <th className={thNum}>{t("run.laneCacheRead")}</th>
              <th className={thNum}>{t("run.output")}</th>
              <th className={thNum}>{t("run.cost")}</th>
              <th className={thNum}>{t("run.roundTime")}</th>
            </tr>
          </thead>
          <tbody>
            {calls.map((c, i) => (
              <tr key={i}>
                <td className={td}>{i + 1}</td>
                {tokens(c.input_tokens)}
                {tokens(c.cache_read_tokens)}
                {tokens(c.output_tokens)}
                <td className={tdNum}>{money(c.cost_usd)}</td>
                <td className={tdNum}>{duration(c.total_ms)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </TableScroll>
    </Card>
  );
}

type ToolCall = NonNullable<RunPipeline["tool_calls"]>[number];

const toolTone: Record<ToolCall["outcome"], Tone> = {
  ok: "ok",
  truncated: "skip",
  shown: "none",
  not_found: "none",
  refused: "skip",
  error: "fail",
};

/** ToolCallsCard is what the model asked to read, never what it got. An
 *  outcome a newer binary wrote prints as its code, capitalised like every
 *  pill word. */
function ToolCallsCard({ calls }: { calls: ToolCall[] }) {
  const { t } = useTranslation();
  return (
    <Card title={t("run.toolCallsTitle")}>
      <TableScroll>
        <table className={table}>
          <thead>
            <tr>
              <th className={th + " w-px"}>{t("run.tool")}</th>
              <th className={th}>{t("run.toolTarget")}</th>
              <th className={th + " w-px"}>{t("run.result")}</th>
              <th className={thNum + " w-px"}>{t("run.tokens")}</th>
            </tr>
          </thead>
          <tbody>
            {calls.map((c, i) => {
              const code = c.outcome.replaceAll("_", " ");
              return (
                <tr key={i}>
                  <td className={tdTag}>{c.tool}</td>
                  {/* anywhere, not break-word: only it lets a long path
                      shrink its column. The floor keeps it readable on a
                      phone, where the table scrolls. */}
                  <td className={td + " min-w-[180px]"}>
                    <code className="font-mono text-[12.5px] wrap-anywhere">
                      {c.target || "—"}
                    </code>
                  </td>
                  <td className={td}>
                    <Pill tone={toolTone[c.outcome] ?? "none"}>
                      {t(`run.toolOutcome.${c.outcome}`, {
                        defaultValue:
                          code.charAt(0).toUpperCase() + code.slice(1),
                      })}
                    </Pill>
                  </td>
                  <td className={tdNum}>{num(c.tokens)}</td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </TableScroll>
    </Card>
  );
}

function CostTab({ d }: { d: RunDetail }) {
  const { t } = useTranslation();
  const call = d.call;
  const rounds = d.calls ?? [];
  const toolCalls = d.detail?.tool_calls ?? [];
  if (call === null) {
    return (
      <>
        <Card>
          <Empty>{t("run.noCall")}</Empty>
        </Card>
        {toolCalls.length > 0 && <ToolCallsCard calls={toolCalls} />}
      </>
    );
  }
  const absent = t("run.absent");
  const tok = (v: number | null) => (v === null ? absent : num(v));
  const lane = (v: string | null) => (v === null ? absent : money(v));
  const input = call.input_tokens ?? 0;
  const output = call.output_tokens ?? 0;
  const scale = Math.max(input, output, 1);
  const reasoning = call.reasoning_tokens;
  const outText =
    call.output_tokens !== null && reasoning !== null
      ? call.output_tokens - reasoning
      : call.output_tokens;
  const totalCost = call.cost_usd !== null ? Number(call.cost_usd) : null;
  const share = (v: string | null) =>
    v === null || !totalCost ? null : (Number(v) / totalCost) * 100;

  const lanes: {
    k: string;
    tokens: number | null;
    v: string | null;
    sub?: boolean;
    /** Billed per call, not per token: no token count, a dash. */
    tool?: boolean;
  }[] = [
    {
      k: t("run.laneInput"),
      tokens: call.input_uncached_tokens,
      v: call.cost_input_usd,
    },
    {
      k: t("run.laneCacheRead"),
      tokens: call.cache_read_tokens,
      v: call.cost_cache_read_usd,
    },
    {
      k: t("run.laneCacheWrite"),
      tokens: call.cache_write_tokens,
      v: call.cost_cache_write_usd,
    },
    {
      k: t("run.laneOutput"),
      tokens: call.output_tokens,
      v: call.cost_output_usd,
    },
    {
      k: t("run.laneReasoning"),
      tokens: reasoning,
      v: call.cost_reasoning_usd,
      sub: true,
    },
    {
      k: t("run.laneTool"),
      tokens: null,
      v: call.cost_tool_usage_usd,
      tool: true,
    },
  ];

  return (
    <>
      <Card
        title={t("run.tokensTitle")}
        note={t("run.tokensTotal", {
          total: num(input + output),
        })}
      >
        {[
          {
            k: t("run.input"),
            total: input,
            segs: [
              {
                v: call.input_uncached_tokens,
                cls: "bg-s1",
                n: t("run.uncached"),
              },
              {
                v: call.cache_read_tokens,
                cls: "bg-s2",
                n: t("run.cacheRead"),
              },
              {
                v: call.cache_write_tokens,
                cls: "bg-s3",
                n: t("run.cacheWrite"),
              },
            ],
          },
          {
            k: t("run.output"),
            total: output,
            segs: [
              { v: outText, cls: "bg-s4", n: t("run.outputText") },
              { v: reasoning, cls: "texture-s4", n: t("run.reasoning") },
            ],
          },
        ].map((row) => (
          <div
            key={row.k}
            className="mb-2.5 grid grid-cols-[64px_1fr_86px] items-center gap-3 text-[13px]"
          >
            <span className="text-faint">{row.k}</span>
            <div className="h-5">
              <div
                className="flex h-full gap-0.5 overflow-hidden rounded-[4px]"
                style={{ width: `${(row.total / scale) * 100}%` }}
              >
                {row.segs.map((s) => (
                  <Seg
                    key={s.n}
                    v={s.v}
                    cls={s.cls}
                    title={`${s.n}: ${tok(s.v)}`}
                  />
                ))}
              </div>
            </div>
            <span className="text-right font-mono text-[12.5px] text-ink-dim tabular-nums">
              {num(row.total)}
            </span>
          </div>
        ))}
        <div className="mt-2 flex flex-wrap gap-x-4 gap-y-1 text-[12.5px] text-muted">
          {[
            {
              cls: "bg-s1",
              n: t("run.uncached"),
              v: call.input_uncached_tokens,
            },
            { cls: "bg-s2", n: t("run.cacheRead"), v: call.cache_read_tokens },
            {
              cls: "bg-s3",
              n: t("run.cacheWrite"),
              v: call.cache_write_tokens,
            },
            { cls: "bg-s4", n: t("run.outputText"), v: outText },
            { cls: "texture-s4", n: t("run.reasoning"), v: reasoning },
          ].map((l) => (
            <span key={l.n} className="inline-flex items-center gap-1.5">
              <i
                aria-hidden
                className={"inline-block h-2.5 w-2.5 rounded-[2px] " + l.cls}
              />
              {l.n}
              <span
                className={
                  "font-mono text-[12px] " +
                  (l.v === null ? "text-faint italic" : "text-ink-dim")
                }
              >
                {tok(l.v)}
              </span>
            </span>
          ))}
        </div>
      </Card>

      <Card title={t("run.costTitle")}>
        <TableScroll>
          <table className={table}>
            <thead>
              <tr>
                <th className={th}>{t("run.lane")}</th>
                <th className={thNum}>{t("run.tokens")}</th>
                <th className={thNum}>{t("run.usd")}</th>
                <th className={th + " w-[34%]"}>{t("run.share")}</th>
              </tr>
            </thead>
            <tbody>
              {lanes.map((l) => {
                const pct = l.sub ? null : share(l.v);
                return (
                  <tr key={l.k}>
                    <td
                      className={
                        td + (l.sub ? " pl-4 text-[12.5px] text-muted" : "")
                      }
                    >
                      {l.k}
                    </td>
                    <td
                      className={
                        tdNum + (l.tokens === null ? " italic text-faint" : "")
                      }
                    >
                      {l.tokens === null
                        ? l.tool
                          ? "—"
                          : absent
                        : num(l.tokens)}
                    </td>
                    <td
                      className={
                        tdNum + (l.v === null ? " italic text-faint" : "")
                      }
                    >
                      {lane(l.v)}
                    </td>
                    <td className={td}>
                      {pct !== null && (
                        <div className="h-2 overflow-hidden rounded-[4px] bg-track">
                          <div
                            className="h-full bg-s1"
                            style={{ width: `${Math.min(100, pct)}%` }}
                          />
                        </div>
                      )}
                    </td>
                  </tr>
                );
              })}
              <tr>
                <td className={td + " font-medium text-ink"}>
                  {t("run.total")}
                </td>
                <td className={tdNum + " text-ink"}>
                  {num(
                    call.input_tokens !== null || call.output_tokens !== null
                      ? input + output
                      : null,
                  )}
                </td>
                <td className={tdNum + " text-ink"}>
                  {money(call.cost_usd ?? null)}
                </td>
                <td className={td} />
              </tr>
            </tbody>
          </table>
        </TableScroll>
        <dl className={kvGrid + " mt-3"}>
          <KV
            k={t("run.keySpend")}
            mono
            v={call.key_spend_usd ? money(call.key_spend_usd) : absent}
          />
        </dl>
      </Card>

      <Card title={t("run.gatewayTitle")}>
        <dl className={kvGrid}>
          <KV k={t("run.profile")} mono v={call.profile} />
          <KV k={t("run.modelAnswered")} mono v={call.model || absent} />
          <KV k={t("run.deployment")} mono v={call.deployment || absent} />
          <KV
            k={t("run.reasoningSent")}
            mono
            v={call.reasoning_sent || absent}
          />
          <KV k={t("run.finishReason")} mono v={call.finish_reason || absent} />
          <KV k={t("run.callID")} mono v={call.call_id || absent} />
          <KV
            k={t("run.litellmVersion")}
            mono
            v={call.litellm_version || absent}
          />
          <KV k={t("run.headers")} mono v={duration(call.headers_ms)} />
          <KV k={t("run.totalCall")} mono v={duration(call.total_ms)} />
          <KV
            k={t("run.warnings")}
            v={
              call.warnings.length === 0
                ? t("run.none")
                : call.warnings.join("; ")
            }
          />
        </dl>
        {d.detail?.tools_off && toolCalls.length === 0 && (
          <Note>{t("run.toolsOff", { reason: d.detail.tools_off })}</Note>
        )}
      </Card>
      {rounds.length > 1 && <RoundsCard calls={rounds} />}
      {toolCalls.length > 0 && <ToolCallsCard calls={toolCalls} />}
    </>
  );
}
