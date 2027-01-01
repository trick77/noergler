import { useState, type ReactNode } from "react";
import { useTranslation } from "react-i18next";
import type {
  EvalCase,
  EvalDetail,
  EvalFile,
  EvalRun,
  Evals,
  EvalState,
} from "./api";
import {
  date,
  duration,
  money,
  moneyFine,
  num,
  sentence,
  when,
} from "./format";
import { readParam, writeParam } from "./urlState";
import { usePoll } from "./usePoll";
import {
  Card,
  Empty,
  Failed,
  FilterTrack,
  Footer,
  PageLoading,
  Pill,
  Tile,
  Tiles,
  column,
  fieldLabel,
  page,
  pageTitle,
  table,
  td,
  tdNum,
  th,
  thNum,
} from "./ui";

// The eval runs, shown and never started here (user, 2026-12-30). Every
// figure is the server's: nothing is counted in the browser, or two of them
// could come from two rules. No title: the nav names the page.

type Show = "deviations" | "all";

// The table's filters, "" for all. Named for the URL.
const SIZES = ["", "full", "selection"] as const;
const ORIGINS = ["", "instance", "shipped"] as const;

/** useFilter is a filter kept in the URL; a value it does not know is all. */
function useFilter<T extends string>(name: string, known: readonly T[]) {
  const [value, setValue] = useState(
    () => known.find((k) => k === readParam(name)) ?? known[0],
  );
  const set = (next: T) => {
    writeParam(name, next, known[0]);
    setValue(next);
  };
  return [value, set] as const;
}

/** EvalsPage is the table of all runs over the picked one. Not polled: a run
 *  takes minutes and is made by hand, and a new one must not move the
 *  selection under a reader. */
export function EvalsPage() {
  const { t } = useTranslation();
  const [picked, setPicked] = useState(() => readParam("run"));
  const [size, setSize] = useFilter("size", SIZES);
  const [origin, setOrigin] = useFilter("origin", ORIGINS);
  const list = usePoll<Evals>("evals");

  if (list.data === null)
    return (
      <PageLoading
        title={t("nav.evals")}
        titleClass={pageTitle}
        failed={list.failed}
        what={t("evals.what")}
      />
    );

  const { runs, unreadable } = list.data;
  const id = picked || list.data.default;
  // Of all runs: a filter narrows the table, never what is shown below it.
  const run = runs.find((r) => r.id === id);
  const shown = runs.filter(
    (r) =>
      (size === "" || r.selection === (size === "selection")) &&
      (origin === "" || r.origin === origin),
  );
  const pick = (next: string) => {
    writeParam("run", next, "");
    setPicked(next);
  };
  return (
    <div className={page}>
      <div className={column}>
        {run && <Mismatch run={run} />}
        <Card
          title={t("evals.runs")}
          note={
            size === "" && origin === ""
              ? t("evals.total", { count: runs.length })
              : t("evals.filtered", { n: shown.length, of: runs.length })
          }
          right={
            <span className="flex flex-wrap gap-2 sm:justify-end">
              <FilterTrack
                label={t("evals.size")}
                options={SIZES.map((s) => ({
                  value: s,
                  label: t(`evals.sizes.${s || "all"}`),
                }))}
                value={size}
                onChange={setSize}
              />
              <FilterTrack
                label={t("evals.originHead")}
                options={ORIGINS.map((o) => ({
                  value: o,
                  label:
                    o === "" ? t("evals.anyOrigin") : t(`evals.origin.${o}`),
                }))}
                value={origin}
                onChange={setOrigin}
              />
            </span>
          }
        >
          {shown.length === 0 ? (
            <Empty>{t("evals.noMatch")}</Empty>
          ) : (
            <RunTable runs={shown} current={id} onPick={pick} />
          )}
          {unreadable.map((u) => (
            <p
              key={u.name}
              className="mt-2.5 text-[12.5px] break-words text-ochre"
            >
              {t("evals.unreadable", { name: u.name, reason: u.reason })}
            </p>
          ))}
        </Card>
        {run ? <PickedRun run={run} /> : <Empty>{t("evals.noRun")}</Empty>}
      </div>
      <Footer />
    </div>
  );
}

/** Mismatch says when the shown run had another corpus or prompt than this
 *  release. That it ran only some of the cases is the table's to say (user,
 *  2027-01-01). */
function Mismatch({ run }: { run: EvalRun }) {
  const { t } = useTranslation();
  const said: string[] = [];
  if (run.draft) said.push(t("evals.draft"));
  const { corpus_state: corpus, prompt_state: prompt } = run;
  if (corpus === prompt && corpus !== "current")
    said.push(t(`evals.bothState.${corpus}`));
  else {
    if (corpus !== "current") said.push(t(`evals.corpusState.${corpus}`));
    if (prompt !== "current") said.push(t(`evals.promptState.${prompt}`));
  }
  if (said.length === 0) return null;
  return <p className="mb-6 text-[13.5px] text-ochre">{said.join(" ")}</p>;
}

/** ranAt is when a run was made: to the minute where the instance kept it,
 *  the day alone for one made elsewhere. */
const ranAt = (run: EvalRun) =>
  run.kept_at === null ? date(run.date) : when(run.kept_at);

function Origin({ run }: { run: EvalRun }) {
  const { t } = useTranslation();
  return (
    <Pill tone={run.origin === "instance" ? "none" : "quiet"}>
      {t(`evals.origin.${run.origin}`)}
    </Pill>
  );
}

const sub = "block text-[12px] text-muted";
const mono = "font-mono text-[12.5px]";

function RunTable({
  runs,
  current,
  onPick,
}: {
  runs: EvalRun[];
  current: string;
  onPick: (id: string) => void;
}) {
  const { t } = useTranslation();
  const head = " sticky top-0 bg-panel whitespace-nowrap";
  const cell = td + " align-top whitespace-nowrap";
  const figure = tdNum + " align-top text-[12.5px]";
  const state = (s: EvalState) => t(`evals.corpusCell.${s}`);
  return (
    <div className="max-h-[420px] overflow-auto overscroll-x-contain">
      <table className={table}>
        <thead>
          <tr>
            <th className={th + head}>{t("evals.date")}</th>
            <th className={th + head}>{t("evals.originHead")}</th>
            <th className={th + head}>{t("evals.model")}</th>
            <th className={th + head}>{t("evals.cases")}</th>
            <th className={thNum + head}>{t("evals.caught")}</th>
            <th className={thNum + head}>{t("evals.extra")}</th>
            <th className={thNum + head}>{t("evals.controlsClean")}</th>
            <th className={th + head + " pl-4"}>{t("evals.tools")}</th>
            <th className={thNum + head}>$</th>
            <th className={thNum + head}>{t("evals.perCase")}</th>
            <th className={thNum + head}>{t("evals.time")}</th>
          </tr>
        </thead>
        <tbody>
          {runs.map((r) => (
            <tr
              key={r.id}
              aria-current={r.id === current ? "true" : undefined}
              className={
                "cursor-pointer " + (r.id === current ? "bg-active" : "")
              }
              onClick={() => onPick(r.id)}
            >
              <td className={cell}>
                <button
                  type="button"
                  className="text-left hover:text-ink focus-visible:outline-2 focus-visible:outline-accent"
                >
                  {ranAt(r)}
                  <span className={sub}>
                    {t("evals.number", { n: r.number })}
                  </span>
                </button>
              </td>
              <td className={cell}>
                <Origin run={r} />
              </td>
              <td className={cell}>
                <span className={mono}>{r.model}</span>
                <span className={sub}>{sentence(r.effort)}</span>
              </td>
              <td className={cell}>
                {num(r.tally.cases)}
                <span className={sub}>
                  {r.selection
                    ? t("evals.sizes.selection")
                    : state(r.corpus_state)}
                </span>
              </td>
              <td className={figure}>
                {r.tally.caught} / {r.tally.seeded}
              </td>
              <td className={figure}>{num(r.tally.extra)}</td>
              <td className={figure}>
                {r.tally.controls_clean} / {r.tally.controls}
              </td>
              <td className={cell + " pl-4"}>
                {t(r.tools ? "evals.on" : "evals.off")}
              </td>
              <td className={figure}>
                {r.cost_usd === null ? "—" : money(r.cost_usd).slice(1)}
              </td>
              <td className={figure}>
                {r.cost_per_case_usd === null
                  ? "—"
                  : moneyFine(r.cost_per_case_usd).slice(1)}
              </td>
              <td className={figure}>
                {duration(r.seconds === null ? null : r.seconds * 1000)}
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

function PickedRun({ run }: { run: EvalRun }) {
  const { t } = useTranslation();
  const y = run.tally;
  const of = (n: number) => t("evals.of", { n });
  const path = `evals/${encodeURIComponent(run.id)}`;
  const note = [
    t(`evals.origin.${run.origin}`),
    run.version && t("evals.version", { version: run.version }),
  ]
    .filter(Boolean)
    .join(", ");
  const info = (
    what:
      | "controls"
      | "extra"
      | "dropped"
      | "falseTasks"
      | "falseFixed"
      | "repeated"
      | "output",
    good: "higher" | "lower" | "zero" | "cheaper",
  ) => (
    <>
      {t(`evals.info.${what}`)}
      <span className="mt-1.5 block font-medium text-ink">
        {t(`evals.${good}`)}
      </span>
    </>
  );
  return (
    <>
      <Card
        bare
        title={t("evals.runOf", {
          model: run.model,
          effort: sentence(run.effort),
          date: ranAt(run),
          n: run.number,
        })}
        note={note}
        right={
          <a
            href={`/api/dashboard/${path}/run.json`}
            download
            className="text-[13px] text-muted underline underline-offset-3 hover:text-ink"
          >
            {t("evals.download")}
          </a>
        }
      >
        <Tiles cols={3}>
          <Tile
            label={t("evals.tile.caught")}
            value={num(y.caught)}
            note={of(y.seeded)}
          />
          <Tile
            label={t("evals.tile.controls")}
            info={info("controls", "higher")}
            value={num(y.controls_clean)}
            note={of(y.controls)}
          />
          <Tile
            label={t("evals.tile.extra")}
            info={info("extra", "lower")}
            value={num(y.extra)}
            note={t("evals.onControls", { n: y.control_extra })}
          />
          <Tile
            label={t("evals.tile.dropped")}
            info={info("dropped", "lower")}
            value={num(y.dropped)}
          />
          <Tile
            label={t("evals.tile.falseTasks")}
            info={info("falseTasks", "zero")}
            value={num(y.false_tasks)}
          />
          <Tile
            label={t("evals.tile.falseFixed")}
            info={info("falseFixed", "zero")}
            value={num(y.false_fixed)}
          />
          <Tile
            label={t("evals.tile.repeated")}
            info={info("repeated", "zero")}
            value={num(y.repeated)}
          />
          <Tile label={t("evals.tile.incomplete")} value={num(y.incomplete)} />
          <Tile
            label={t("evals.tile.output")}
            info={info("output", "cheaper")}
            value={num(run.output_per_case)}
          />
        </Tiles>
      </Card>
      {/* Keyed: another run's cases start closed and never show the last
          run's while they load. */}
      <Cases key={run.id} run={run} path={path} />
    </>
  );
}

function Cases({ run, path }: { run: EvalRun; path: string }) {
  const { t } = useTranslation();
  const [show, setShow] = useState<Show>("deviations");
  const { data, failed } = usePoll<EvalDetail>(path);
  const older = run.corpus_state !== "current";
  const groups = (data?.groups ?? [])
    .map((g) => ({
      ...g,
      shown: g.cases.filter((c) => show === "all" || c.deviates),
    }))
    .filter((g) => g.shown.length > 0);
  return (
    <Card
      bare
      title={t("evals.cases")}
      note={t("evals.deviating", {
        n: run.tally.deviating,
        of: run.tally.cases,
      })}
      right={
        <FilterTrack<Show>
          label={t("evals.show")}
          value={show}
          onChange={setShow}
          options={[
            { value: "deviations", label: t("evals.deviations") },
            { value: "all", label: t("evals.all") },
          ]}
        />
      }
    >
      {data === null ? (
        failed ? (
          <Failed what={t("evals.whatRun")} />
        ) : (
          <div className="skeleton h-24 rounded-ui" />
        )
      ) : (
        <div className="overflow-hidden rounded-ui border border-border bg-panel">
          {groups.length === 0 && (
            <div className="px-3.5 py-3">
              <Empty>{t("evals.noDeviation")}</Empty>
            </div>
          )}
          {groups.map((g) => (
            <section
              key={g.kind}
              className="border-t border-border first:border-t-0"
            >
              <h4 className="px-3.5 pt-4 pb-1.5 text-[12.5px] font-normal text-muted">
                <span className="mr-2 text-[13.5px] font-medium text-ink">
                  {t(`evals.kind.${g.kind}`)}
                </span>
                {t("evals.asExpected", {
                  n: g.tally.cases - g.tally.deviating,
                  of: g.tally.cases,
                })}
              </h4>
              {g.shown.map((c) => (
                <CaseRow key={c.name} c={c} older={older} />
              ))}
            </section>
          ))}
        </div>
      )}
    </Card>
  );
}

function CaseRow({ c, older }: { c: EvalCase; older: boolean }) {
  const { t } = useTranslation();
  const [open, setOpen] = useState(false);
  return (
    <details
      className="border-t border-border-soft"
      onToggle={(e) => setOpen(e.currentTarget.open)}
    >
      <summary className="grid cursor-pointer list-none items-start gap-x-3.5 gap-y-1 px-3.5 py-2 hover:bg-active/50 focus-visible:outline-2 focus-visible:-outline-offset-2 focus-visible:outline-accent sm:grid-cols-[minmax(0,1fr)_auto] [&::-webkit-details-marker]:hidden">
        <span className="min-w-0">
          <span className={mono + " break-words text-ink"}>{c.name}</span>
          <span
            className={
              "block text-[13px] text-muted " +
              (open ? "max-w-[100ch]" : "truncate")
            }
          >
            {c.in_corpus ? c.description : t("evals.gone")}
          </span>
        </span>
        <span className="flex flex-wrap gap-1.5 sm:justify-end">
          <CasePills c={c} />
        </span>
      </summary>
      {/* Only an open case draws its code: a run is some seventy files. */}
      {open && <CaseBody c={c} older={older} />}
    </details>
  );
}

function CasePills({ c }: { c: EvalCase }) {
  const { t } = useTranslation();
  const whole = c.caught === c.seeded;
  const count = c.seeded > 1 ? ` ${c.caught} / ${c.seeded}` : "";
  return (
    <>
      {c.incomplete !== "" && (
        <Pill tone="skip">{t("evals.pill.incomplete")}</Pill>
      )}
      {c.seeded > 0 && (
        <Pill tone={whole ? "ok" : "fail"}>
          {t(whole ? "evals.pill.caught" : "evals.pill.missed") + count}
        </Pill>
      )}
      {c.seeded === 0 && !c.deviates && (
        <Pill tone="ok">{t("evals.pill.clean")}</Pill>
      )}
      {c.extra > 0 && (
        <Pill tone={c.control ? "fail" : "skip"}>
          {t("evals.pill.extra", { n: c.extra })}
        </Pill>
      )}
      {c.false_tasks > 0 && (
        <Pill tone="fail">
          {t("evals.pill.falseTasks", { count: c.false_tasks })}
        </Pill>
      )}
      {c.false_fixed.length > 0 && (
        <Pill tone="fail">
          {t("evals.pill.falseFixed", { n: c.false_fixed.length })}
        </Pill>
      )}
      {c.repeated.length > 0 && (
        <Pill tone="fail">
          {t("evals.pill.repeated", { n: c.repeated.length })}
        </Pill>
      )}
      {c.dropped.length > 0 && (
        <Pill tone="quiet">
          {t("evals.pill.dropped", { n: c.dropped.length })}
        </Pill>
      )}
    </>
  );
}

/** Part is one labelled block of an open case; at is its place or code. */
function Part({
  label,
  at,
  children,
}: {
  label: string;
  at?: string;
  children?: ReactNode;
}) {
  return (
    <div className="min-w-0 text-[13.5px] break-words text-ink-dim">
      <div className={"mb-1 " + fieldLabel}>
        {label} {at && <span className={mono}>{at}</span>}
      </div>
      <div className="max-w-[90ch] space-y-1.5">{children}</div>
    </div>
  );
}

function CaseBody({ c, older }: { c: EvalCase; older: boolean }) {
  const { t } = useTranslation();
  return (
    <div className="grid grid-cols-[minmax(0,1fr)] gap-3.5 px-3.5 pt-1 pb-4">
      {c.incomplete !== "" && (
        <Part label={t("evals.pill.incomplete")}>
          <p className="text-ochre">{sentence(c.incomplete)}</p>
        </Part>
      )}
      {c.expected.length === 0 && (
        <Part label={t("evals.expected")}>
          <p>{t("evals.nothingExpected")}</p>
        </Part>
      )}
      {c.expected.map((e) => (
        <Part
          key={e.id}
          label={t("evals.expected")}
          at={
            e.file === ""
              ? e.id
              : e.lines.length > 0
                ? `${e.file}:${e.lines.join("–")}`
                : e.file
          }
        >
          <p>{e.why}</p>
          {!e.found && (
            <p className="text-danger-ink">
              {e.miss ? sentence(e.miss) : t("evals.notFound")}
            </p>
          )}
        </Part>
      ))}
      {c.false_fixed.length > 0 && (
        <Part
          label={t("evals.tile.falseFixed")}
          at={c.false_fixed.join(", ")}
        />
      )}
      {c.repeated.length > 0 && (
        <Part label={t("evals.tile.repeated")} at={c.repeated.join(", ")} />
      )}
      {c.findings.map((f, i) => (
        <Part key={i} label={t("evals.finding")} at={`${f.file}:${f.line}`}>
          {f.headline && <p className="font-medium text-ink">{f.headline}</p>}
          <p className="whitespace-pre-line">{f.comment}</p>
        </Part>
      ))}
      {c.dropped.map((d, i) => (
        <Part key={i} label={t("evals.dropped")} at={d.reason}>
          <p>
            {d.headline}{" "}
            <span
              className={mono + " text-muted"}
            >{`${d.file}:${d.line}`}</span>
          </p>
        </Part>
      ))}
      {(c.changed || (older && c.files.length > 0)) && (
        <p className="text-[12.5px] text-ochre">
          {t(c.changed ? "evals.changed" : "evals.codeNow")}
        </p>
      )}
      {c.files.map((f) => (
        <Code key={f.path} f={f} />
      ))}
    </div>
  );
}

function Code({ f }: { f: EvalFile }) {
  const { t } = useTranslation();
  return (
    <div className="min-w-0">
      <div className={"mb-1 break-words " + fieldLabel}>
        <span className={mono}>{f.path}</span>
        {f.is_diff && ` ${t("evals.diffOnly")}`}
      </div>
      <pre
        tabIndex={0}
        aria-label={f.path}
        className="overflow-x-auto rounded-ui-sm border border-border-soft bg-bg py-2 font-mono text-[12.5px] leading-[1.55] text-ink-dim focus-visible:outline-2 focus-visible:outline-accent"
      >
        {f.text
          .replace(/\n$/, "")
          .split("\n")
          .map((line, i) => {
            const hit = f.marks.some(([a, b]) => i + 1 >= a && i + 1 <= b);
            return (
              <span
                key={i}
                data-hit={hit || undefined}
                className={
                  "block min-w-max px-3 " + (hit ? "bg-ochre-wash" : "")
                }
              >
                {!f.is_diff && (
                  <span
                    aria-hidden
                    className="mr-3.5 inline-block w-[3ch] text-right text-faint select-none"
                  >
                    {i + 1}
                  </span>
                )}
                {line || " "}
              </span>
            );
          })}
      </pre>
    </div>
  );
}
