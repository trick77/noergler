import { useTranslation } from "react-i18next";
import type { Live, LiveSlot } from "./api";
import {
  ago,
  byLastRun,
  elapsedSince,
  outcomeTone,
  outcomeWord,
  outcomeTitle,
  pollClock,
} from "./format";
import { usePoll, useNow } from "./usePoll";
import {
  Card,
  Empty,
  Footer,
  PageLoading,
  Pill,
  PrTag,
  RefreshFailing,
  Sep,
  TeamPill,
  column,
  page,
  pageTitle,
  table,
  td,
  tdNum,
  tdTag,
  th,
  thNum,
} from "./ui";

/** Slots draws the inference pool as what it is: N slots, each free or
 *  holding one gateway call. The pool is six wide by default, so a single
 *  "currently reviewing" row would misreport the instance as doing one thing
 *  at a time. A call keeps its slot while it runs, so nothing jumps between
 *  two polls. */
function Slots({
  capacity,
  slots,
  base,
  now,
}: {
  capacity: number;
  slots: LiveSlot[];
  base: string;
  now: number;
}) {
  const { t } = useTranslation();
  return (
    <ul
      className="grid grid-cols-1 gap-2 sm:grid-cols-2 sm:gap-2.5 lg:grid-cols-3"
      aria-label={t("live.slotsBusy", { busy: slots.length, capacity })}
    >
      {Array.from({ length: capacity }, (_, i) => {
        const it = slots.find((s) => s.slot === i);
        if (!it)
          return (
            <li
              key={i}
              className="flex items-center rounded-ui border border-border-soft px-4 py-2.5 text-[13px] text-muted sm:min-h-28 sm:items-end sm:py-3.5"
            >
              {t("live.slotFree")}
            </li>
          );
        return (
          <li
            key={i}
            // One line on a phone, where a full pool of tall slots would
            // push the queue off the screen.
            className="flex min-w-0 items-center justify-between gap-3 rounded-ui border border-accent bg-accent-dim/45 px-4 py-2.5 sm:min-h-28 sm:flex-col sm:items-start sm:py-3.5"
          >
            <span className="min-w-0 sm:max-w-full">
              <span className="block font-mono text-[13.5px] break-words text-ink">
                <PrTag tag={it.tag} base={base} />
              </span>
              <span
                className="mt-0.5 block text-[13px] text-ink-dim"
                title={it.team}
              >
                {it.team_name}
                {it.kind === "almanach note" && (
                  <>
                    <Sep />
                    {t("live.almanachNote")}
                  </>
                )}
              </span>
            </span>
            <span className="font-serif text-[18px] leading-none whitespace-nowrap text-ink tabular-nums sm:text-[24px]">
              {elapsedSince(it.since, now)}
            </span>
          </li>
        );
      })}
    </ul>
  );
}

export function LivePage() {
  const { t } = useTranslation();
  // 3s: fast enough that a review starting is visible while you watch,
  // slow enough that the access log stays quiet (these paths are silenced
  // server-side for exactly this reason).
  const poll = usePoll<Live>("live", 3000);
  const { data, failed, updatedAt } = poll;
  const wall = useNow(1000);
  // A failing refresh freezes the clocks at the last reading: counting on
  // against frozen rows showed a dead instance as a review stuck for ages.
  // So does a tab coming back, until its first refresh lands.
  const now = pollClock(poll, wall);

  if (!data) {
    return (
      <PageLoading
        title={t("nav.live")}
        failed={failed}
        what={t("live.failedWhat")}
      />
    );
  }

  // Absent from an older server.
  const slots = data.slots ?? [];
  // A running PR is in a slot only while its gateway call runs. An Almanach
  // note is not that call: its PR may be in its next run already.
  const inSlot = new Set(
    slots.filter((s) => s.kind === "inference").map((s) => s.tag),
  );
  const outside = data.running.filter((it) => !inSlot.has(it.tag));

  return (
    <div className={page}>
      <div className={column}>
        <h2 className={pageTitle}>{t("nav.live")}</h2>

        {failed && updatedAt !== null && (
          <RefreshFailing at={updatedAt} now={wall} />
        )}

        <Card
          title={t("live.pool")}
          // "max N per team", not "N per team": the per-team figure is a
          // ceiling nested inside the global one, not a reservation. A team
          // is not owed two slots, it is stopped from taking more than two.
          note={
            <>
              {t("live.slotsBusy", {
                busy: slots.length,
                capacity: data.pool_capacity,
              })}
              <Sep />
              {t("live.maxPerTeam", { count: data.pool_per_team })}
            </>
          }
          bare
        >
          <Slots
            capacity={data.pool_capacity}
            slots={slots}
            base={data.bitbucket_url}
            now={now}
          />
        </Card>

        {outside.length > 0 && (
          <Card title={t("live.outside")} note={t("live.outsideNote")}>
            <table className={table}>
              <tbody>
                {outside.map((it) => (
                  <tr key={it.tag}>
                    <td className={tdTag}>
                      <PrTag tag={it.tag} base={data.bitbucket_url} />
                    </td>
                    <td className={td + " w-px"}>
                      <TeamPill name={it.team_name} slug={it.team} />
                    </td>
                    <td className={tdNum}>{elapsedSince(it.since, now)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </Card>
        )}

        <Card
          title={t("live.queue")}
          note={
            <>
              {t("live.waitingCount", { count: data.depth })}
              <Sep />
              {t("live.inFlightExcluded")}
            </>
          }
        >
          {data.waiting.length === 0 ? (
            <Empty>{t("live.queueEmpty")}</Empty>
          ) : (
            <table className={table}>
              <thead>
                <tr>
                  <th className={th}>{t("live.pullRequest")}</th>
                  <th className={th + " w-px"}>{t("live.team")}</th>
                  <th className={thNum}>{t("live.waiting")}</th>
                </tr>
              </thead>
              <tbody>
                {data.waiting.map((it) => (
                  <tr key={it.tag}>
                    <td className={tdTag}>
                      <PrTag tag={it.tag} base={data.bitbucket_url} />
                    </td>
                    <td className={td + " w-px"}>
                      <TeamPill name={it.team_name} slug={it.team} />
                    </td>
                    <td className={tdNum}>{elapsedSince(it.since, now)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          )}
        </Card>

        {/* Enabled teams that have run, and nothing else: the server filters.
            No State column, it is configuration, not live; the Teams page
            has it. The outcome pill sits in its own column, never after a
            time: a pill trailing "1m ago" reads as a label on the time. */}
        <Card title={t("live.teams")}>
          {data.teams.length === 0 ? (
            <Empty>{t("live.noRuns")}</Empty>
          ) : (
            <table className={table}>
              <thead>
                <tr>
                  <th className={th}>{t("live.team")}</th>
                  {/* nowrap: w-px shrinks the column to its widest word. */}
                  <th className={th + " w-px whitespace-nowrap"}>
                    {t("live.lastOutcome")}
                  </th>
                  <th className={thNum}>{t("live.lastReviewed")}</th>
                  <th className={thNum}>{t("live.lastRun")}</th>
                </tr>
              </thead>
              <tbody>
                {byLastRun(data.teams).map((tm) => (
                  <tr key={tm.slug}>
                    <td className={td} title={tm.slug}>
                      {tm.name}
                    </td>
                    <td className={td + " w-px"}>
                      <Pill
                        tone={outcomeTone(tm.last_outcome)}
                        title={outcomeTitle(
                          tm.last_outcome,
                          tm.last_reason,
                          tm.last_reason_label,
                        )}
                      >
                        {outcomeWord(tm.last_outcome, tm.last_reason)}
                      </Pill>
                    </td>
                    <td className={tdNum}>{ago(tm.last_reviewed, now)}</td>
                    <td className={tdNum}>{ago(tm.last_run, now)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          )}
        </Card>
      </div>
      <Footer />
    </div>
  );
}
