// A pull request's posted findings as a list: the headline leads, where it is
// follows under it. The PR page and a run's pane share it, so a finding reads
// the same in both.
import type { ReactNode } from "react";
import type { PRFinding, RunFinding } from "./api";
import { commentUrl, severityTone, severityWord } from "./format";
import { FindingText } from "./RunPipeline";
import { Pill, Sep, Where } from "./ui";

export function FindingList<F extends PRFinding | RunFinding>({
  rows,
  pr,
  meta,
  status,
}: {
  rows: F[];
  pr: string | null;
  /** More about where it is, after the location (the run that posted it). */
  meta?: (f: F) => ReactNode;
  /** What became of it, on the right. */
  status?: (f: F) => ReactNode;
}) {
  return (
    <ul>
      {rows.map((f, i) => {
        const more = meta?.(f);
        return (
          <li
            key={`${f.file}:${f.line}:${i}`}
            className="grid gap-x-4 gap-y-1.5 border-b border-border-soft py-3 text-[14px] first:pt-1 last:border-b-0 last:pb-1 sm:grid-cols-[6.5rem_minmax(0,1fr)_auto]"
          >
            <div>
              <Pill tone={severityTone(f.severity)}>
                {severityWord(f.severity)}
              </Pill>
            </div>
            <div className="min-w-0">
              {/* The headline only: the full text is one click away on the
                  PR, through the location link. */}
              <FindingText headline={f.headline} />
              <div className="mt-0.5 text-[12.5px] break-words text-muted">
                <span className="font-mono">
                  <Where file={f.file} line={f.line} href={commentUrl(pr, f)} />
                </span>
                {more && (
                  <>
                    <Sep />
                    {more}
                  </>
                )}
              </div>
            </div>
            <div className="text-[12.5px] text-muted empty:hidden sm:text-right">
              {status?.(f)}
            </div>
          </li>
        );
      })}
    </ul>
  );
}
