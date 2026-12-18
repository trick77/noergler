// Golden for backend/internal/prompts/help/faq.txt: the dashboard FAQ as the
// plain-text handbook topics noergler answers from on a PR. The catalog is the
// source; the Go side embeds the checked-in file and never runs Node. A FAQ
// change without regenerating the file fails here.
import { beforeAll, expect, test } from "vitest";
import { reasonLabel } from "./format";
import i18n from "./i18n";
import { en } from "./i18n/en";
import { RUNS_LIMIT } from "./runsLimit";
import { SKIPS, type Skip } from "./skips";

const UPDATE_COMMAND =
  "cd ui && FAQ_HANDBOOK_UPDATE=1 npx vitest run src/faqHandbook.test.ts";

// A variable, not a literal: Vite rewrites new URL("<literal>", import.meta.url)
// into an asset URL.
const GOLDEN_REL = "../../backend/internal/prompts/help/faq.txt";
const GOLDEN = decodeURIComponent(
  new URL(GOLDEN_REL, import.meta.url).pathname,
);

type Faq = typeof en.faq;
type TextKey = Exclude<keyof Faq, "skipWhy">;

interface Entry {
  q: TextKey;
  a: TextKey[];
  /** The skip reasons follow the answers, one line each. */
  skips?: true;
  note?: TextKey;
}

// Every FAQ question lands in exactly one block; the Go side splits on the
// marker lines and serves each block as topic faq_<id>.
const BLOCKS: { id: string; entries: Entry[] }[] = [
  {
    id: "faq_not_reviewed",
    entries: [
      { q: "whyNotQ", a: ["whyNotA"], skips: true, note: "whyNotNote" },
      { q: "stoppedQ", a: ["stoppedA"] },
      { q: "rateLimitedQ", a: ["rateLimitedA"] },
    ],
  },
  {
    id: "faq_agents_md",
    entries: [
      { q: "agentsQ", a: ["agentsA1", "agentsA2", "agentsA3"] },
      { q: "agentsWhyQ", a: ["agentsWhyA1", "agentsWhyA2"] },
    ],
  },
  {
    id: "faq_usage",
    entries: [
      { q: "askQ", a: ["askA1", "askA2"] },
      { q: "stopQ", a: ["stopA1", "stopA2", "stopA3"] },
      { q: "filesQ", a: ["filesA1", "filesA2"] },
    ],
  },
];

/** plain turns the catalog's page markup into text a model reads. Unknown
 *  markup fails rather than leaking a tag into the handbook. */
function plain(s: string): string {
  const out = s
    .replace(/<code>(.*?)<\/code>/g, "`$1`")
    .replace(/<\/?(strong|study)>/g, "")
    .replaceAll("{{n}}", String(RUNS_LIMIT));
  if (/<\/?[a-z]+>|\{\{/.test(out)) {
    throw new Error(`unhandled markup in ${JSON.stringify(s)}`);
  }
  return out;
}

// On the page a skip reason's "See below." points further down; in the
// handbook its explanation is another topic, named here.
const SEE_TOPIC: Partial<Record<Skip, string>> = {
  agents_md_missing: "faq_agents_md",
  agents_md_too_large: "faq_agents_md",
  branch_opt_out: "faq_usage",
};

function skipWhy(code: Skip): string {
  const why = plain(en.faq.skipWhy[code]);
  if (!/\bbelow\b/i.test(why)) return why;
  const topic = SEE_TOPIC[code];
  if (!topic)
    throw new Error(`skip reason ${code} points below; map it to a topic`);
  return why.replace(/See below\./, `See topic \`${topic}\`.`);
}

function render(): string {
  const parts = [
    "Generated from the dashboard FAQ by ui/src/faqHandbook.test.ts; never edit by hand.",
    `Regenerate: ${UPDATE_COMMAND}`,
  ];
  for (const block of BLOCKS) {
    parts.push("", `=== ${block.id} ===`);
    block.entries.forEach((e, i) => {
      if (i > 0) parts.push("");
      parts.push(`Q: ${plain(en.faq[e.q])}`);
      for (const a of e.a) parts.push(plain(en.faq[a]));
      if (e.skips) {
        parts.push("Skip reasons (code, label, what to do):");
        for (const code of SKIPS) {
          const line = `- ${code}, ${reasonLabel(code)}: ${skipWhy(code)}`;
          // A skip line is short: any "below" left is a dangling pointer.
          if (/\bbelow\b/i.test(line)) {
            throw new Error(`dangling pointer in ${JSON.stringify(line)}`);
          }
          parts.push(line);
        }
      }
      if (e.note) parts.push(`Note: ${plain(en.faq[e.note])}`);
    });
  }
  const out = parts.join("\n") + "\n";
  // "See below" points at the page, never at a handbook topic.
  const dangling = /\bsee\s+(\S+\s+)?below\b/i.exec(out);
  if (dangling)
    throw new Error(`dangling pointer ${JSON.stringify(dangling[0])}`);
  return out;
}

// @types/node is no dependency of the UI; the two calls this test makes.
interface Fs {
  readFileSync(path: string, encoding: "utf8"): string;
  writeFileSync(path: string, data: string): void;
}
const FS_MODULE = "node:fs";

function env(name: string): string | undefined {
  return (globalThis as unknown as { process: { env: Record<string, string> } })
    .process.env[name];
}

beforeAll(async () => {
  await i18n.changeLanguage("en");
});

test("every FAQ entry lands in exactly one handbook block", () => {
  const placed: string[] = ["skipWhy"];
  for (const block of BLOCKS) {
    for (const e of block.entries) {
      placed.push(e.q, ...e.a);
      if (e.note) placed.push(e.note);
    }
  }
  expect(new Set(placed).size, "a key placed twice").toBe(placed.length);
  expect([...placed].sort()).toEqual(Object.keys(en.faq).sort());
  expect(Object.keys(en.faq.skipWhy).sort()).toEqual([...SKIPS].sort());
});

test("help/faq.txt matches the FAQ catalog", async () => {
  const fs = (await import(/* @vite-ignore */ FS_MODULE)) as Fs;
  const want = render();
  if (env("FAQ_HANDBOOK_UPDATE")) {
    fs.writeFileSync(GOLDEN, want);
    return;
  }
  let got = "";
  try {
    got = fs.readFileSync(GOLDEN, "utf8");
  } catch {
    // missing: the comparison below names the command
  }
  expect(got, `help/faq.txt is stale; run: ${UPDATE_COMMAND}`).toBe(want);
});
