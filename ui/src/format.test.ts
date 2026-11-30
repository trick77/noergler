import { describe, expect, it } from "vitest";
import {
  ago,
  byName,
  compact,
  duration,
  money,
  moneyTick,
  outcomeTitle,
  outcomeTone,
  outcomeWord,
  pollClock,
  prUrl,
  commitRange,
  runKindWord,
  teamStateLabel,
  teamStateTitle,
  teamTone,
} from "./format";

// Rows not being refreshed must not age on as if they were live.
describe("pollClock", () => {
  const p = { failed: false, asleep: false, updatedAt: 1000 };
  it("runs with the wall while the poll is fine", () => {
    expect(pollClock(p, 5000)).toBe(5000);
  });
  it("stops at the last reading while failing or asleep", () => {
    expect(pollClock({ ...p, failed: true }, 5000)).toBe(1000);
    expect(pollClock({ ...p, asleep: true }, 5000)).toBe(1000);
  });
  it("runs on before the first reading", () => {
    expect(pollClock({ ...p, failed: true, updatedAt: null }, 5000)).toBe(5000);
  });
});

describe("commitRange", () => {
  it("shortens both ends", () => {
    expect(
      commitRange({ from_commit: "9f8e7d6aaaa", to_commit: "3c41a0bbbbb" }),
    ).toBe("9f8e7d6 → 3c41a0b");
  });
  it("is the head alone without a base, nothing without a head", () => {
    expect(commitRange({ to_commit: "3c41a0bbbbb" })).toBe("3c41a0b");
    expect(commitRange({ from_commit: "9f8e7d6aaaa" })).toBeNull();
  });
});

describe("runKindWord", () => {
  it("names a mention, and anything else as automatic", () => {
    expect(runKindWord("mention")).toBe("mention");
    expect(runKindWord("auto")).toBe("auto");
    expect(runKindWord("something")).toBe("auto");
  });
});

// toFixed(2) printed every tick of a sub-cent axis as $0.00, on a chart of
// priced runs. The decimals follow the step, never fewer than two.
describe("moneyTick", () => {
  it("shows a sub-cent step", () => {
    const f = moneyTick([0, 0.002, 0.004]);
    expect([0, 0.002, 0.004].map(f)).toEqual(["$0.000", "$0.002", "$0.004"]);
  });
  it("prints every tick exactly, not just the step's magnitude", () => {
    expect(moneyTick([0, 0.0075, 0.015])(0.0075)).toBe("$0.0075");
  });
  it("keeps cents for a cent step and above", () => {
    expect(moneyTick([0, 0.5, 1])(0.5)).toBe("$0.50");
    expect(moneyTick([0, 0.01, 0.02])(0.02)).toBe("$0.02");
  });
});

describe("money", () => {
  // The whole reason cost travels as a string: an unpriced run is not a free
  // run, and rendering it as $0.00 invents a fact the gateway never gave.
  // A priced run that really did cost almost nothing still reads $0.00 --
  // the two stay apart because only one of them says "unpriced".
  it("says unpriced rather than zero", () => {
    expect(money(null)).toBe("unpriced");
    expect(money("0.000")).toBe("$0.00");
  });

  it("rounds to cents", () => {
    expect(money("0.218")).toBe("$0.22");
    expect(money("31.470")).toBe("$31.47");
    expect(money("0.004")).toBe("$0.00");
  });

  // Half-up on the third decimal, done on the digits. Number("0.005") is
  // 0.00499..., so a float round here would answer $0.00 for every one of
  // these -- and a 3-decimal string ending in 5 is the common case, not a
  // corner.
  it("rounds half up without going through a float", () => {
    expect(money("0.005")).toBe("$0.01");
    expect(money("1.005")).toBe("$1.01");
    expect(money("9.995")).toBe("$10.00");
    expect(money("0.015")).toBe("$0.02");
  });

  // More precision than the wire promises must not become garbage: the
  // third decimal has already settled the rounding.
  it("ignores digits past the third decimal", () => {
    expect(money("0.000000001")).toBe("$0.00");
    expect(money("0.0049999")).toBe("$0.00");
    expect(money("2")).toBe("$2.00");
    expect(money("2.1")).toBe("$2.10");
  });

  // The string came from the API. Showing it unchanged beats inventing a
  // number for it.
  it("passes a non-decimal through rather than mangling it", () => {
    expect(money("n/a")).toBe("$n/a");
  });
});

describe("prUrl", () => {
  // The browser URL, so no /rest/api/1.0: the Go client's prPath builds the
  // REST path for the same PR and is deliberately a different shape.
  it("builds the Bitbucket pull-request URL from a tag", () => {
    expect(prUrl("PAY/ledger#42", "https://bitbucket.example.com")).toBe(
      "https://bitbucket.example.com/projects/PAY/repos/ledger/pull-requests/42",
    );
  });

  // The tag is produced by string formatting on the server, not by a
  // parser, so this one must not assume it parses.
  it("gives up rather than guessing", () => {
    expect(prUrl("PAY/ledger#42", "")).toBeNull();
    expect(prUrl("not-a-tag", "https://b.example.com")).toBeNull();
    expect(prUrl("PAY/ledger#notanumber", "https://b.example.com")).toBeNull();
    expect(prUrl("", "https://b.example.com")).toBeNull();
  });

  it("escapes a repo slug that would break the path", () => {
    expect(prUrl("PAY/my repo#7", "https://b.example.com")).toBe(
      "https://b.example.com/projects/PAY/repos/my%20repo/pull-requests/7",
    );
  });
});

describe("byName", () => {
  it("sorts by display name, not by the slug underneath", () => {
    const teams = [
      { slug: "payments", name: "Zahlungen" },
      { slug: "mobile", name: "Mobile" },
      { slug: "alpha", name: "Ausgaben" },
    ];
    expect(byName(teams).map((t) => t.slug)).toEqual([
      "alpha",
      "mobile",
      "payments",
    ]);
  });

  // "Diecibärg" files under D, not after Z.
  it("folds case and accents", () => {
    const teams = [{ name: "Zulu" }, { name: "ärger" }, { name: "Alpha" }];
    expect(byName(teams).map((t) => t.name)).toEqual([
      "Alpha",
      "ärger",
      "Zulu",
    ]);
  });

  it("reads digits as numbers", () => {
    const teams = [{ name: "Squad 10" }, { name: "Squad 2" }];
    expect(byName(teams).map((t) => t.name)).toEqual(["Squad 2", "Squad 10"]);
  });

  // Two teams may display the same name; the slug keeps their order fixed
  // whatever order the server sent them in.
  it("breaks a name tie by slug", () => {
    const a = { slug: "pay-a", name: "Payments" };
    const b = { slug: "pay-b", name: "payments" };
    expect(byName([b, a]).map((t) => t.slug)).toEqual(["pay-a", "pay-b"]);
    expect(byName([a, b]).map((t) => t.slug)).toEqual(["pay-a", "pay-b"]);
  });

  // The array comes from the poller and is reused between renders.
  it("does not sort the caller's array in place", () => {
    const teams = [{ name: "Zulu" }, { name: "Alpha" }];
    byName(teams);
    expect(teams.map((t) => t.name)).toEqual(["Zulu", "Alpha"]);
  });
});

describe("duration", () => {
  it("scales the unit to the magnitude", () => {
    expect(duration(null)).toBe("—");
    expect(duration(250)).toBe("250ms");
    expect(duration(1500)).toBe("1.5s");
    expect(duration(72400)).toBe("1m 12s");
  });

  // Rounding the seconds remainder independently of the minutes printed
  // "1m 60s": the minutes floor to 1 while 59.5s rounds up to 60.
  it("never prints sixty seconds", () => {
    expect(duration(119500)).toBe("2m 0s");
    expect(duration(119999)).toBe("2m 0s");
    expect(duration(179500)).toBe("3m 0s");
    for (let ms = 60000; ms < 400000; ms += 137) {
      expect(duration(ms)).not.toMatch(/ 60s$/);
    }
  });

  // Under a minute but printing as one: the minute branch takes it.
  it("never prints 60.0s", () => {
    expect(duration(59940)).toBe("59.9s");
    expect(duration(59960)).toBe("1m 0s");
    for (let ms = 1000; ms < 60000; ms += 7) {
      expect(duration(ms)).not.toBe("60.0s");
    }
  });
});

describe("ago", () => {
  const now = new Date("2026-09-21T12:00:00Z").getTime();
  const at = (iso: string) => ago(iso, now);

  it("never renders a missing timestamp as a date", () => {
    expect(ago(null, now)).toBe("never");
    expect(at("not a date")).toBe("—");
  });

  it("coarsens as it goes back", () => {
    expect(at("2026-09-21T11:59:57Z")).toBe("just now");
    expect(at("2026-09-21T11:59:20Z")).toBe("40s ago");
    expect(at("2026-09-21T11:30:00Z")).toBe("30m ago");
    expect(at("2026-09-21T09:00:00Z")).toBe("3h ago");
    expect(at("2026-09-18T12:00:00Z")).toBe("3d ago");
  });

  // Clock skew between the pod and the browser must not produce "in 4s".
  it("clamps a future timestamp", () => {
    expect(at("2026-09-21T12:00:30Z")).toBe("just now");
  });
});

describe("outcomeTone", () => {
  // Three tones, not one per outcome: ok, a decision, and a fault. Every
  // unknown outcome a newer backend might add reads as a fault rather than
  // silently as success.
  it("maps every outcome to one of three tones", () => {
    expect(outcomeTone("ok")).toBe("ok");
    expect(outcomeTone("skipped")).toBe("skip");
    expect(outcomeTone("timed_out")).toBe("fail");
    expect(outcomeTone("unparseable")).toBe("fail");
    expect(outcomeTone("too_large")).toBe("fail");
    expect(outcomeTone("rate_limited")).toBe("fail");
    expect(outcomeTone("error")).toBe("fail");
    expect(outcomeTone("invented_later")).toBe("fail");
  });
});

describe("outcomeWord", () => {
  // A skip names its reason in one or two words, so the pill never needs a
  // long label beside it that wraps the cell.
  it("names a skip by its reason", () => {
    expect(outcomeWord("skipped", "ignored_author")).toBe("Ignored");
    expect(outcomeWord("skipped", "head_unchanged")).toBe("Unchanged");
    expect(outcomeWord("skipped", "pr_rate_limited")).toBe(
      "Ignored (too large)",
    );
    expect(outcomeWord("skipped", "not_auto_review_author")).toBe(
      "Not opted in",
    );
  });

  // A reason from a newer binary, or none at all, still reads as a skip.
  it("falls back to skipped for an unknown or missing reason", () => {
    expect(outcomeWord("skipped", "invented_later")).toBe("Skipped");
    expect(outcomeWord("skipped")).toBe("Skipped");
  });

  it("words every other outcome for a reader, not as its code", () => {
    expect(outcomeWord("ok")).toBe("OK");
    expect(outcomeWord("timed_out")).toBe("Timed out");
    expect(outcomeWord("rate_limited")).toBe("Model busy");
    // Written by a newer binary: its code, readable.
    expect(outcomeWord("invented_later")).toBe("Invented later");
  });

  // The pill shows a reader's word; the stored code an operator greps the
  // log and the database for stays on the tooltip.
  it("keeps a failure's stored code on the tooltip", () => {
    expect(outcomeTitle("too_large")).toBe("Code: too_large");
    // A team that never ran has no outcome: a dash, no tooltip, never blank.
    expect(outcomeWord("")).toBe("—");
    expect(outcomeTitle("")).toBeUndefined();
    expect(outcomeTone("")).toBe("none");
    expect(outcomeTitle("ok")).toBeUndefined();
    expect(outcomeTitle("skipped", "empty_diff")).toBe("Empty diff");
  });
});

describe("compact", () => {
  it("abbreviates", () => {
    expect(compact(950)).toBe("950");
    expect(compact(18_400_000)).toBe("18.4M");
    expect(compact(412_000)).toBe("412.0K");
  });

  it("picks the suffix after rounding", () => {
    expect(compact(999_949)).toBe("999.9K");
    expect(compact(999_960)).toBe("1.0M");
  });
});

describe("team state", () => {
  // The state this was added for: configured, started, owns nothing. Green
  // would claim it is working and red would claim it is broken; ochre is
  // "your move", because somebody has to claim a repository.
  it("gives a team with no repos its own tone", () => {
    expect(teamTone("ready")).toBe("ok");
    expect(teamTone("no_repos")).toBe("skip");
    expect(teamTone("disabled")).toBe("fail");
  });

  it("reads an unknown state as a fault rather than as success", () => {
    expect(teamTone("invented_later")).toBe("fail");
    expect(teamStateLabel("invented_later")).toBe("Invented later");
    // Its stored code stays on the tooltip; a known state needs none.
    expect(teamStateTitle("invented_later")).toBe("Code: invented_later");
    expect(teamStateTitle("ready")).toBeUndefined();
    // Empty is a broken contract, not "no value": red, like any unknown,
    // with a tooltip naming the empty value.
    expect(teamTone("")).toBe("fail");
    expect(teamStateTitle("")).toBe('Code: ""');
  });

  it("labels each state", () => {
    expect(teamStateLabel("ready")).toBe("Ready");
    expect(teamStateLabel("no_repos")).toBe("No repos");
    expect(teamStateLabel("disabled")).toBe("Disabled");
  });
});
