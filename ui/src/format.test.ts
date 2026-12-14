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
});

describe("commitRange", () => {
  it("shortens both ends", () => {
    expect(
      commitRange({ from_commit: "9f8e7d6aaaa", to_commit: "3c41a0bbbbb" }),
    ).toBe("9f8e7d6 → 3c41a0b");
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
  it("keeps cents for a cent step and above", () => {
    expect(moneyTick([0, 0.5, 1])(0.5)).toBe("$0.50");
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
  });

  // A running security scan is a live item too; its tag names no PR.
  it("links no scan tag and no id that is not a positive integer", () => {
    const base = "https://b.example.com";
    expect(prUrl("PLAT/svc#scan", base)).toBeNull();
    expect(prUrl("platform#scan", base)).toBeNull();
    expect(prUrl("PLAT/svc#0", base)).toBeNull();
    expect(prUrl("PLAT/svc#-3", base)).toBeNull();
    expect(prUrl("PLAT/svc#1.5", base)).toBeNull();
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
    expect(duration(59960)).toBe("1m 0s");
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
});

describe("outcomeTone", () => {
  // Three tones, not one per outcome: ok, a decision, and a fault. Every
  // unknown outcome a newer backend might add reads as a fault rather than
  // silently as success.
  it("maps every outcome to one of three tones", () => {
    expect(outcomeTone("ok")).toBe("ok");
    expect(outcomeTone("skipped")).toBe("skip");
    expect(outcomeTone("timed_out")).toBe("fail");
    expect(outcomeTone("invented_later")).toBe("fail");
  });
});

describe("outcomeWord", () => {
  // A skip names its reason in one or two words, so the pill never needs a
  // long label beside it that wraps the cell.
  it("names a skip by its reason", () => {
    expect(outcomeWord("skipped", "ignored_author")).toBe("Ignored");
    // A reason from a newer binary still reads as a skip.
    expect(outcomeWord("skipped", "invented_later")).toBe("Skipped");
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
});
