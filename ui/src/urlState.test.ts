import { afterEach, describe, expect, it } from "vitest";
import { hashValue, readParam, writeHash, writeParam } from "./urlState";

const at = () =>
  window.location.pathname + window.location.search + window.location.hash;

afterEach(() => {
  window.history.replaceState({}, "", "/");
});

describe("writeParam", () => {
  it("sets a value and drops the default, leaving other parameters", () => {
    window.history.replaceState({}, "", "/metrics?x=1");
    writeParam("days", "90", "30");
    expect(at()).toBe("/metrics?x=1&days=90");
    writeParam("days", "30", "30");
    expect(at()).toBe("/metrics?x=1");
  });

  it("keeps the hash", () => {
    window.history.replaceState({}, "", "/prs/abc#files");
    writeParam("q", "a b", "");
    expect(at()).toBe("/prs/abc?q=a%20b#files");
    expect(readParam("q")).toBe("a b");
    writeParam("q", "", "");
    expect(at()).toBe("/prs/abc#files");
  });

  it("moves to the path it is given", () => {
    window.history.replaceState({}, "", "/teams/payments?q=mob");
    writeParam("q", "pay", "", "/teams");
    expect(at()).toBe("/teams?q=pay");
  });
});

describe("writeHash", () => {
  it("keeps the query, both setting and clearing the hash", () => {
    window.history.replaceState({}, "", "/prs/abc?days=7");
    writeHash("files", "findings");
    expect(at()).toBe("/prs/abc?days=7#files");
    expect(hashValue(["findings", "files"], "findings")).toBe("files");
    writeHash("findings", "findings");
    expect(at()).toBe("/prs/abc?days=7");
  });

  it("reads an unknown hash as the default", () => {
    window.history.replaceState({}, "", "/prs/abc#nope");
    expect(hashValue(["findings", "files"], "findings")).toBe("findings");
  });
});
