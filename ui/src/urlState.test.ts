import { afterEach, describe, expect, it } from "vitest";
import { hashValue, writeHash, writeParam } from "./urlState";

const at = () =>
  window.location.pathname + window.location.search + window.location.hash;

afterEach(() => {
  window.history.replaceState({}, "", "/");
});

describe("writeParam", () => {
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
});
