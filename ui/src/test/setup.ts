import "@testing-library/jest-dom/vitest";
import { cleanup, configure } from "@testing-library/react";
import { afterEach } from "vitest";
import i18n from "../i18n";

// A hang guard for findBy and waitFor: a loaded machine must not turn a slow
// render red.
configure({ asyncUtilTimeout: 30_000 });

// The language switch keeps its choice in localStorage and switches the one
// i18n instance: a test that clicks it must not hand the next test a German
// page. Unmount first: afterEach hooks run in reverse order, so this one runs
// before Testing Library's own cleanup, and the switch would re-render a page
// that is still mounted.
afterEach(async () => {
  cleanup();
  localStorage.clear();
  await i18n.changeLanguage("en");
});
