import { fireEvent, render, screen } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import { Tile } from "./ui";

// The test DOM has no popover: its events are sent by hand, as the browser
// sends them.
function toggle(box: HTMLElement, newState: "open" | "closed") {
  for (const type of ["beforetoggle", "toggle"])
    fireEvent(box, Object.assign(new Event(type), { newState }));
}

function tile(at: { left: number; top: number; bottom: number }) {
  render(<Tile label="Extra" info="What it counts" value="9" />);
  const button = screen.getByRole("button", { name: "About Extra" });
  button.getBoundingClientRect = () => at as DOMRect;
  const box = document.getElementById(button.getAttribute("popovertarget")!)!;
  const hide = vi.fn<() => void>();
  box.hidePopover = hide;
  return { box, hide };
}

describe("a tile's (i)", () => {
  it("opens under the button", () => {
    const { box } = tile({ left: 100, top: 85, bottom: 100 });
    toggle(box, "open");
    expect(box.style.left).toBe("100px");
    expect(box.style.top).toBe("106px");
    expect(box.style.bottom).toBe("auto");
    expect(box.style.maxHeight).toBe(`${window.innerHeight - 114}px`);
  });

  it("stays inside the window at its right and lower edge", () => {
    const { innerWidth, innerHeight } = window;
    const { box } = tile({
      left: innerWidth - 20,
      top: innerHeight - 35,
      bottom: innerHeight - 20,
    });
    toggle(box, "open");
    expect(box.style.left).toBe(`${innerWidth - 288 - 8}px`);
    expect(box.style.top).toBe("auto");
    expect(box.style.bottom).toBe("41px");
    expect(box.style.maxHeight).toBe(`${innerHeight - 49}px`);
  });

  it("closes when the page moves, and listens only while open", () => {
    const { box, hide } = tile({ left: 100, top: 85, bottom: 100 });
    fireEvent.scroll(window);
    expect(hide).not.toHaveBeenCalled();
    toggle(box, "open");
    // Its own text, longer than the room it has.
    fireEvent.scroll(box);
    expect(hide).not.toHaveBeenCalled();
    fireEvent.scroll(window);
    fireEvent(window, new Event("resize"));
    expect(hide).toHaveBeenCalledTimes(2);
    toggle(box, "closed");
    fireEvent.scroll(window);
    expect(hide).toHaveBeenCalledTimes(2);
  });
});
