import { render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { api } from "@/lib/api";
import { doc, response } from "@/test/fixtures";

import { Workspace } from "./Workspace";

// jsdom applies no CSS, so layout is checked through state and classes; viewport-specific
// behaviour (tablet sheet) is exercised by stubbing matchMedia.
function setViewport(matchesSheet: boolean) {
  Object.defineProperty(window, "matchMedia", {
    configurable: true,
    writable: true,
    value: (query: string) => ({
      matches: matchesSheet,
      media: query,
      onchange: null,
      addEventListener: () => {},
      removeEventListener: () => {},
      addListener: () => {},
      removeListener: () => {},
      dispatchEvent: () => false,
    }),
  });
}

beforeEach(() => {
  window.localStorage.clear();
  vi.spyOn(api, "ready").mockResolvedValue({
    status: "ready",
    checks: {},
    provider_configured: true,
    pending_vector_cleanup: 0,
  } as never);
  vi.spyOn(api, "listDocuments").mockResolvedValue({ documents: [doc()] } as never);
  vi.spyOn(api, "chat").mockResolvedValue(response());
});
afterEach(() => {
  vi.restoreAllMocks();
  // @ts-expect-error test cleanup
  delete window.matchMedia;
});

async function renderAndAsk() {
  render(<Workspace />);
  await screen.findByText("Backend online");
  await userEvent.type(screen.getByLabelText("Your question"), "How long is the crossing?");
  await userEvent.click(screen.getByRole("button", { name: "Send question" }));
  await screen.findByText(/Grounded in 1 source/);
}

describe("workspace shell", () => {
  it("shows real health and document counts in the header", async () => {
    render(<Workspace />);
    expect(await screen.findByText("Backend online")).toBeTruthy();
    expect(await screen.findByText("Library: 1 document, 1 ready")).toBeTruthy();
  });

  it("keeps the mobile tab navigation and its current-page state", async () => {
    setViewport(false);
    render(<Workspace />);
    const nav = screen.getByRole("navigation", { name: "Workspace sections" });
    const chat = within(nav).getByRole("button", { name: "Chat" });
    expect(chat.getAttribute("aria-current")).toBe("page");
    await userEvent.click(within(nav).getByRole("button", { name: "Library" }));
    expect(within(nav).getByRole("button", { name: "Library" }).getAttribute("aria-current")).toBe("page");
    expect(chat.getAttribute("aria-current")).toBeNull();
  });

  it("opens the evidence sheet from a citation and closes it with the button", async () => {
    setViewport(true);
    await renderAndAsk();
    const region = screen.getByTestId("evidence-region");
    expect(region.className).toMatch(/(^|\s)hidden(\s|$)/);
    await userEvent.click(screen.getByRole("button", { name: "View source 1" }));
    expect(region.className).toMatch(/(^|\s)block(\s|$)/);
    expect(screen.getByTestId("evidence-scrim")).toBeTruthy();
    const close = screen.getByRole("button", { name: "Close evidence" });
    await waitFor(() => expect(document.activeElement).toBe(close)); // focus moves into the sheet
    expect(within(region).getAllByTestId("citation-card")).toHaveLength(1); // same EvidencePanel
    await userEvent.click(close);
    expect(region.className).toMatch(/(^|\s)hidden(\s|$)/);
    expect(screen.queryByTestId("evidence-scrim")).toBeNull();
  });

  it("closes the evidence sheet with Escape and with the scrim", async () => {
    setViewport(true);
    await renderAndAsk();
    const region = screen.getByTestId("evidence-region");
    await userEvent.click(screen.getByRole("button", { name: "View source 1" }));
    await userEvent.keyboard("{Escape}");
    expect(region.className).toMatch(/(^|\s)hidden(\s|$)/);
    await userEvent.click(screen.getByRole("button", { name: "Inspect evidence" }));
    expect(region.className).toMatch(/(^|\s)block(\s|$)/);
    await userEvent.click(screen.getByTestId("evidence-scrim"));
    expect(region.className).toMatch(/(^|\s)hidden(\s|$)/);
  });

  it("ignores Escape outside the tablet range (phone evidence tab stays open)", async () => {
    setViewport(false);
    await renderAndAsk();
    await userEvent.click(screen.getByRole("button", { name: "View source 1" }));
    const region = screen.getByTestId("evidence-region");
    await userEvent.keyboard("{Escape}");
    expect(region.className).toMatch(/(^|\s)block(\s|$)/);
  });
});
