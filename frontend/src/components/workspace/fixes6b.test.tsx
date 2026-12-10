import { render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { api } from "@/lib/api";
import { scrollBehavior } from "@/lib/motion";
import { citation, doc, response } from "@/test/fixtures";

import { ToastProvider, useToast } from "../ui/Toasts";
import { AnswerBody } from "./AnswerBody";
import { DocumentPanel } from "./DocumentPanel";
import { EvidencePanel } from "./EvidencePanel";
import { HistoryMenu } from "./HistoryMenu";
import { AssistantMessage, UserMessage } from "./MessageItem";
import { Workspace } from "./Workspace";

function mockMedia(matches: (q: string) => boolean) {
  Object.defineProperty(window, "matchMedia", {
    configurable: true,
    writable: true,
    value: (query: string) => ({
      matches: matches(query),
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
afterEach(() => {
  vi.restoreAllMocks();
  // @ts-expect-error test cleanup
  delete window.matchMedia;
});

const cls = (el: Element | null) => el?.className ?? "";

describe("M1 long unbroken text", () => {
  it("wraps prose, list items, headings and user text but not code or tables", () => {
    const long = "https://example.com/" + "a".repeat(200);
    const { container } = render(
      <AnswerBody answer={`${long} [1]\n\n### ${long}\n- ${long}\n\n| A |\n|---|\n| ${long} |\n\n\`\`\`\n${long}\n\`\`\``} citations={[citation()]} onCite={() => {}} />,
    );
    expect(cls(container.querySelector("p"))).toContain("[overflow-wrap:anywhere]");
    expect(cls(container.querySelector("li"))).toContain("[overflow-wrap:anywhere]");
    expect(cls(screen.getByRole("heading"))).toContain("[overflow-wrap:anywhere]");
    expect(cls(container.querySelector("td"))).not.toContain("overflow-wrap");
    expect(cls(container.querySelector("pre"))).toContain("overflow-x-auto");
    expect(cls(container.querySelector("pre"))).not.toContain("overflow-wrap");
    render(<UserMessage text={long} />);
    expect(cls(screen.getByText(long, { selector: "div" }))).toContain("[overflow-wrap:anywhere]");
  });
});

describe("M2 touch targets", () => {
  const TAP = "pointer-coarse:min-h-11";
  it("enlarges text actions and citation pills on coarse pointers only", async () => {
    render(<AssistantMessage turn={{ id: "t", question: "q", scope: [], state: "done", response: response() }} active={false} onCite={() => {}} onRetry={() => {}} />);
    expect(cls(screen.getByRole("button", { name: "Inspect evidence" }))).toContain(TAP);
    expect(cls(screen.getByRole("button", { name: "View source 1" }))).toContain("pointer-coarse:min-h-8");
    render(<EvidencePanel response={response()} activeMarker={null} onShowInLibrary={() => {}} />);
    expect(cls(screen.getByRole("button", { name: "Show in library" }))).toContain(TAP);
    render(<DocumentPanel documents={[doc()]} loading={false} loadError={null} uploads={[]} selected={new Set([doc().id])} highlighted={null} onToggleSelect={() => {}} onClearSelection={() => {}} onUpload={() => {}} onDismissUpload={() => {}} onDelete={async () => {}} onRetryLoad={() => {}} />);
    expect(cls(screen.getByRole("button", { name: "Search all" }))).toContain(TAP);
    render(<HistoryMenu conversations={[]} currentId={null} onOpen={() => {}} onDelete={() => {}} onClear={() => {}} />);
    await userEvent.click(screen.getByRole("button", { name: "History" }));
    expect(cls(screen.getByRole("button", { name: "Clear history" }))).toContain(TAP);
    // Desktop sizing untouched: no unconditional min-height added.
    expect(cls(screen.getByRole("button", { name: "Clear history" }))).not.toMatch(/(^|\s)min-h-11/);
  });
});

describe("M3 and M4 library row", () => {
  it("hover-reveals delete only on hover-capable devices and outlines the highlighted row in forced colours", () => {
    const d = doc();
    render(<DocumentPanel documents={[d, doc({ id: "b".repeat(64), filename: "b.txt" })]} loading={false} loadError={null} uploads={[]} selected={new Set()} highlighted={d.id} onToggleSelect={() => {}} onClearSelection={() => {}} onUpload={() => {}} onDismissUpload={() => {}} onDelete={async () => {}} onRetryLoad={() => {}} />);
    const del = cls(screen.getByRole("button", { name: `Delete ${d.filename}` }));
    expect(del).toContain("[@media(hover:hover)]:lg:opacity-0");
    expect(del.split(/\s+/)).not.toContain("lg:opacity-0");
    const [hi, other] = screen.getAllByTestId("document-row");
    expect(cls(hi)).toContain("forced-colors:outline-[Highlight]");
    expect(cls(other)).not.toContain("forced-colors:outline");
  });
});

describe("M4 active answer and evidence card", () => {
  it("adds a forced-colours outline only to the selected items", () => {
    const turn = { id: "t", question: "q", scope: [], state: "done" as const, response: response() };
    const { container, rerender } = render(<AssistantMessage turn={turn} active onCite={() => {}} onRetry={() => {}} />);
    expect(cls(container.querySelector("[data-active]"))).toContain("forced-colors:outline-[Highlight]");
    rerender(<AssistantMessage turn={turn} active={false} onCite={() => {}} onRetry={() => {}} />);
    expect(container.innerHTML).not.toContain("forced-colors:outline");
    const r = response({ citations: [citation({ marker: 1 }), citation({ marker: 2 })] });
    render(<EvidencePanel response={r} activeMarker={2} onShowInLibrary={() => {}} />);
    const cards = screen.getAllByTestId("citation-card");
    expect(cls(cards[1])).toContain("forced-colors:outline-[Highlight]");
    expect(cls(cards[0])).not.toContain("forced-colors:outline");
  });
});

describe("L1 reduced-motion scrolling", () => {
  it("uses instant scrolling when reduced motion is requested", () => {
    mockMedia((q) => q.includes("prefers-reduced-motion"));
    expect(scrollBehavior()).toBe("auto");
    const spy = vi.spyOn(Element.prototype, "scrollIntoView");
    render(<EvidencePanel response={response()} activeMarker={1} onShowInLibrary={() => {}} />);
    expect(spy).toHaveBeenCalledWith({ behavior: "auto", block: "nearest" });
  });

  it("keeps smooth scrolling otherwise", () => {
    mockMedia(() => false);
    expect(scrollBehavior()).toBe("smooth");
  });
});

describe("L4 toast offset", () => {
  function Fire() {
    const notify = useToast();
    return <button onClick={() => notify({ tone: "success", title: "Saved" })}>fire</button>;
  }
  it("sits above the phone tab bar and near the bottom from 768px", async () => {
    render(
      <ToastProvider>
        <Fire />
      </ToastProvider>,
    );
    await userEvent.click(screen.getByRole("button", { name: "fire" }));
    const region = screen.getByText("Saved").closest("[aria-live]");
    expect(cls(region)).toContain("bottom-20");
    expect(cls(region)).toContain("md:bottom-6");
  });
});

describe("L2 and L5 in the workspace (tablet sheet)", () => {
  beforeEach(() => {
    window.localStorage.clear();
    mockMedia((q) => q.includes("min-width: 48rem"));
    vi.spyOn(api, "ready").mockResolvedValue({ status: "ready", checks: {}, provider_configured: true, pending_vector_cleanup: 0 } as never);
    vi.spyOn(api, "listDocuments").mockResolvedValue({ documents: [doc()] } as never);
    vi.spyOn(api, "chat").mockResolvedValue(response());
  });

  async function ask() {
    render(<Workspace />);
    await screen.findByText("Backend online");
    await userEvent.type(screen.getByLabelText("Your question"), "Question?");
    await userEvent.click(screen.getByRole("button", { name: "Send question" }));
    await screen.findByText(/Grounded in 1 source/);
  }
  const region = () => screen.getByTestId("evidence-region");
  const isOpen = () => /(^|\s)block(\s|$)/.test(region().className);

  it.each(["button", "escape", "scrim"])("returns focus to the opener after closing via %s", async (how) => {
    await ask();
    const opener = screen.getByRole("button", { name: "View source 1" });
    await userEvent.click(opener);
    await waitFor(() => expect(document.activeElement).toBe(screen.getByRole("button", { name: "Close evidence" })));
    if (how === "button") await userEvent.click(screen.getByRole("button", { name: "Close evidence" }));
    if (how === "escape") await userEvent.keyboard("{Escape}");
    if (how === "scrim") await userEvent.click(screen.getByTestId("evidence-scrim"));
    expect(isOpen()).toBe(false);
    await waitFor(() => expect(document.activeElement).toBe(screen.getByRole("button", { name: "View source 1" })));
  });

  it("falls back to the question box when the opener no longer exists", async () => {
    await ask();
    await userEvent.click(screen.getByRole("button", { name: "View source 1" }));
    await waitFor(() => expect(document.activeElement).toBe(screen.getByRole("button", { name: "Close evidence" })));
    await userEvent.click(screen.getByRole("button", { name: "New conversation" })); // removes the opener
    expect(screen.queryByRole("button", { name: "View source 1" })).toBeNull();
    // Still open (New conversation doesn't change tabs); close it now.
    await userEvent.click(screen.getByRole("button", { name: "Close evidence" }));
    await waitFor(() => expect(document.activeElement).toBe(screen.getByLabelText("Your question")));
  });

  it("one Escape closes only History (topmost); the next closes the sheet", async () => {
    await ask();
    await userEvent.click(screen.getByRole("button", { name: "View source 1" }));
    await userEvent.click(screen.getByRole("button", { name: /^History/ }));
    expect(screen.getByRole("region", { name: "Recent conversations" })).toBeTruthy();
    await userEvent.keyboard("{Escape}");
    expect(screen.queryByRole("region", { name: "Recent conversations" })).toBeNull();
    expect(isOpen()).toBe(true);
    expect(document.activeElement).toBe(screen.getByRole("button", { name: /^History/ })); // History focus restore kept
    await userEvent.keyboard("{Escape}");
    expect(isOpen()).toBe(false);
  });

  it("Escape inside a confirmation dialog closes neither History nor the sheet", async () => {
    await ask();
    await userEvent.click(screen.getByRole("button", { name: "View source 1" }));
    await userEvent.click(screen.getByRole("button", { name: /^History/ }));
    await userEvent.click(within(screen.getByRole("region", { name: "Recent conversations" })).getByRole("button", { name: "Clear history" }));
    expect(screen.getByRole("dialog")).toBeTruthy();
    await userEvent.keyboard("{Escape}");
    expect(screen.getByRole("region", { name: "Recent conversations" })).toBeTruthy();
    expect(isOpen()).toBe(true);
  });
});
