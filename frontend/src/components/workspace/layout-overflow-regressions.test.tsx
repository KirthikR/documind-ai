import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, describe, expect, it, vi } from "vitest";

import { api } from "@/lib/api";
import { citation, doc, response } from "@/test/fixtures";

import { PanelHeader } from "../ui/layout";
import { ToastProvider, useToast } from "../ui/Toasts";
import { ChatPanel } from "./ChatPanel";
import { EvidencePanel } from "./EvidencePanel";
import { Workspace } from "./Workspace";

const cls = (el: Element | null | undefined) => el?.className ?? "";
afterEach(() => vi.restoreAllMocks());

describe("F1 composer focus", () => {
  it("uses a real focus-within outline (also in forced colours), not only a shadow", () => {
    render(
      <ChatPanel turns={[]} pending={false} readyDocuments={[doc()]} scopeCount={0} activeTurnId={null} onSend={() => {}} onRetry={() => {}} onCite={() => {}} onNewChat={() => {}} />,
    );
    const composer = screen.getByLabelText("Your question").closest("div");
    const c = cls(composer);
    expect(c).toContain("focus-within:outline-2");
    expect(c).toContain("focus-within:outline-ice-600");
    expect(c).toContain("forced-colors:focus-within:outline-[Highlight]");
    expect(c).not.toContain("focus-within:shadow-[");
  });
});

describe("V1 panel header wrapping", () => {
  it("lets actions wrap to a second line instead of overlapping the title", () => {
    render(<PanelHeader id="h" title="Ask your documents" subtitle="Searching all" actions={<button>History</button>} />);
    const header = screen.getByRole("heading", { name: "Ask your documents" }).closest("header");
    expect(cls(header)).toContain("flex-wrap");
    expect(cls(screen.getByRole("heading").parentElement)).toContain("flex-1");
    expect(cls(screen.getByRole("button", { name: "History" }).parentElement)).toContain("ml-auto");
  });
});

describe("V2 evidence excerpt wrapping", () => {
  it("wraps long tokens in the excerpt and keeps the text and markers", () => {
    const long = "https://example.com/" + "x".repeat(200);
    render(<EvidencePanel response={response({ citations: [citation({ snippet: long, snippet_offset: 5, char_end: 900 })] })} activeMarker={null} onShowInLibrary={() => {}} />);
    const quote = screen.getByRole("blockquote");
    expect(cls(quote)).toContain("[overflow-wrap:anywhere]");
    expect(quote.textContent).toBe(`… ${long} …`);
  });
});

describe("V3 toast wrapping", () => {
  function Fire() {
    const notify = useToast();
    return <button onClick={() => notify({ tone: "error", title: "File too large", detail: "x".repeat(120) + ".txt: The limit is 10 MB." })}>fire</button>;
  }
  it("wraps long details and keeps dismissal", async () => {
    render(
      <ToastProvider>
        <Fire />
      </ToastProvider>,
    );
    await userEvent.click(screen.getByRole("button", { name: "fire" }));
    const alert = screen.getByRole("alert");
    expect(cls(screen.getByText("File too large").parentElement)).toContain("[overflow-wrap:anywhere]");
    await userEvent.click(screen.getByRole("button", { name: "Dismiss notification" }));
    expect(alert.isConnected).toBe(false);
  });
});

describe("V4 tablet sheet position", () => {
  it("starts below the app header at tablet widths and is static on desktop", async () => {
    vi.spyOn(api, "ready").mockResolvedValue({ status: "ready", checks: {}, provider_configured: true, pending_vector_cleanup: 0 } as never);
    vi.spyOn(api, "listDocuments").mockResolvedValue({ documents: [doc()] } as never);
    window.localStorage.clear();
    render(<Workspace />);
    await screen.findByText("Backend online");
    const c = cls(screen.getByTestId("evidence-region"));
    expect(c).toContain("md:top-20");
    expect(c).toContain("md:bottom-3");
    expect(c).not.toContain("md:inset-y-3");
    expect(c).toContain("lg:static");
  });
});
