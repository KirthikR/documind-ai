import { render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";

import { api } from "@/lib/api";
import { doc } from "@/test/fixtures";

import { ChatPanel } from "./ChatPanel";
import { Workspace } from "./Workspace";

function mockWidth(px: number) {
  Object.defineProperty(window, "matchMedia", {
    configurable: true,
    writable: true,
    value: (query: string) => {
      // Evaluate a comma-separated list of (min/max-width in rem) clauses.
      const matches = query.split(",").some((part) => {
        const max = /max-width:\s*([\d.]+)rem/.exec(part);
        const min = /min-width:\s*([\d.]+)rem/.exec(part);
        return (!max || px <= Number(max[1]) * 16) && (!min || px >= Number(min[1]) * 16);
      });
      return { matches, media: query, onchange: null, addEventListener: () => {}, removeEventListener: () => {}, addListener: () => {}, removeListener: () => {}, dispatchEvent: () => false };
    },
  });
}
afterEach(() => {
  vi.restoreAllMocks();
  // @ts-expect-error test cleanup
  delete window.matchMedia;
});

const props = { turns: [], pending: false, scopeCount: 0, activeTurnId: null, onSend: () => {}, onRetry: () => {}, onCite: () => {}, onNewChat: () => {} };
const box = () => screen.getByLabelText("Your question") as HTMLTextAreaElement;

describe("composer placeholder on narrow phones", () => {
  it("uses short placeholders at 375px", () => {
    mockWidth(375);
    const { rerender } = render(<ChatPanel {...props} readyDocuments={[doc()]} />);
    expect(box().placeholder).toBe("Ask a question…");
    rerender(<ChatPanel {...props} readyDocuments={[]} />);
    expect(box().placeholder).toBe("Upload a document first");
  });

  it("uses the short placeholder in the compact desktop range (1024px)", () => {
    mockWidth(1024);
    render(<ChatPanel {...props} readyDocuments={[doc()]} />);
    expect(box().placeholder).toBe("Ask a question…");
  });

  it.each([430, 768, 900, 1100, 1280])("keeps the full placeholder at %ipx", (px) => {
    mockWidth(px);
    render(<ChatPanel {...props} readyDocuments={[doc()]} />);
    expect(box().placeholder).toBe("Ask a question about your documents…");
  });

  it("keeps the full placeholders on wider screens", () => {
    mockWidth(1440);
    const { rerender } = render(<ChatPanel {...props} readyDocuments={[doc()]} />);
    expect(box().placeholder).toBe("Ask a question about your documents…");
    rerender(<ChatPanel {...props} readyDocuments={[]} />);
    expect(box().placeholder).toBe("Upload a document to start asking questions");
  });
});

describe("tablet evidence sheet surface", () => {
  it("is near-opaque and frosted only in the tablet range", async () => {
    vi.spyOn(api, "ready").mockResolvedValue({ status: "ready", checks: {}, provider_configured: true, pending_vector_cleanup: 0 } as never);
    vi.spyOn(api, "listDocuments").mockResolvedValue({ documents: [doc()] } as never);
    window.localStorage.clear();
    render(<Workspace />);
    await screen.findByText("Backend online");
    const c = screen.getByTestId("evidence-region").className;
    expect(c).toContain("md:max-lg:bg-white/96");
    expect(c).toContain("md:max-lg:backdrop-blur-xl");
    expect(c).toContain("glass-panel"); // desktop column keeps the panel material
    expect(c).toContain("md:top-20");
  });
});
