import { render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, describe, expect, it, vi } from "vitest";

import { api } from "@/lib/api";
import { citation, doc, response } from "@/test/fixtures";

import { EvidencePanel } from "./EvidencePanel";
import { Workspace } from "./Workspace";

const A = "a".repeat(64);
const B = "b".repeat(64);
const two = response({
  answer: "Crossing takes 35 minutes [1]. Ferries run hourly [2].",
  citations: [
    citation({ marker: 1, document_id: A, filename: "ferry_facts.txt", page: null, chunk_index: 0, char_start: 0, char_end: 413, snippet: "The ferry crosses in 35 minutes.", snippet_offset: 0, distance: 0.1234 }),
    citation({ marker: 2, document_id: B, filename: "timetable.pdf", page: 3, chunk_index: 4, char_start: 10, char_end: 900, snippet: "Ferries leave every hour.", snippet_offset: 120, distance: 0.2 }),
  ],
});

describe("EvidencePanel presentation", () => {
  it("shows source metadata, distance and the excerpt exactly as provided", () => {
    render(<EvidencePanel response={two} activeMarker={null} onShowInLibrary={() => {}} />);
    expect(screen.getByRole("heading", { level: 2, name: "Evidence" })).toBeTruthy();
    expect(screen.getByText("2 cited sources for the selected answer")).toBeTruthy();
    const [first, second] = screen.getAllByTestId("citation-card");
    expect(within(first).getByText("ferry_facts.txt")).toBeTruthy();
    expect(within(first).getByText(/Text file \(no page numbers\) · passage 1 · characters 0–413/)).toBeTruthy();
    expect(within(first).getByText("distance 0.123")).toBeTruthy();
    expect(within(second).getByText(/Page 3 · passage 5 · characters 10–900/)).toBeTruthy();
    // Excerpt text is shown verbatim; ellipses only mark that it is part of a longer passage.
    expect(within(first).getByRole("blockquote").textContent).toBe("The ferry crosses in 35 minutes. …");
    expect(within(second).getByRole("blockquote").textContent).toBe("… Ferries leave every hour. …");
    expect(first.querySelector("mark")).toBeNull(); // no fabricated highlighting
  });

  it("marks only the selected citation as current", () => {
    const { rerender } = render(<EvidencePanel response={two} activeMarker={2} onShowInLibrary={() => {}} />);
    let cards = screen.getAllByTestId("citation-card");
    expect(cards[0].getAttribute("aria-current")).toBeNull();
    expect(cards[1].getAttribute("aria-current")).toBe("true");
    rerender(<EvidencePanel response={two} activeMarker={null} onShowInLibrary={() => {}} />);
    cards = screen.getAllByTestId("citation-card");
    expect(cards.every((c) => c.getAttribute("aria-current") === null)).toBe(true);
  });

  it("shows the empty state for no answer and for non-answered statuses", () => {
    const { rerender } = render(<EvidencePanel response={null} activeMarker={null} onShowInLibrary={() => {}} />);
    expect(screen.getByText("No answer selected")).toBeTruthy();
    expect(screen.getByText("Sources behind an answer")).toBeTruthy();
    rerender(<EvidencePanel response={response({ status: "not_found", citations: two.citations })} activeMarker={null} onShowInLibrary={() => {}} />);
    expect(screen.queryAllByTestId("citation-card")).toHaveLength(0);
  });

  it("marks removed documents and keeps Show in library for the rest (keyboard too)", async () => {
    const onShow = vi.fn();
    render(<EvidencePanel response={two} activeMarker={null} availableDocumentIds={new Set([B])} onShowInLibrary={onShow} />);
    const [first, second] = screen.getAllByTestId("citation-card");
    expect(within(first).getByText("No longer in your library")).toBeTruthy();
    expect(within(first).queryByRole("button", { name: "Show in library" })).toBeNull();
    const show = within(second).getByRole("button", { name: "Show in library" });
    show.focus();
    await userEvent.keyboard("{Enter}");
    expect(onShow).toHaveBeenCalledWith(B);
  });

  it("does not mark documents removed while the library is still loading", () => {
    render(<EvidencePanel response={two} activeMarker={null} availableDocumentIds={undefined} onShowInLibrary={() => {}} />);
    expect(screen.getAllByRole("button", { name: "Show in library" })).toHaveLength(2);
  });
});

describe("citation → evidence → library navigation", () => {
  afterEach(() => vi.restoreAllMocks());

  it("selects the clicked citation's card, and Show in library highlights the document", async () => {
    vi.spyOn(api, "ready").mockResolvedValue({ status: "ready", checks: {}, provider_configured: true, pending_vector_cleanup: 0 } as never);
    vi.spyOn(api, "listDocuments").mockResolvedValue({ documents: [doc({ id: A }), doc({ id: B, filename: "timetable.pdf", content_type: "application/pdf" })] } as never);
    vi.spyOn(api, "chat").mockResolvedValue(two);
    window.localStorage.clear();
    render(<Workspace />);
    await screen.findByText("Backend online");
    await screen.findByText("Library: 2 documents, 2 ready");
    await userEvent.type(screen.getByLabelText("Your question"), "When do ferries run?");
    await userEvent.click(screen.getByRole("button", { name: "Send question" }));
    await screen.findByText(/Grounded in 2 sources/);

    await userEvent.click(screen.getByRole("button", { name: "View source 2" }));
    const cards = screen.getAllByTestId("citation-card");
    expect(cards[1].getAttribute("aria-current")).toBe("true");
    expect(cards[0].getAttribute("aria-current")).toBeNull();

    await userEvent.click(within(cards[1]).getByRole("button", { name: "Show in library" }));
    const rows = screen.getAllByTestId("document-row");
    const target = rows.find((r) => r.textContent?.includes("timetable"))!;
    expect(target.className).toContain("ring-ice-600/40"); // highlighted row
    const nav = screen.getByRole("navigation", { name: "Workspace sections" });
    expect(within(nav).getByRole("button", { name: "Library" }).getAttribute("aria-current")).toBe("page");
  });
});
