import { render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";

import { ApiError } from "@/lib/api";
import type { Turn } from "@/lib/conversation";
import { citation, doc, response } from "@/test/fixtures";

import { ChatPanel } from "./ChatPanel";
import { DocumentPanel } from "./DocumentPanel";
import { EvidencePanel } from "./EvidencePanel";
import { AssistantMessage } from "./MessageItem";

const done = (overrides = {}): Turn => ({
  id: "t1",
  question: "How long is the crossing?",
  scope: [],
  state: "done",
  response: response(overrides),
});

describe("AssistantMessage statuses", () => {
  it("renders answered text with clickable server citations", async () => {
    const onCite = vi.fn();
    render(<AssistantMessage turn={done()} active={false} onCite={onCite} onRetry={() => {}} />);
    expect(screen.getByText(/Grounded in 1 source/)).toBeTruthy();
    await userEvent.click(screen.getByRole("button", { name: "View source 1" }));
    expect(onCite).toHaveBeenCalledWith(1);
  });

  it("explains not_found without showing an answer", () => {
    render(
      <AssistantMessage
        turn={done({ status: "not_found", answer: null, citations: [] })}
        active={false}
        onCite={() => {}}
        onRetry={() => {}}
      />,
    );
    expect(screen.getByText("Not found in your documents")).toBeTruthy();
    expect(screen.queryByText(/Grounded in/)).toBeNull();
  });

  it("withholds ungrounded answers", () => {
    render(
      <AssistantMessage
        turn={done({ status: "ungrounded", answer: null, citations: [] })}
        active={false}
        onCite={() => {}}
        onRetry={() => {}}
      />,
    );
    expect(screen.getByText("Answer withheld")).toBeTruthy();
  });

  it("guides the user when there are no documents", () => {
    render(
      <AssistantMessage
        turn={done({ status: "no_documents", answer: null, citations: [] })}
        active={false}
        onCite={() => {}}
        onRetry={() => {}}
      />,
    );
    expect(screen.getByText("No documents to search")).toBeTruthy();
  });

  it("offers retry only for retryable errors", async () => {
    const onRetry = vi.fn();
    const turn = (error: unknown): Turn => ({ id: "e", question: "q", scope: [], state: "error", error });
    const { rerender } = render(
      <AssistantMessage turn={turn(new ApiError(502, "chat_unavailable", "x"))} active={false} onCite={() => {}} onRetry={onRetry} />,
    );
    await userEvent.click(screen.getByRole("button", { name: /Retry/ }));
    expect(onRetry).toHaveBeenCalled();
    rerender(
      <AssistantMessage turn={turn(new ApiError(502, "chat_quota_exhausted", "x"))} active={false} onCite={() => {}} onRetry={onRetry} />,
    );
    expect(screen.getByText("Daily AI quota reached")).toBeTruthy();
    expect(screen.queryByRole("button", { name: /Retry/ })).toBeNull();
  });
});

describe("EvidencePanel", () => {
  it("shows page numbers for PDFs and explains TXT sources", () => {
    render(
      <EvidencePanel
        response={response({
          citations: [
            citation({ marker: 1, filename: "handbook.pdf", page: 3 }),
            citation({ marker: 2, filename: "notes.txt", page: null }),
          ],
        })}
        activeMarker={2}
        onShowInLibrary={() => {}}
      />,
    );
    const cards = screen.getAllByTestId("citation-card");
    expect(within(cards[0]).getByText(/Page 3/)).toBeTruthy();
    expect(within(cards[1]).getByText(/Text file \(no page numbers\)/)).toBeTruthy();
    expect(within(cards[1]).getByText(/35 minutes/)).toBeTruthy();
  });

  it("shows an empty state without an answered response", () => {
    render(<EvidencePanel response={null} activeMarker={null} onShowInLibrary={() => {}} />);
    expect(screen.getByText("No answer selected")).toBeTruthy();
  });
});

const panelProps = {
  loading: false,
  loadError: null,
  uploads: [],
  selected: new Set<string>(),
  highlighted: null,
  onToggleSelect: () => {},
  onClearSelection: () => {},
  onUpload: () => {},
  onDismissUpload: () => {},
  onDelete: async () => {},
  onRetryLoad: () => {},
};

describe("DocumentPanel", () => {
  it("lists documents with status and metadata", () => {
    render(<DocumentPanel {...panelProps} documents={[doc(), doc({ id: "b".repeat(64), filename: "x.pdf", content_type: "application/pdf", page_count: 8, status: "failed", error_message: "The file could not be read" })]} />);
    const rows = screen.getAllByTestId("document-row");
    expect(within(rows[0]).getByText("Ready")).toBeTruthy();
    expect(within(rows[1]).getByText("Failed")).toBeTruthy();
    expect(within(rows[1]).getByText("8 pages", { exact: false })).toBeTruthy();
    expect(within(rows[1]).getByText("The file could not be read")).toBeTruthy();
  });

  it("passes chosen files to onUpload", async () => {
    const onUpload = vi.fn();
    render(<DocumentPanel {...panelProps} documents={[]} onUpload={onUpload} />);
    const file = new File(["hello"], "a.txt", { type: "text/plain" });
    await userEvent.upload(screen.getByTestId("file-input"), file);
    expect(onUpload).toHaveBeenCalledWith([file]);
  });

  it("asks for confirmation before deleting", async () => {
    const onDelete = vi.fn(async () => {});
    render(<DocumentPanel {...panelProps} documents={[doc()]} onDelete={onDelete} />);
    await userEvent.click(screen.getByRole("button", { name: "Delete ferry_facts.txt" }));
    expect(onDelete).not.toHaveBeenCalled();
    await userEvent.click(screen.getByRole("button", { name: "Delete" }));
    expect(onDelete).toHaveBeenCalledWith(expect.objectContaining({ filename: "ferry_facts.txt" }));
  });

  it("shows an empty state", () => {
    render(<DocumentPanel {...panelProps} documents={[]} />);
    expect(screen.getByText("No documents yet")).toBeTruthy();
  });
});

describe("ChatPanel", () => {
  const base = {
    turns: [] as Turn[],
    pending: false,
    scopeCount: 0,
    activeTurnId: null,
    onRetry: () => {},
    onCite: () => {},
    onNewChat: () => {},
  };

  it("disables asking until a document is ready", () => {
    render(<ChatPanel {...base} readyDocuments={[]} onSend={() => {}} />);
    expect((screen.getByLabelText("Your question") as HTMLTextAreaElement).disabled).toBe(true);
    expect(screen.getByText("Add a document to get started")).toBeTruthy();
  });

  it("sends with Enter and offers document-based suggestions", async () => {
    const onSend = vi.fn();
    render(<ChatPanel {...base} readyDocuments={[doc()]} onSend={onSend} />);
    await userEvent.type(screen.getByLabelText("Your question"), "How long is the crossing?{Enter}");
    expect(onSend).toHaveBeenCalledWith("How long is the crossing?");
    await userEvent.click(screen.getByRole("button", { name: /key facts in ferry facts/ }));
    expect(onSend).toHaveBeenLastCalledWith("What are the key facts in ferry facts?");
  });
});
