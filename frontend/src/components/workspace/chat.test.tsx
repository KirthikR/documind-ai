import { render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";

import { ApiError } from "@/lib/api";
import type { Turn } from "@/lib/conversation";
import type { Conversation } from "@/lib/history";
import { citation, doc, response } from "@/test/fixtures";

import { AnswerBody } from "./AnswerBody";
import { ChatPanel } from "./ChatPanel";
import { HistoryMenu } from "./HistoryMenu";
import { AssistantMessage } from "./MessageItem";

const done = (overrides = {}): Turn => ({ id: "t1", question: "q", scope: [], state: "done", response: response(overrides) });

describe("Markdown presentation", () => {
  it("renders headings, lists, tables and code with citation pills in place", async () => {
    const onCite = vi.fn();
    const { container } = render(
      <AnswerBody
        answer={"Direct answer [1].\n\n### Details\n1. First [2]\n2. Second\n\n| A | B |\n|---|---|\n| x | `y` [1] |"}
        citations={[citation({ marker: 1 }), citation({ marker: 2 })]}
        onCite={onCite}
      />,
    );
    expect(screen.getByRole("heading", { name: "Details" }).getAttribute("aria-level")).toBe("5");
    expect(container.querySelector("ol")?.children).toHaveLength(2);
    expect(container.querySelector("th")?.getAttribute("scope")).toBe("col");
    expect(container.querySelector("code")?.textContent).toBe("y");
    const pills = screen.getAllByRole("button", { name: /^View source \d$/ });
    expect(pills).toHaveLength(3);
    await userEvent.click(within(container.querySelector("ol")!).getByRole("button", { name: "View source 2" }));
    expect(onCite).toHaveBeenCalledWith(2);
  });
});

describe("status notices", () => {
  it.each([
    ["not_found", "Not found in your documents"],
    ["ungrounded", "Answer withheld"],
    ["no_documents", "No documents to search"],
  ])("%s shows its own notice and no answer text", (status, title) => {
    render(<AssistantMessage turn={done({ status, answer: "Hidden text [1]." })} active={false} onCite={() => {}} onRetry={() => {}} />);
    expect(screen.getByText(title)).toBeTruthy();
    expect(screen.queryByText(/Hidden text/)).toBeNull();
    expect(screen.queryByText(/Grounded in/)).toBeNull();
  });

  it("answered shows the grounded pill, inspect action and truncation notice", async () => {
    const onCite = vi.fn();
    render(<AssistantMessage turn={done({ truncated: true, invalid_citation_count: 2 })} active onCite={onCite} onRetry={() => {}} />);
    expect(screen.getByText(/Grounded in 1 source/)).toBeTruthy();
    expect(screen.getByText("2 unsupported citations removed")).toBeTruthy();
    expect(screen.getByRole("status").textContent).toContain("reached the length limit");
    await userEvent.click(screen.getByRole("button", { name: "Inspect evidence" }));
    expect(onCite).toHaveBeenCalledWith(null);
  });

  it("pending shows a status; errors offer Retry only when retryable", async () => {
    const { rerender } = render(
      <AssistantMessage turn={{ id: "t", question: "q", scope: [], state: "pending" }} active={false} onCite={() => {}} onRetry={() => {}} />,
    );
    expect(screen.getByRole("status").textContent).toContain("Searching your documents");
    const onRetry = vi.fn();
    rerender(
      <AssistantMessage
        turn={{ id: "t", question: "q", scope: [], state: "error", error: new ApiError(0, "network_error", "x") }}
        active={false}
        onCite={() => {}}
        onRetry={onRetry}
      />,
    );
    await userEvent.click(screen.getByRole("button", { name: /Retry/ }));
    expect(onRetry).toHaveBeenCalled();
    rerender(
      <AssistantMessage
        turn={{ id: "t", question: "q", scope: [], state: "error", error: new ApiError(422, "invalid_history", "x") }}
        active={false}
        onCite={() => {}}
        onRetry={onRetry}
      />,
    );
    expect(screen.queryByRole("button", { name: /Retry/ })).toBeNull();
  });
});

describe("composer", () => {
  const props = {
    turns: [] as Turn[],
    pending: false,
    readyDocuments: [doc()],
    scopeCount: 0,
    activeTurnId: null,
    onRetry: () => {},
    onCite: () => {},
    onNewChat: () => {},
  };

  it("sends on Enter, keeps Shift+Enter for new lines, and disables when empty", async () => {
    const onSend = vi.fn();
    render(<ChatPanel {...props} onSend={onSend} />);
    const send = screen.getByRole("button", { name: "Send question" }) as HTMLButtonElement;
    expect(send.disabled).toBe(true);
    const box = screen.getByLabelText("Your question");
    await userEvent.type(box, "Line one{Shift>}{Enter}{/Shift}line two");
    expect(onSend).not.toHaveBeenCalled();
    await userEvent.type(box, "{Enter}");
    expect(onSend).toHaveBeenCalledWith("Line one\nline two");
  });

  it("is disabled without ready documents", () => {
    render(<ChatPanel {...props} readyDocuments={[]} onSend={() => {}} />);
    expect((screen.getByLabelText("Your question") as HTMLTextAreaElement).disabled).toBe(true);
    expect(screen.getByText("Add a document to get started")).toBeTruthy();
  });
});

const conv = (id: string, title: string): Conversation => ({
  id,
  title,
  createdAt: 1,
  updatedAt: 2,
  turns: [{ id: "t1", question: title, scope: [], state: "done", response: response() }],
});

describe("History panel (popover from 768px, bottom sheet below)", () => {
  const list = [conv("a", "First chat"), conv("b", "Second chat")];

  it("renders outside the chat panel so panel overflow can't clip it", async () => {
    const { container } = render(
      <section style={{ overflow: "hidden" }}>
        <HistoryMenu conversations={list} currentId={null} onOpen={() => {}} onDelete={() => {}} onClear={() => {}} />
      </section>,
    );
    await userEvent.click(screen.getByRole("button", { name: /^History/ }));
    const region = screen.getByRole("region", { name: "Recent conversations" });
    expect(container.contains(region)).toBe(false);
    expect(region.parentElement).toBe(document.body);
    expect(region.className).toContain("fixed");
  });

  it("moves focus in, closes with Escape and returns focus to the trigger", async () => {
    render(<HistoryMenu conversations={list} currentId={null} onOpen={() => {}} onDelete={() => {}} onClear={() => {}} />);
    const trigger = screen.getByRole("button", { name: /^History/ });
    await userEvent.click(trigger);
    expect(document.activeElement).toBe(screen.getByRole("button", { name: "Close history" }));
    expect(trigger.getAttribute("aria-expanded")).toBe("true");
    await userEvent.keyboard("{Escape}");
    expect(screen.queryByRole("region", { name: "Recent conversations" })).toBeNull();
    expect(document.activeElement).toBe(trigger);
  });

  it("closes from the sheet backdrop and deletes through the same handler", async () => {
    const onDelete = vi.fn();
    render(<HistoryMenu conversations={list} currentId={null} onOpen={() => {}} onDelete={onDelete} onClear={() => {}} />);
    await userEvent.click(screen.getByRole("button", { name: /^History/ }));
    await userEvent.click(screen.getByRole("button", { name: 'Delete conversation "Second chat"' }));
    expect(onDelete).toHaveBeenCalledWith("b");
    await userEvent.click(screen.getByTestId("history-scrim"));
    expect(screen.queryByRole("region", { name: "Recent conversations" })).toBeNull();
  });

  it("Escape in the clear-history dialog does not also close the panel", async () => {
    render(<HistoryMenu conversations={list} currentId={null} onOpen={() => {}} onDelete={() => {}} onClear={() => {}} />);
    await userEvent.click(screen.getByRole("button", { name: /^History/ }));
    await userEvent.click(screen.getByRole("button", { name: "Clear history" }));
    expect(screen.getByRole("dialog")).toBeTruthy();
    await userEvent.keyboard("{Escape}");
    expect(screen.getByRole("region", { name: "Recent conversations" })).toBeTruthy();
  });
});
