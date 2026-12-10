import { render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";

import type { Conversation } from "@/lib/history";
import { citation, response } from "@/test/fixtures";

import { EvidencePanel } from "./EvidencePanel";
import { HistoryMenu } from "./HistoryMenu";

const conv = (id: string, title: string, n = 1): Conversation => ({
  id,
  title,
  createdAt: 1,
  updatedAt: Date.UTC(2026, 11, 10, 9, 30),
  turns: Array.from({ length: n }, (_, i) => ({
    id: `t${i + 1}`,
    question: title,
    scope: [],
    state: "done" as const,
    response: response(),
  })),
});

describe("HistoryMenu", () => {
  const list = [conv("a", "Ferry crossing time", 2), conv("b", "Battery life")];

  it("lists, opens and deletes conversations", async () => {
    const onOpen = vi.fn();
    const onDelete = vi.fn();
    render(
      <HistoryMenu conversations={list} currentId="b" onOpen={onOpen} onDelete={onDelete} onClear={() => {}} />,
    );
    await userEvent.click(screen.getByRole("button", { name: /History \(2\)/ }));
    const region = screen.getByRole("region", { name: "Recent conversations" });
    expect(within(region).getByText("2 questions", { exact: false })).toBeTruthy();
    expect(within(region).getByRole("button", { name: /^Battery life/ }).getAttribute("aria-current")).toBe("true");

    await userEvent.click(within(region).getByRole("button", { name: 'Delete conversation "Battery life"' }));
    expect(onDelete).toHaveBeenCalledWith("b");

    await userEvent.click(within(region).getByRole("button", { name: /^Ferry crossing time/ }));
    expect(onOpen).toHaveBeenCalledWith("a");
    expect(screen.queryByRole("region", { name: "Recent conversations" })).toBeNull(); // closes
  });

  it("clears history only after confirmation", async () => {
    const onClear = vi.fn();
    render(<HistoryMenu conversations={list} currentId={null} onOpen={() => {}} onDelete={() => {}} onClear={onClear} />);
    await userEvent.click(screen.getByRole("button", { name: /History/ }));
    await userEvent.click(screen.getByRole("button", { name: "Clear history" }));
    expect(onClear).not.toHaveBeenCalled();
    const dialog = screen.getByRole("dialog");
    await userEvent.click(within(dialog).getByRole("button", { name: "Clear history" }));
    expect(onClear).toHaveBeenCalledTimes(1);
  });

  it("shows an empty state and disables clearing", async () => {
    render(<HistoryMenu conversations={[]} currentId={null} onOpen={() => {}} onDelete={() => {}} onClear={() => {}} />);
    await userEvent.click(screen.getByRole("button", { name: "History" }));
    expect(screen.getByText("No saved conversations yet.")).toBeTruthy();
    expect((screen.getByRole("button", { name: "Clear history" }) as HTMLButtonElement).disabled).toBe(true);
  });

  it("is disabled while an answer is pending", () => {
    render(
      <HistoryMenu conversations={list} currentId={null} disabled onOpen={() => {}} onDelete={() => {}} onClear={() => {}} />,
    );
    expect((screen.getByRole("button", { name: /History/ }) as HTMLButtonElement).disabled).toBe(true);
  });
});

describe("EvidencePanel with deleted documents", () => {
  it("marks citations to documents no longer in the library", () => {
    const onShow = vi.fn();
    render(
      <EvidencePanel
        response={response({ citations: [citation({ marker: 1 }), citation({ marker: 2, document_id: "b".repeat(64), filename: "gone.txt" })] })}
        activeMarker={null}
        availableDocumentIds={new Set(["a".repeat(64)])}
        onShowInLibrary={onShow}
      />,
    );
    expect(screen.getAllByRole("button", { name: "Show in library" })).toHaveLength(1);
    expect(screen.getByText("No longer in your library")).toBeTruthy();
  });
});
