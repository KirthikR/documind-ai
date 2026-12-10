import { createEvent, fireEvent, render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";

import { ApiError } from "@/lib/api";
import { doc } from "@/test/fixtures";

import { DocumentPanel } from "./DocumentPanel";

const base = {
  documents: [],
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

// jsdom drops `relatedTarget` from DragEvent init, so set it on the event directly.
function dragLeave(el: Element, relatedTarget: EventTarget | null) {
  const event = createEvent.dragLeave(el);
  Object.defineProperty(event, "relatedTarget", { value: relatedTarget });
  fireEvent(el, event);
}

const zone = () => screen.getByRole("button", { name: /Upload documents: drop PDF or TXT files here/ });

describe("library upload zone", () => {
  it("shows a drag-over state, ignores leaving into its own children, and uploads on drop", () => {
    const onUpload = vi.fn();
    render(<DocumentPanel {...base} onUpload={onUpload} />);
    const dz = zone();
    expect(screen.getByText("PDF or TXT · up to 10 MB each")).toBeTruthy();

    fireEvent.dragOver(dz);
    expect(dz.getAttribute("data-dragging")).toBe("true");
    expect(screen.getByText("Release to upload")).toBeTruthy();

    dragLeave(dz, dz.querySelector("span"));
    expect(dz.getAttribute("data-dragging")).toBe("true"); // still over the zone

    dragLeave(dz, document.body);
    expect(dz.getAttribute("data-dragging")).toBeNull();
    expect(screen.getByText(/Drop files or/)).toBeTruthy();

    const file = new File(["x"], "a.txt", { type: "text/plain" });
    fireEvent.dragOver(dz);
    fireEvent.drop(dz, { dataTransfer: { files: [file] } });
    expect(onUpload).toHaveBeenCalledWith([file]);
    expect(dz.getAttribute("data-dragging")).toBeNull();
  });

  it("opens the file picker from the keyboard", async () => {
    render(<DocumentPanel {...base} />);
    const input = screen.getByTestId("file-input") as HTMLInputElement;
    const click = vi.spyOn(input, "click");
    zone().focus();
    await userEvent.keyboard("{Enter}");
    expect(click).toHaveBeenCalled();
    click.mockClear();
    await userEvent.keyboard(" ");
    expect(click).toHaveBeenCalled();
    // (In jsdom the input's own click bubbles back to the zone; browsers ignore that nested
    // activation, so the picker opens once. This wiring is unchanged from before Phase 3.)
  });
});

describe("library upload and validation states", () => {
  it("shows an in-progress row and a failed row with its message and dismiss action", async () => {
    const onDismiss = vi.fn();
    render(
      <DocumentPanel
        {...base}
        onDismissUpload={onDismiss}
        uploads={[
          { id: "u1", name: "big.pdf", size: 2048, state: "uploading" },
          { id: "u2", name: "notes.docx", size: 10, state: "error", error: new ApiError(415, "unsupported_file_type", "x") },
        ]}
      />,
    );
    const [uploading, failed] = screen.getAllByTestId("upload-row");
    expect(within(uploading).getByText(/Uploading and indexing · 2(\.0)? KB/)).toBeTruthy();
    expect(within(failed).getByText("notes.docx")).toBeTruthy();
    await userEvent.click(within(failed).getByRole("button", { name: "Dismiss failed upload notes.docx" }));
    expect(onDismiss).toHaveBeenCalledWith("u2");
  });

  it("shows loading skeletons only while the first load is pending", () => {
    const { rerender } = render(<DocumentPanel {...base} loading />);
    expect(screen.getByText("Loading…")).toBeTruthy();
    expect(screen.getByRole("list", { name: "Documents" }).querySelectorAll("li[aria-hidden]")).toHaveLength(3);
    rerender(<DocumentPanel {...base} />);
    expect(screen.getByText("No documents yet")).toBeTruthy();
  });

  it("shows a load error with a retry action", async () => {
    const onRetry = vi.fn();
    render(<DocumentPanel {...base} loadError={new ApiError(0, "network_error", "fetch failed")} onRetryLoad={onRetry} />);
    const alert = screen.getByRole("alert");
    expect(within(alert).getByText("Can't reach the DocuMind server")).toBeTruthy();
    await userEvent.click(within(alert).getByRole("button", { name: /Try again/ }));
    expect(onRetry).toHaveBeenCalled();
  });
});

describe("library document states", () => {
  const docs = [
    doc({ id: "1".repeat(64), filename: "ready.txt", status: "ready" }),
    doc({ id: "2".repeat(64), filename: "proc.pdf", content_type: "application/pdf", status: "processing" }),
    doc({ id: "3".repeat(64), filename: "bad.pdf", content_type: "application/pdf", status: "failed", error_message: "No extractable text" }),
    doc({ id: "4".repeat(64), filename: "gone.txt", status: "deleting" }),
  ];

  it.each([
    ["ready.txt", "Ready", true, true],
    ["proc.pdf", "Processing", false, false],
    ["bad.pdf", "Failed", false, true],
    ["gone.txt", "Deleting", false, false],
  ])("%s shows %s with the right controls", (name, label, selectable, deletable) => {
    render(<DocumentPanel {...base} documents={docs} />);
    const row = screen.getAllByTestId("document-row").find((r) => r.textContent?.includes(name.split(".")[0]))!;
    expect(within(row).getByText(label)).toBeTruthy();
    expect((within(row).getByLabelText(`Limit questions to ${name}`) as HTMLInputElement).disabled).toBe(!selectable);
    expect((within(row).getByRole("button", { name: `Delete ${name}` }) as HTMLButtonElement).disabled).toBe(!deletable);
  });

  it("shows the failure reason and the file type", () => {
    render(<DocumentPanel {...base} documents={docs} />);
    expect(screen.getByText("No extractable text")).toBeTruthy();
    expect(screen.getAllByText("PDF")).toHaveLength(2);
    expect(screen.getAllByText("TXT")).toHaveLength(2);
  });

  it("toggles scope and clears it from the banner", async () => {
    const onToggle = vi.fn();
    const onClear = vi.fn();
    const { rerender } = render(<DocumentPanel {...base} documents={docs} onToggleSelect={onToggle} onClearSelection={onClear} />);
    await userEvent.click(screen.getByLabelText("Limit questions to ready.txt"));
    expect(onToggle).toHaveBeenCalledWith("1".repeat(64));
    rerender(
      <DocumentPanel {...base} documents={docs} selected={new Set(["1".repeat(64)])} onToggleSelect={onToggle} onClearSelection={onClear} />,
    );
    expect(screen.getByText("Questions limited to 1 selected document")).toBeTruthy();
    await userEvent.click(screen.getByRole("button", { name: "Search all" }));
    expect(onClear).toHaveBeenCalled();
  });

  it("confirms before deleting and calls delete once", async () => {
    const onDelete = vi.fn<(d: { filename: string }) => Promise<void>>(async () => {});
    render(<DocumentPanel {...base} documents={docs} onDelete={onDelete} />);
    await userEvent.click(screen.getByRole("button", { name: "Delete ready.txt" }));
    expect(onDelete).not.toHaveBeenCalled();
    const dialog = screen.getByRole("dialog");
    expect(within(dialog).getByText("ready.txt")).toBeTruthy();
    await userEvent.click(within(dialog).getByRole("button", { name: "Delete" }));
    expect(onDelete).toHaveBeenCalledTimes(1);
    expect(onDelete.mock.calls[0]?.[0].filename).toBe("ready.txt");
  });
});
