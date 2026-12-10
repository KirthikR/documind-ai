import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";

import { EmptyState, Notice, PanelHeader, Surface } from "./layout";
import { Badge, Button, IconButton, Pill } from "./primitives";

describe("Button", () => {
  it("defaults to type=button and keeps an explicit submit type", () => {
    render(
      <form>
        <Button>Plain</Button>
        <Button type="submit" variant="primary">
          Go
        </Button>
      </form>,
    );
    expect(screen.getByRole("button", { name: "Plain" }).getAttribute("type")).toBe("button");
    expect(screen.getByRole("button", { name: "Go" }).getAttribute("type")).toBe("submit");
  });

  it("does not fire when disabled", async () => {
    const onClick = vi.fn();
    render(
      <Button variant="danger" disabled onClick={onClick}>
        Delete
      </Button>,
    );
    await userEvent.click(screen.getByRole("button", { name: "Delete" }));
    expect(onClick).not.toHaveBeenCalled();
  });
});

describe("IconButton", () => {
  it("uses the required label as its accessible name", async () => {
    const onClick = vi.fn();
    render(
      <IconButton label="Close history" onClick={onClick}>
        <svg aria-hidden="true" />
      </IconButton>,
    );
    const button = screen.getByRole("button", { name: "Close history" });
    expect(button.getAttribute("type")).toBe("button");
    expect(button.className).toContain("pointer-coarse:size-11"); // 44px touch target
    await userEvent.click(button);
    expect(onClick).toHaveBeenCalledTimes(1);
  });
});

describe("Pill and Badge", () => {
  it("render the same text for every tone", () => {
    render(
      <>
        <Badge tone="success">Ready</Badge>
        <Pill tone="warning">Deleting</Pill>
        <Badge>Neutral</Badge>
      </>,
    );
    for (const text of ["Ready", "Deleting", "Neutral"]) expect(screen.getByText(text)).toBeTruthy();
  });
});

describe("layout primitives", () => {
  it("Surface renders the requested element and material", () => {
    render(
      <Surface as="section" variant="panel" aria-label="Library">
        content
      </Surface>,
    );
    const el = screen.getByRole("region", { name: "Library" });
    expect(el.tagName).toBe("SECTION");
    expect(el.className).toContain("glass-panel");
  });

  it("PanelHeader exposes an h2 that can label its section", () => {
    render(
      <section aria-labelledby="t">
        <PanelHeader id="t" title="Document library" subtitle="3 documents" actions={<button>Act</button>} />
      </section>,
    );
    expect(screen.getByRole("heading", { level: 2, name: "Document library" }).id).toBe("t");
    expect(screen.getByRole("region", { name: "Document library" })).toBeTruthy();
    expect(screen.getByText("3 documents")).toBeTruthy();
  });

  it("Notice only takes a role when given one", () => {
    const { rerender } = render(<Notice title="Not found in your documents">Try again</Notice>);
    expect(screen.queryByRole("alert")).toBeNull();
    rerender(
      <Notice title="Upload failed" tone="danger" role="alert">
        Too large
      </Notice>,
    );
    expect(screen.getByRole("alert").textContent).toContain("Too large");
  });

  it("EmptyState shows title, description and action", () => {
    render(<EmptyState title="No documents yet" description="Upload a PDF" action={<button>Upload</button>} />);
    expect(screen.getByRole("heading", { level: 3, name: "No documents yet" })).toBeTruthy();
    expect(screen.getByText("Upload a PDF")).toBeTruthy();
    expect(screen.getByRole("button", { name: "Upload" })).toBeTruthy();
  });
});
