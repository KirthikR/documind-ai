import { render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";

import type { Turn } from "@/lib/conversation";
import { parseBlocks, parseInline } from "@/lib/markdown";
import { citation, response } from "@/test/fixtures";

import { AnswerBody } from "./AnswerBody";
import { EvidencePanel } from "./EvidencePanel";
import { AssistantMessage } from "./MessageItem";

const cites = [citation({ marker: 1 }), citation({ marker: 2, filename: "b.txt" })];

describe("parseBlocks", () => {
  it("parses headings, lists, tables, code and paragraphs", () => {
    const blocks = parseBlocks(
      "Direct answer [1].\n\n### Details\n- one [1]\n- two\n\n1. first\n2) second\n\n| A | B |\n|---|:--:|\n| x [1] | y |\n\n```\ncode <b>\n```\nTail",
    );
    expect(blocks.map((b) => b.kind)).toEqual(["paragraph", "heading", "list", "list", "table", "code", "paragraph"]);
    expect(blocks[2]).toEqual({ kind: "list", ordered: false, items: ["one [1]", "two"] });
    expect(blocks[3]).toEqual({ kind: "list", ordered: true, items: ["first", "second"] });
    expect(blocks[4]).toEqual({ kind: "table", header: ["A", "B"], rows: [["x [1]", "y"]] });
  });

  it("treats a pipe line without a separator as a paragraph", () => {
    expect(parseBlocks("| not | a table |")[0].kind).toBe("paragraph");
  });

  it("parses inline bold and code only", () => {
    expect(parseInline("a **b** `c` *d*")).toEqual([
      { kind: "text", text: "a " },
      { kind: "bold", text: "b" },
      { kind: "text", text: " " },
      { kind: "code", text: "c" },
      { kind: "text", text: " *d*" },
    ]);
  });
});

describe("AnswerBody safety", () => {
  const attacks = [
    '<script>alert(1)</script>',
    '<img src=x onerror="alert(1)">',
    "[click me](javascript:alert(1))",
    "![tracker](https://evil.example/pixel.png)",
    '<a href="https://evil.example">x</a>',
    "<iframe src=//evil.example></iframe>",
  ];

  it.each(attacks)("renders %s as inert text", (attack) => {
    const { container } = render(<AnswerBody answer={`Fact [1]. ${attack}`} citations={cites} onCite={() => {}} />);
    for (const tag of ["script", "img", "a", "iframe"]) expect(container.querySelector(tag)).toBeNull();
    expect(container.textContent).toContain(attack);
  });

  it("never sets innerHTML-derived attributes", () => {
    const { container } = render(
      <AnswerBody answer={'**<b onclick="x()">bold</b>** [1]'} citations={cites} onCite={() => {}} />,
    );
    expect(container.querySelector("[onclick]")).toBeNull();
    expect(container.querySelector("strong")?.textContent).toBe('<b onclick="x()">bold</b>');
  });
});

describe("AnswerBody rendering", () => {
  it("renders structure with clickable citations inside lists and tables", async () => {
    const onCite = vi.fn();
    render(
      <AnswerBody
        answer={"**64 sensors** [1].\n\n### Compare\n- Quillfen 868 MHz [1]\n\n| Device | Sensors |\n|---|---|\n| Corrin | 32 [2] |"}
        citations={cites}
        onCite={onCite}
      />,
    );
    expect(screen.getByRole("heading", { name: "Compare" })).toBeTruthy();
    expect(screen.getByRole("table")).toBeTruthy();
    expect(screen.getByRole("listitem").textContent).toContain("Quillfen 868 MHz");
    const cell = screen.getByRole("cell", { name: /32/ });
    await userEvent.click(within(cell).getByRole("button", { name: "View source 2" }));
    expect(onCite).toHaveBeenCalledWith(2);
  });

  it("does not link markers without a server citation", () => {
    render(<AnswerBody answer="Claim [1]. Other [7]." citations={[cites[0]]} onCite={() => {}} />);
    expect(screen.getAllByRole("button")).toHaveLength(1);
    expect(screen.getByText(/Other \[7\]\./)).toBeTruthy();
  });
});

const turn = (overrides = {}): Turn => ({
  id: "t1",
  question: "q",
  scope: [],
  state: "done",
  response: response(overrides),
});

describe("statuses and truncation", () => {
  it("shows a truncation warning only when the server reports it", () => {
    const { rerender } = render(
      <AssistantMessage turn={turn({ truncated: true })} active={false} onCite={() => {}} onRetry={() => {}} />,
    );
    expect(screen.getByRole("status").textContent).toContain("reached the length limit");
    rerender(<AssistantMessage turn={turn()} active={false} onCite={() => {}} onRetry={() => {}} />);
    expect(screen.queryByText(/reached the length limit/)).toBeNull();
  });

  it.each([
    ["not_found", "Not found in your documents"],
    ["ungrounded", "Answer withheld"],
    ["no_documents", "No documents to search"],
  ])("never renders answer text for %s", (status, title) => {
    render(
      <AssistantMessage
        turn={turn({ status, answer: "Invented claim [1].", citations: [] })}
        active={false}
        onCite={() => {}}
        onRetry={() => {}}
      />,
    );
    expect(screen.getByText(title)).toBeTruthy();
    expect(screen.queryByText(/Invented claim/)).toBeNull();
  });
});

describe("evidence snippet offset", () => {
  it("marks a snippet that starts inside the passage", () => {
    render(
      <EvidencePanel
        response={response({ citations: [citation({ snippet: "middle sentence.", snippet_offset: 120, char_end: 400 })] })}
        activeMarker={null}
        onShowInLibrary={() => {}}
      />,
    );
    const quote = screen.getByText(/middle sentence\./).closest("blockquote");
    expect(quote?.textContent?.startsWith("… ")).toBe(true);
    expect(quote?.textContent?.endsWith(" …")).toBe(true);
  });
});
