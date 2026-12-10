import { describe, expect, it } from "vitest";

import { response } from "@/test/fixtures";

import { segmentAnswer, stripMarkers } from "./answer";
import { ApiError } from "./api";
import { assistantText, buildHistory, HISTORY_LIMITS, type Turn } from "./conversation";
import { describeError } from "./errors";
import { checkFile, MAX_UPLOAD_BYTES } from "./files";
import { displayTitle, fileKind, formatBytes, pluralise } from "./format";
import { citation } from "@/test/fixtures";

describe("segmentAnswer", () => {
  it("links only markers that have server-built citations", () => {
    const segs = segmentAnswer("A [1]. B [2]. C [1, 3].", [citation({ marker: 1 }), citation({ marker: 3 })]);
    expect(segs).toEqual([
      { kind: "text", text: "A " },
      { kind: "citation", markers: [1], raw: "[1]" },
      { kind: "text", text: ". B [2]. C " },
      { kind: "citation", markers: [1, 3], raw: "[1, 3]" },
      { kind: "text", text: "." },
    ]);
  });

  it("leaves prose brackets alone", () => {
    expect(segmentAnswer("Quoted [sic] text.", [citation()])).toEqual([
      { kind: "text", text: "Quoted [sic] text." },
    ]);
  });
});

describe("stripMarkers", () => {
  it("removes markers without leaving stray spaces", () => {
    expect(stripMarkers("Built in 1874 [1] and tall [2, 3].")).toBe("Built in 1874 and tall.");
  });
});

describe("conversation history", () => {
  const done = (q: string, a: string, id = q): Turn => ({
    id,
    question: q,
    scope: [],
    state: "done",
    response: response({ answer: a }),
  });

  it("alternates user/assistant, strips markers, skips failed and pending turns", () => {
    const turns: Turn[] = [
      done("Q1", "A1 [1]."),
      { id: "x", question: "Qerr", scope: [], state: "error", error: new Error("x") },
      done("Q2", "A2 [1]."),
      { id: "p", question: "Qp", scope: [], state: "pending" },
    ];
    expect(buildHistory(turns)).toEqual([
      { role: "user", content: "Q1" },
      { role: "assistant", content: "A1." },
      { role: "user", content: "Q2" },
      { role: "assistant", content: "A2." },
    ]);
  });

  it("uses a fixed description for non-answered statuses", () => {
    const r = response({ status: "not_found", answer: null, citations: [] });
    expect(assistantText(r)).toBe("I could not find an answer to that in the documents.");
  });

  it("keeps the newest exchanges within the message and character limits", () => {
    const many = Array.from({ length: 8 }, (_, i) => done(`Q${i}`, `A${i}`, `t${i}`));
    const history = buildHistory(many);
    expect(history).toHaveLength(HISTORY_LIMITS.maxMessages);
    expect(history[0]).toEqual({ role: "user", content: "Q3" });
    expect(history.at(-1)).toEqual({ role: "assistant", content: "A7" });

    const long = Array.from({ length: 4 }, (_, i) => done(`Q${i}`, "x".repeat(2500), `l${i}`));
    const clipped = buildHistory(long);
    const total = clipped.reduce((n, m) => n + m.content.length, 0);
    expect(clipped.every((m) => m.content.length <= HISTORY_LIMITS.maxMessageChars)).toBe(true);
    expect(total).toBeLessThanOrEqual(HISTORY_LIMITS.maxTotalChars);
    expect(clipped.at(-1)?.role).toBe("assistant");
    expect(clipped[0].role).toBe("user");
  });
});

describe("checkFile", () => {
  it.each([
    [{ name: "a.pdf", size: 10 }, true],
    [{ name: "A.TXT", size: 10 }, true],
    [{ name: "a.docx", size: 10 }, false],
    [{ name: "a.txt", size: 0 }, false],
    [{ name: "a.pdf", size: MAX_UPLOAD_BYTES + 1 }, false],
  ])("%o -> ok=%s", (file, ok) => {
    expect(checkFile(file).ok).toBe(ok);
  });
});

describe("describeError", () => {
  it("maps known backend codes and network failures", () => {
    expect(describeError(new ApiError(502, "chat_quota_exhausted", "x")).title).toBe("Daily AI quota reached");
    expect(describeError(new ApiError(0, "network_error", "x")).retryable).toBe(true);
    expect(describeError(new ApiError(422, "invalid_history", "x")).retryable).toBe(false);
    expect(describeError(new ApiError(500, "weird", "boom")).title).toBe("Server error");
  });
});

describe("format helpers", () => {
  it("formats sizes, kinds, titles and plurals", () => {
    expect(formatBytes(413)).toBe("413 B");
    expect(formatBytes(2048)).toBe("2.0 KB");
    expect(formatBytes(5 * 1024 * 1024)).toBe("5.0 MB");
    expect(fileKind("application/pdf")).toBe("PDF");
    expect(displayTitle("larkspur_handbook.pdf")).toBe("larkspur handbook");
    expect(pluralise(1, "page")).toBe("1 page");
    expect(pluralise(3, "page")).toBe("3 pages");
  });
});
