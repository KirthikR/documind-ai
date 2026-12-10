import { beforeEach, describe, expect, it } from "vitest";

import { response } from "@/test/fixtures";

import { ApiError } from "./api";
import { describeError } from "./errors";
import type { Turn } from "./conversation";
import {
  type Conversation,
  clearConversations,
  loadConversations,
  MAX_BYTES,
  MAX_CONVERSATIONS,
  saveConversations,
  STORAGE_KEY,
  titleFrom,
  upsertConversation,
} from "./history";

const done = (id: string, question = "How long is the crossing?"): Turn => ({
  id,
  question,
  scope: [],
  state: "done",
  response: response(),
});

const conv = (id: string, updatedAt: number, turns: Turn[] = [done("t1")]): Conversation => ({
  id,
  title: titleFrom(turns[0]?.question ?? ""),
  createdAt: updatedAt - 10,
  updatedAt,
  turns,
});

class MemoryStorage implements Storage {
  data = new Map<string, string>();
  quota = Infinity;
  get length() {
    return this.data.size;
  }
  clear() {
    this.data.clear();
  }
  getItem(k: string) {
    return this.data.get(k) ?? null;
  }
  key(i: number) {
    return [...this.data.keys()][i] ?? null;
  }
  removeItem(k: string) {
    this.data.delete(k);
  }
  setItem(k: string, v: string) {
    if (v.length > this.quota) throw new DOMException("quota", "QuotaExceededError");
    this.data.set(k, v);
  }
}

let storage: MemoryStorage;
beforeEach(() => {
  storage = new MemoryStorage();
});

describe("history storage", () => {
  it("round-trips conversations newest first under a versioned key", () => {
    saveConversations([conv("a", 1), conv("b", 2)], storage);
    expect(JSON.parse(storage.getItem(STORAGE_KEY)!).version).toBe(1);
    const loaded = loadConversations(storage);
    expect(loaded.map((c) => c.id)).toEqual(["b", "a"]);
    expect(loaded[0].turns[0]).toEqual(done("t1"));
  });

  it("never stores pending turns and skips conversations with nothing finished", () => {
    const pending: Turn = { id: "t2", question: "Still waiting?", scope: [], state: "pending" };
    saveConversations([conv("a", 1, [done("t1"), pending]), conv("b", 2, [pending])], storage);
    const loaded = loadConversations(storage);
    expect(loaded.map((c) => c.id)).toEqual(["a"]);
    expect(loaded[0].turns.map((t) => t.id)).toEqual(["t1"]);
  });

  it("restores failed turns as ApiError so they can be explained and retried", () => {
    const failed: Turn = {
      id: "t1",
      question: "q",
      scope: ["d1"],
      state: "error",
      error: new ApiError(502, "chat_unavailable", "Provider down"),
    };
    const network: Turn = { id: "t2", question: "q2", scope: [], state: "error", error: new TypeError("fetch failed") };
    saveConversations([conv("a", 1, [failed, network])], storage);
    const [restored, net] = loadConversations(storage)[0].turns;
    expect(restored.state === "error" && restored.error).toBeInstanceOf(ApiError);
    expect(restored.state === "error" && (restored.error as ApiError).code).toBe("chat_unavailable");
    expect(restored.scope).toEqual(["d1"]);
    expect(net.state === "error" && describeError(net.error).title).toBe("Can't reach the DocuMind server");
  });

  it("keeps at most MAX_CONVERSATIONS, dropping the least recently updated", () => {
    const many = Array.from({ length: MAX_CONVERSATIONS + 5 }, (_, i) => conv(`c${i}`, i));
    const kept = saveConversations(many, storage);
    expect(kept).toHaveLength(MAX_CONVERSATIONS);
    expect(loadConversations(storage).at(-1)?.id).toBe("c5");
  });

  it("drops the oldest conversations to stay under the size limit", () => {
    const big = "x".repeat(Math.floor(MAX_BYTES / 3));
    const turns = (id: string): Turn[] => [
      { id: "t1", question: "q", scope: [], state: "done", response: response({ answer: `${big} [1]`, request_id: id }) },
    ];
    const kept = saveConversations([conv("a", 1, turns("a")), conv("b", 2, turns("b")), conv("c", 3, turns("c"))], storage);
    expect(kept.map((c) => c.id)).toEqual(["c", "b"]);
    expect(storage.getItem(STORAGE_KEY)!.length).toBeLessThanOrEqual(MAX_BYTES);
  });

  it("drops more when the browser quota is smaller", () => {
    storage.quota = 3000;
    const kept = saveConversations(Array.from({ length: 5 }, (_, i) => conv(`c${i}`, i)), storage);
    expect(kept.length).toBeGreaterThan(0);
    expect(kept.length).toBeLessThan(5);
    expect(loadConversations(storage).map((c) => c.id)).toEqual(kept.map((c) => c.id));
  });

  it.each([
    ["not JSON", "{oops"],
    ["wrong version", JSON.stringify({ version: 2, conversations: [] })],
    ["not an object", JSON.stringify([1, 2])],
    ["conversations not a list", JSON.stringify({ version: 1, conversations: "x" })],
  ])("ignores unreadable data (%s)", (_, raw) => {
    storage.setItem(STORAGE_KEY, raw);
    expect(loadConversations(storage)).toEqual([]);
  });

  it("drops malformed conversations and turns individually", () => {
    const good = conv("good", 5);
    storage.setItem(
      STORAGE_KEY,
      JSON.stringify({
        version: 1,
        conversations: [
          good,
          { id: "noTurns", title: "x", createdAt: 1, updatedAt: 1, turns: [] },
          { id: 7, title: "bad id", createdAt: 1, updatedAt: 1, turns: [done("t1")] },
          { id: "dupTurns", title: "x", createdAt: 1, updatedAt: 1, turns: [done("t1"), done("t1")] },
          {
            id: "mixed",
            title: "",
            createdAt: 1,
            updatedAt: 2,
            turns: [
              { id: "t1", question: "ok?", scope: [], state: "done", response: { status: "bogus" } },
              { id: "t2", question: "pending", scope: [], state: "pending" },
              done("t3", "Kept question"),
            ],
          },
          good, // duplicate conversation id
        ],
      }),
    );
    const loaded = loadConversations(storage);
    expect(loaded.map((c) => c.id)).toEqual(["good", "mixed"]);
    expect(loaded[1].turns.map((t) => t.id)).toEqual(["t3"]);
    expect(loaded[1].title).toBe("Kept question");
  });

  it("survives storage that throws", () => {
    const broken = {
      getItem: () => {
        throw new Error("denied");
      },
      setItem: () => {
        throw new Error("denied");
      },
      removeItem: () => {
        throw new Error("denied");
      },
    } as unknown as Storage;
    expect(loadConversations(broken)).toEqual([]);
    expect(saveConversations([conv("a", 1)], broken)).toEqual([]);
    expect(() => clearConversations(broken)).not.toThrow();
    expect(loadConversations(null)).toEqual([]);
  });

  it("clears and upserts", () => {
    saveConversations([conv("a", 1)], storage);
    clearConversations(storage);
    expect(storage.getItem(STORAGE_KEY)).toBeNull();
    const list = upsertConversation([conv("a", 1), conv("b", 2)], conv("a", 3));
    expect(list.map((c) => [c.id, c.updatedAt])).toEqual([
      ["a", 3],
      ["b", 2],
    ]);
  });

  it("makes short single-line titles", () => {
    expect(titleFrom("  What   is\nthe range? ")).toBe("What is the range?");
    expect(titleFrom("x".repeat(100))).toHaveLength(60);
    expect(titleFrom("   ")).toBe("Untitled conversation");
  });
});
