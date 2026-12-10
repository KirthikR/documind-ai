import { act, renderHook, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { api, ApiError } from "@/lib/api";
import { HISTORY_LIMITS } from "@/lib/conversation";
import { loadConversations, STORAGE_KEY } from "@/lib/history";
import { response } from "@/test/fixtures";

import { useChat } from "./useChat";

beforeEach(() => {
  window.localStorage.clear();
});
afterEach(() => {
  vi.restoreAllMocks();
});

async function ask(result: { current: ReturnType<typeof useChat> }, question: string) {
  act(() => result.current.send(question, []));
  await waitFor(() => expect(result.current.pending).toBe(false));
}

describe("useChat persistence", () => {
  it("saves finished exchanges and reloads them after a remount", async () => {
    vi.spyOn(api, "chat").mockResolvedValue(response());
    const first = renderHook(() => useChat());
    await ask(first.result, "How long is the crossing?");
    expect(first.result.current.conversations).toHaveLength(1);
    expect(first.result.current.conversations[0].title).toBe("How long is the crossing?");
    first.unmount();

    const second = renderHook(() => useChat());
    await waitFor(() => expect(second.result.current.conversations).toHaveLength(1));
    expect(second.result.current.turns).toEqual([]); // a reload starts a fresh conversation
  });

  it("reopens a conversation and continues it with the bounded history", async () => {
    const chat = vi.spyOn(api, "chat").mockResolvedValue(response());
    const first = renderHook(() => useChat());
    await ask(first.result, "First question?");
    await ask(first.result, "Second question?");
    const id = first.result.current.conversationId!;
    first.unmount();

    const { result } = renderHook(() => useChat());
    await waitFor(() => expect(result.current.conversations).toHaveLength(1));
    act(() => result.current.open(id));
    expect(result.current.turns.map((t) => t.question)).toEqual(["First question?", "Second question?"]);
    await ask(result, "Third question?");

    const history = chat.mock.calls.at(-1)![0].history ?? [];
    expect(history.map((m) => m.role)).toEqual(["user", "assistant", "user", "assistant"]);
    expect(history[0].content).toBe("First question?");
    expect(history[1].content).not.toMatch(/\[\d+\]/); // markers stripped
    expect(history.length).toBeLessThanOrEqual(HISTORY_LIMITS.maxMessages);
    const saved = loadConversations();
    expect(saved).toHaveLength(1);
    expect(saved[0].id).toBe(id);
    expect(saved[0].turns).toHaveLength(3);
    expect(new Set(saved[0].turns.map((t) => t.id)).size).toBe(3); // unique turn ids
  });

  it("keeps the old conversation when starting a new one", async () => {
    vi.spyOn(api, "chat").mockResolvedValue(response());
    const { result } = renderHook(() => useChat());
    await ask(result, "One?");
    act(() => result.current.reset());
    await ask(result, "Two?");
    expect(result.current.conversations.map((c) => c.title)).toEqual(["Two?", "One?"]);
  });

  it("does not save a question whose answer is still pending", async () => {
    vi.spyOn(api, "chat").mockReturnValue(new Promise(() => {}));
    const { result } = renderHook(() => useChat());
    act(() => result.current.send("Never answered?", []));
    expect(result.current.pending).toBe(true);
    expect(window.localStorage.getItem(STORAGE_KEY)).toBeNull();
  });

  it("does not save a question cancelled by leaving or reloading the page", async () => {
    vi.spyOn(api, "chat").mockImplementation(
      (_body, signal) =>
        new Promise((_, reject) => {
          signal?.addEventListener("abort", () => reject(new ApiError(0, "network_error", "cancelled")));
        }),
    );
    const { result } = renderHook(() => useChat());
    act(() => result.current.send("Interrupted?", []));
    await act(async () => {
      window.dispatchEvent(new Event("pagehide"));
    });
    expect(window.localStorage.getItem(STORAGE_KEY)).toBeNull();
  });

  it("marks an unanswered question as interrupted when restored from the back/forward cache", async () => {
    vi.spyOn(api, "chat").mockReturnValue(new Promise(() => {}));
    const { result } = renderHook(() => useChat());
    act(() => result.current.send("Restored?", []));
    const event = new Event("pageshow") as PageTransitionEvent;
    Object.defineProperty(event, "persisted", { value: true });
    act(() => {
      window.dispatchEvent(event);
    });
    expect(result.current.turns[0].state).toBe("error");
    expect(result.current.pending).toBe(false);
  });

  it("saves failed turns and lets them be retried after reopening", async () => {
    const chat = vi.spyOn(api, "chat").mockRejectedValueOnce(new ApiError(502, "chat_unavailable", "down"));
    const first = renderHook(() => useChat());
    await ask(first.result, "Will this fail?");
    const id = first.result.current.conversationId!;
    first.unmount();

    chat.mockResolvedValue(response());
    const { result } = renderHook(() => useChat());
    await waitFor(() => expect(result.current.conversations).toHaveLength(1));
    act(() => result.current.open(id));
    const turn = result.current.turns[0];
    expect(turn.state).toBe("error");
    act(() => result.current.retry(turn.id));
    await waitFor(() => expect(result.current.turns[0].state).toBe("done"));
    expect(loadConversations()[0].turns[0].state).toBe("done");
  });

  it("deletes one conversation, and clears all", async () => {
    vi.spyOn(api, "chat").mockResolvedValue(response());
    const { result } = renderHook(() => useChat());
    await ask(result, "Keep?");
    act(() => result.current.reset());
    await ask(result, "Delete me?");
    const current = result.current.conversationId!;
    act(() => result.current.remove(current));
    expect(result.current.conversations.map((c) => c.title)).toEqual(["Keep?"]);
    expect(result.current.turns).toEqual([]); // deleting the open conversation clears the view
    act(() => result.current.clearHistory());
    expect(result.current.conversations).toEqual([]);
    expect(window.localStorage.getItem(STORAGE_KEY)).toBeNull();
  });

  it("ignores corrupt storage", async () => {
    window.localStorage.setItem(STORAGE_KEY, "{corrupt");
    const { result } = renderHook(() => useChat());
    await waitFor(() => expect(result.current.conversations).toEqual([]));
  });
});
