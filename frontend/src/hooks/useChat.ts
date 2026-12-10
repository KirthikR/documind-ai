"use client";

import { useCallback, useEffect, useRef, useState } from "react";

import { api, ApiError } from "@/lib/api";
import { buildHistory, type Turn } from "@/lib/conversation";
import {
  clearConversations,
  type Conversation,
  loadConversations,
  newConversationId,
  saveConversations,
  titleFrom,
  upsertConversation,
} from "@/lib/history";

// The active conversation lives in React state; finished conversations are also saved to
// localStorage (lib/history.ts) so they survive reloads and can be reopened and continued.
// Continuing a reopened conversation sends the same bounded history as before (buildHistory).
export function useChat() {
  const [turns, setTurns] = useState<Turn[]>([]);
  const [conversations, setConversations] = useState<Conversation[]>([]);
  const [conversationId, setConversationId] = useState<string | null>(null);
  const turnsRef = useRef<Turn[]>([]);
  const conversationRef = useRef<{ id: string; createdAt: number } | null>(null);
  const conversationsRef = useRef<Conversation[]>([]);
  const controller = useRef<AbortController | null>(null);
  const counter = useRef(0);

  // Load after mount: the page is prerendered, so reading storage during render would make
  // the server and client output differ.
  useEffect(() => {
    const loaded = loadConversations();
    conversationsRef.current = loaded;
    setConversations(loaded);
  }, []);

  const commit = useCallback((next: Turn[]) => {
    turnsRef.current = next;
    setTurns(next);
  }, []);

  // Leaving or reloading the page cancels the in-flight request. Abort it ourselves first, so
  // the browser's cancellation is not recorded (and saved) as a network error: a question that
  // never got an answer is not saved. If the page is restored from the back/forward cache, the
  // unanswered question is shown as interrupted so it can be retried.
  useEffect(() => {
    const onPageHide = () => controller.current?.abort();
    const onPageShow = (event: PageTransitionEvent) => {
      if (!event.persisted || !turnsRef.current.some((t) => t.state === "pending")) return;
      commit(
        turnsRef.current.map((t) =>
          t.state === "pending"
            ? { ...t, state: "error", error: new ApiError(0, "network_error", "The request was interrupted.") }
            : t,
        ),
      );
    };
    // beforeunload fires when navigation starts, before the browser cancels requests; pagehide
    // covers cases where beforeunload does not fire (e.g. some mobile tab closes).
    window.addEventListener("beforeunload", onPageHide);
    window.addEventListener("pagehide", onPageHide);
    window.addEventListener("pageshow", onPageShow);
    return () => {
      window.removeEventListener("beforeunload", onPageHide);
      window.removeEventListener("pagehide", onPageHide);
      window.removeEventListener("pageshow", onPageShow);
    };
  }, [commit]);

  const store = useCallback((next: Conversation[]) => {
    const kept = saveConversations(next);
    conversationsRef.current = kept;
    setConversations(kept);
  }, []);

  const persist = useCallback(() => {
    const current = conversationRef.current;
    const finished = turnsRef.current.filter((t) => t.state !== "pending");
    if (!current || finished.length === 0) return;
    const conversation: Conversation = {
      id: current.id,
      title: titleFrom(finished[0].question),
      createdAt: current.createdAt,
      updatedAt: Date.now(),
      turns: finished,
    };
    store(upsertConversation(conversationsRef.current, conversation));
  }, [store]);

  const run = useCallback(
    async (id: string, question: string, scope: string[], prior: Turn[]) => {
      controller.current?.abort();
      const ctrl = new AbortController();
      controller.current = ctrl;
      try {
        const response = await api.chat(
          {
            question,
            history: buildHistory(prior),
            ...(scope.length ? { document_ids: scope } : {}),
          },
          ctrl.signal,
        );
        if (ctrl.signal.aborted) return;
        commit(
          turnsRef.current.map((t) =>
            t.id === id ? { id, question, scope, state: "done", response } : t,
          ),
        );
      } catch (error) {
        if (ctrl.signal.aborted) return;
        commit(
          turnsRef.current.map((t) =>
            t.id === id ? { id, question, scope, state: "error", error } : t,
          ),
        );
      }
      persist();
    },
    [commit, persist],
  );

  const nextTurnId = useCallback(() => {
    // Turn ids must stay unique within a reopened conversation.
    let id: string;
    do id = `t${++counter.current}`;
    while (turnsRef.current.some((t) => t.id === id));
    return id;
  }, []);

  const send = useCallback(
    (question: string, scope: string[]) => {
      const text = question.trim();
      if (!text || turnsRef.current.some((t) => t.state === "pending")) return;
      if (!conversationRef.current) {
        conversationRef.current = { id: newConversationId(), createdAt: Date.now() };
        setConversationId(conversationRef.current.id);
      }
      const id = nextTurnId();
      const prior = turnsRef.current;
      commit([...prior, { id, question: text, scope, state: "pending" }]);
      void run(id, text, scope, prior);
    },
    [commit, run, nextTurnId],
  );

  const retry = useCallback(
    (id: string) => {
      const index = turnsRef.current.findIndex((t) => t.id === id);
      const turn = turnsRef.current[index];
      if (!turn || turn.state !== "error") return;
      const prior = turnsRef.current.slice(0, index);
      commit(
        turnsRef.current.map((t) =>
          t.id === id ? { id, question: turn.question, scope: turn.scope, state: "pending" } : t,
        ),
      );
      void run(id, turn.question, turn.scope, prior);
    },
    [commit, run],
  );

  /** Start a new, empty conversation. The previous one stays in the saved history. */
  const reset = useCallback(() => {
    controller.current?.abort();
    conversationRef.current = null;
    setConversationId(null);
    commit([]);
  }, [commit]);

  /** Reopen a saved conversation; asking again continues it with its bounded history. */
  const open = useCallback(
    (id: string) => {
      const found = conversationsRef.current.find((c) => c.id === id);
      if (!found) return;
      controller.current?.abort();
      conversationRef.current = { id: found.id, createdAt: found.createdAt };
      setConversationId(found.id);
      commit(found.turns);
    },
    [commit],
  );

  const remove = useCallback(
    (id: string) => {
      store(conversationsRef.current.filter((c) => c.id !== id));
      if (conversationRef.current?.id === id) reset();
    },
    [store, reset],
  );

  const clearHistory = useCallback(() => {
    clearConversations();
    conversationsRef.current = [];
    setConversations([]);
    reset();
  }, [reset]);

  const pending = turns.some((t) => t.state === "pending");
  return { turns, pending, send, retry, reset, conversations, conversationId, open, remove, clearHistory };
}
