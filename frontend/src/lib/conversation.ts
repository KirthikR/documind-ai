// Client-held conversation state and the history sent to POST /api/chat.
//
// Backend rules (rejected with 422 invalid_history, never truncated server-side):
//   alternating user/assistant messages, starting with user and ending with assistant;
//   at most CHAT_HISTORY_MAX_TURNS (10) messages; each <= 2000 chars; total <= 8000 chars.
// The client therefore builds a COMPLIANT window: only completed exchanges, newest kept,
// oversized messages shortened, and citation markers stripped from prior answers (they
// refer to an earlier request's sources and are never trusted as evidence).

import { stripMarkers } from "./answer";
import type { ChatHistoryMessage, ChatResponse } from "./types";

export const HISTORY_LIMITS = { maxMessages: 10, maxMessageChars: 2000, maxTotalChars: 8000 };

export type Turn =
  | { id: string; question: string; scope: string[]; state: "pending" }
  | { id: string; question: string; scope: string[]; state: "done"; response: ChatResponse }
  | { id: string; question: string; scope: string[]; state: "error"; error: unknown };

const STATUS_TEXT: Record<Exclude<ChatResponse["status"], "answered">, string> = {
  not_found: "I could not find an answer to that in the documents.",
  ungrounded: "I could not give an answer verified against the documents.",
  no_documents: "There were no documents to search.",
};

export function assistantText(response: ChatResponse): string {
  if (response.status === "answered" && response.answer) return stripMarkers(response.answer);
  if (response.status === "answered") return STATUS_TEXT.ungrounded;
  return STATUS_TEXT[response.status];
}

function clip(text: string, limit: number): string {
  const trimmed = text.trim();
  return trimmed.length <= limit ? trimmed : `${trimmed.slice(0, limit - 1).trimEnd()}…`;
}

export function buildHistory(turns: Turn[]): ChatHistoryMessage[] {
  const pairs: [ChatHistoryMessage, ChatHistoryMessage][] = [];
  for (const turn of turns) {
    if (turn.state !== "done") continue; // failed or pending exchanges are not context
    const user = clip(turn.question, HISTORY_LIMITS.maxMessageChars);
    const assistant = clip(assistantText(turn.response), HISTORY_LIMITS.maxMessageChars);
    if (!user || !assistant) continue;
    pairs.push([
      { role: "user", content: user },
      { role: "assistant", content: assistant },
    ]);
  }
  const kept: [ChatHistoryMessage, ChatHistoryMessage][] = [];
  let total = 0;
  for (let i = pairs.length - 1; i >= 0; i--) {
    const size = pairs[i][0].content.length + pairs[i][1].content.length;
    if ((kept.length + 1) * 2 > HISTORY_LIMITS.maxMessages) break;
    if (total + size > HISTORY_LIMITS.maxTotalChars) break;
    kept.unshift(pairs[i]);
    total += size;
  }
  return kept.flat();
}
