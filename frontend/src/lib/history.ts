// Persistent conversation history, kept in this browser's localStorage only.
//
// Storage format (versioned so a future change can migrate or ignore old data):
//   localStorage["documind.conversations.v1"] = { version: 1, conversations: Conversation[] }
// Rules:
// * only finished turns are stored: "pending" turns are never saved;
// * failed turns keep a plain copy of the error and are restored as ApiError so the UI can
//   still explain them and offer Retry;
// * at most MAX_CONVERSATIONS conversations and about MAX_BYTES of JSON; the least recently
//   updated conversations are dropped first, and a storage quota error drops more;
// * unreadable, malformed or foreign data is ignored (never thrown), item by item.
// Stored answers include document excerpts, so the UI offers "Clear history".

import { ApiError } from "./api";
import type { Turn } from "./conversation";
import type { ChatResponse } from "./types";

export const STORAGE_KEY = "documind.conversations.v1";
export const STORAGE_VERSION = 1;
export const MAX_CONVERSATIONS = 20;
export const MAX_BYTES = 1_000_000;
const TITLE_CHARS = 60;

export interface Conversation {
  id: string;
  title: string;
  createdAt: number;
  updatedAt: number;
  turns: Turn[];
}

type StoredError = { status: number; code: string; message: string; documentId?: string };
type StoredTurn =
  | { id: string; question: string; scope: string[]; state: "done"; response: ChatResponse }
  | { id: string; question: string; scope: string[]; state: "error"; error: StoredError };

const STATUSES = new Set(["answered", "not_found", "ungrounded", "no_documents"]);

export function titleFrom(question: string): string {
  const text = question.replace(/\s+/g, " ").trim();
  if (!text) return "Untitled conversation";
  return text.length <= TITLE_CHARS ? text : `${text.slice(0, TITLE_CHARS - 1).trimEnd()}…`;
}

export function newConversationId(): string {
  if (typeof crypto !== "undefined" && typeof crypto.randomUUID === "function") return crypto.randomUUID();
  return `c${Date.now().toString(36)}${Math.random().toString(36).slice(2, 10)}`;
}

function toStoredError(error: unknown): StoredError {
  if (error instanceof ApiError) {
    return {
      status: error.status,
      code: error.code,
      message: error.message,
      ...(error.documentId ? { documentId: error.documentId } : {}),
    };
  }
  return { status: 0, code: "network_error", message: "The request did not complete." };
}

function toStoredTurn(turn: Turn): StoredTurn | null {
  if (turn.state === "pending") return null;
  if (turn.state === "done") return turn;
  return { id: turn.id, question: turn.question, scope: turn.scope, state: "error", error: toStoredError(turn.error) };
}

const isString = (v: unknown): v is string => typeof v === "string";
const isNumber = (v: unknown): v is number => typeof v === "number" && Number.isFinite(v);
const isObject = (v: unknown): v is Record<string, unknown> => typeof v === "object" && v !== null && !Array.isArray(v);

function isResponse(v: unknown): v is ChatResponse {
  return (
    isObject(v) &&
    isString(v.status) &&
    STATUSES.has(v.status) &&
    (v.answer === null || isString(v.answer)) &&
    Array.isArray(v.citations) &&
    v.citations.every((c) => isObject(c) && isNumber(c.marker) && isString(c.document_id) && isString(c.filename)) &&
    isObject(v.context)
  );
}

function fromStoredTurn(v: unknown): Turn | null {
  if (!isObject(v) || !isString(v.id) || !isString(v.question) || !v.question.trim()) return null;
  const scope = Array.isArray(v.scope) && v.scope.every(isString) ? v.scope : [];
  if (v.state === "done" && isResponse(v.response)) {
    return { id: v.id, question: v.question, scope, state: "done", response: v.response };
  }
  if (v.state === "error" && isObject(v.error) && isString(v.error.code) && isString(v.error.message)) {
    const status = isNumber(v.error.status) ? v.error.status : 0;
    const documentId = isString(v.error.documentId) ? v.error.documentId : undefined;
    return {
      id: v.id,
      question: v.question,
      scope,
      state: "error",
      error: new ApiError(status, v.error.code, v.error.message, documentId),
    };
  }
  return null; // pending, unknown state or malformed: dropped
}

function fromStoredConversation(v: unknown): Conversation | null {
  if (!isObject(v) || !isString(v.id) || !v.id || !isNumber(v.createdAt) || !isNumber(v.updatedAt)) return null;
  if (!Array.isArray(v.turns)) return null;
  const turns = v.turns.map(fromStoredTurn).filter((t): t is Turn => t !== null);
  if (turns.length === 0) return null;
  const ids = new Set(turns.map((t) => t.id));
  if (ids.size !== turns.length) return null; // duplicate turn ids would break rendering
  const title = isString(v.title) && v.title.trim() ? v.title : titleFrom(turns[0].question);
  return { id: v.id, title, createdAt: v.createdAt, updatedAt: v.updatedAt, turns };
}

function sortNewestFirst(list: Conversation[]): Conversation[] {
  return [...list].sort((a, b) => b.updatedAt - a.updatedAt);
}

function getStorage(): Storage | null {
  try {
    return typeof window !== "undefined" ? window.localStorage : null;
  } catch {
    return null; // e.g. storage disabled by browser settings
  }
}

export function loadConversations(storage: Storage | null = getStorage()): Conversation[] {
  if (!storage) return [];
  let raw: string | null;
  try {
    raw = storage.getItem(STORAGE_KEY);
  } catch {
    return [];
  }
  if (!raw) return [];
  let parsed: unknown;
  try {
    parsed = JSON.parse(raw);
  } catch {
    return [];
  }
  if (!isObject(parsed) || parsed.version !== STORAGE_VERSION || !Array.isArray(parsed.conversations)) return [];
  const seen = new Set<string>();
  const out: Conversation[] = [];
  for (const item of parsed.conversations) {
    const conversation = fromStoredConversation(item);
    if (conversation && !seen.has(conversation.id)) {
      seen.add(conversation.id);
      out.push(conversation);
    }
  }
  return sortNewestFirst(out).slice(0, MAX_CONVERSATIONS);
}

function serialise(list: Conversation[]): string {
  return JSON.stringify({
    version: STORAGE_VERSION,
    conversations: list.map((c) => ({ ...c, turns: c.turns.map(toStoredTurn).filter(Boolean) })),
  });
}

/** Save, newest first, within the count and size limits. Returns what was actually kept. */
export function saveConversations(list: Conversation[], storage: Storage | null = getStorage()): Conversation[] {
  let kept = sortNewestFirst(list)
    .filter((c) => c.turns.some((t) => t.state !== "pending"))
    .slice(0, MAX_CONVERSATIONS);
  if (!storage) return kept;
  while (kept.length > 0) {
    const json = serialise(kept);
    if (json.length <= MAX_BYTES) {
      try {
        storage.setItem(STORAGE_KEY, json);
        return kept;
      } catch {
        // Quota exceeded or storage unavailable: drop the oldest and try again.
      }
    }
    kept = kept.slice(0, -1);
  }
  try {
    storage.removeItem(STORAGE_KEY);
  } catch {
    // ignore
  }
  return kept;
}

export function clearConversations(storage: Storage | null = getStorage()): void {
  try {
    storage?.removeItem(STORAGE_KEY);
  } catch {
    // ignore
  }
}

/** Insert or replace ``conversation``; pure. */
export function upsertConversation(list: Conversation[], conversation: Conversation): Conversation[] {
  return [conversation, ...list.filter((c) => c.id !== conversation.id)];
}
