"use client";

import { useEffect, useRef, useState, useSyncExternalStore } from "react";

import type { Turn } from "@/lib/conversation";
import type { Conversation } from "@/lib/history";
import { scrollBehavior } from "@/lib/motion";
import { displayTitle, pluralise } from "@/lib/format";
import type { DocumentRecord } from "@/lib/types";

import { LogoMark, PlusIcon, SendIcon } from "../ui/Icons";
import { PanelHeader } from "../ui/layout";
import { Button } from "../ui/primitives";
import { HistoryMenu } from "./HistoryMenu";
import { AssistantMessage, UserMessage } from "./MessageItem";

const MAX_QUESTION_CHARS = 2000;

// Where the composer is narrowest, use shorter placeholders so they fit on one line:
// phones up to 400px, and the compact three-column desktop (1024–1099px), where the chat
// column is squeezed between the library and evidence panels. Other widths and the server
// render keep the full text (measured in the Phase 6B browser check).
const NARROW_QUERY = "(max-width: 25rem), (min-width: 64rem) and (max-width: 68.74rem)";
function subscribeNarrow(onChange: () => void) {
  if (typeof window === "undefined" || typeof window.matchMedia !== "function") return () => {};
  const mq = window.matchMedia(NARROW_QUERY);
  mq.addEventListener?.("change", onChange);
  return () => mq.removeEventListener?.("change", onChange);
}
const isNarrow = () =>
  typeof window !== "undefined" && typeof window.matchMedia === "function" && window.matchMedia(NARROW_QUERY).matches;

export function ChatPanel({
  turns,
  pending,
  readyDocuments,
  scopeCount,
  activeTurnId,
  onSend,
  onRetry,
  onCite,
  onNewChat,
  conversations = [],
  conversationId = null,
  onOpenConversation = () => {},
  onDeleteConversation = () => {},
  onClearHistory = () => {},
}: {
  turns: Turn[];
  pending: boolean;
  readyDocuments: DocumentRecord[];
  scopeCount: number;
  activeTurnId: string | null;
  onSend: (question: string) => void;
  onRetry: (turnId: string) => void;
  onCite: (turnId: string, marker: number | null) => void;
  onNewChat: () => void;
  conversations?: Conversation[];
  conversationId?: string | null;
  onOpenConversation?: (id: string) => void;
  onDeleteConversation?: (id: string) => void;
  onClearHistory?: () => void;
}) {
  const [draft, setDraft] = useState("");
  const endRef = useRef<HTMLDivElement>(null);
  const canAsk = readyDocuments.length > 0;
  const narrow = useSyncExternalStore(subscribeNarrow, isNarrow, () => false);

  useEffect(() => {
    endRef.current?.scrollIntoView({ behavior: scrollBehavior(), block: "end" });
  }, [turns]);

  const submit = () => {
    const q = draft.trim();
    if (!q || pending) return;
    onSend(q);
    setDraft("");
  };

  const suggestions = readyDocuments.slice(0, 3).map((d) => `What are the key facts in ${displayTitle(d.filename)}?`);

  return (
    <section aria-labelledby="chat-title" className="flex h-full min-h-0 flex-col">
      <PanelHeader
        id="chat-title"
        title="Ask your documents"
        subtitle={
          scopeCount > 0
            ? `Searching ${pluralise(scopeCount, "selected document")}`
            : `Searching all ${pluralise(readyDocuments.length, "ready document")}`
        }
        actions={
          <>
            <HistoryMenu
              conversations={conversations}
              currentId={conversationId}
              disabled={pending}
              onOpen={onOpenConversation}
              onDelete={onDeleteConversation}
              onClear={onClearHistory}
            />
            <Button size="sm" onClick={onNewChat} disabled={turns.length === 0}>
              <PlusIcon size={14} /> New conversation
            </Button>
          </>
        }
      />

      <div className="min-h-0 flex-1 overflow-y-auto" aria-live="polite">
        {turns.length === 0 ? (
          <div className="mx-auto flex h-full max-w-xl flex-col items-center justify-center gap-4 px-6 py-10 text-center">
            <span className="flex size-12 items-center justify-center rounded-card bg-white text-ice-600 shadow-e2 ring-1 ring-line">
              <LogoMark size={24} />
            </span>
            <div>
              <h3 className="text-title font-semibold text-ink-900">
                {canAsk ? "Ask anything about your documents" : "Add a document to get started"}
              </h3>
              <p className="mt-1.5 text-footnote leading-6 text-ink-500">
                {canAsk
                  ? "Answers are built only from your uploaded documents, with numbered citations you can inspect. If the documents don't contain the answer, DocuMind says so."
                  : "Upload a PDF or TXT file in the library. Once it's ready, ask questions and get answers with citations."}
              </p>
            </div>
            {canAsk && (
              <div className="flex w-full flex-wrap justify-center gap-2 pt-2">
                {suggestions.map((s) => (
                  <button
                    key={s}
                    type="button"
                    onClick={() => onSend(s)}
                    disabled={pending}
                    className="rounded-full bg-white px-4 py-2 text-left text-footnote text-ink-700 shadow-e1 ring-1 ring-line transition-[background-color,color,transform] duration-150 ease-glass hover:bg-ice-50 hover:text-ink-900 active:scale-[.98] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-ice-600 disabled:cursor-not-allowed disabled:opacity-50"
                  >
                    {s}
                  </button>
                ))}
              </div>
            )}
          </div>
        ) : (
          <div className="mx-auto flex max-w-[720px] flex-col gap-6 px-4 py-6 sm:px-6">
            {turns.map((turn) => (
              <div key={turn.id} className="flex flex-col gap-3">
                <UserMessage text={turn.question} />
                <AssistantMessage
                  turn={turn}
                  active={activeTurnId === turn.id}
                  onCite={(m) => onCite(turn.id, m)}
                  onRetry={() => onRetry(turn.id)}
                />
              </div>
            ))}
            <div ref={endRef} />
          </div>
        )}
      </div>

      <form
        className="px-3 pb-3 pt-1 sm:px-4 sm:pb-4"
        onSubmit={(e) => {
          e.preventDefault();
          submit();
        }}
      >
        <div className="glass-chrome mx-auto flex max-w-[720px] items-end gap-2 rounded-[24px] p-1.5 pl-2 shadow-e2 transition-shadow duration-150 ease-glass focus-within:outline-2 focus-within:outline-offset-2 focus-within:outline-ice-600 focus-within:ring-4 focus-within:ring-ice-600/15 forced-colors:focus-within:outline-[Highlight] has-[textarea:disabled]:opacity-70">
          <label htmlFor="question" className="sr-only">
            Your question
          </label>
          <textarea
            id="question"
            rows={1}
            value={draft}
            maxLength={MAX_QUESTION_CHARS}
            disabled={!canAsk}
            onChange={(e) => setDraft(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === "Enter" && !e.shiftKey && !e.nativeEvent.isComposing) {
                e.preventDefault();
                submit();
              }
            }}
            placeholder={
              canAsk
                ? narrow
                  ? "Ask a question…"
                  : "Ask a question about your documents…"
                : narrow
                  ? "Upload a document first"
                  : "Upload a document to start asking questions"
            }
            className="max-h-40 min-h-10 flex-1 resize-none bg-transparent px-2 py-2 text-body text-ink-900 outline-none placeholder:text-ink-500 disabled:cursor-not-allowed"
          />
          <Button
            type="submit"
            variant="primary"
            disabled={!canAsk || pending || !draft.trim()}
            aria-label="Send question"
            className="size-10! rounded-full! px-0!"
          >
            <SendIcon size={16} />
          </Button>
        </div>
        <p className="mx-auto mt-2 max-w-[720px] px-3 text-caption text-ink-500">
          Enter to send · Shift+Enter for a new line · Answers can be wrong; check the cited sources.
        </p>
      </form>
    </section>
  );
}
