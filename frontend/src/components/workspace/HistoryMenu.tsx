"use client";

import { useCallback, useEffect, useLayoutEffect, useRef, useState } from "react";
import { createPortal } from "react-dom";

import { pluralise } from "@/lib/format";
import type { Conversation } from "@/lib/history";

import { ConfirmDialog } from "../ui/ConfirmDialog";
import { ChatIcon, CloseIcon, TrashIcon } from "../ui/Icons";
import { Button, IconButton } from "../ui/primitives";

function when(ms: number): string {
  const date = new Date(ms);
  if (Number.isNaN(date.getTime())) return "";
  return date.toLocaleString(undefined, { day: "numeric", month: "short", hour: "2-digit", minute: "2-digit" });
}

// "Recent conversations": saved in this browser only (lib/history.ts). One implementation
// for every width: rendered in a portal on document.body (so workspace panels with
// overflow-hidden can't clip it), as a bottom sheet below 768px and as a popover anchored
// to the History button from 768px.
export function HistoryMenu({
  conversations,
  currentId,
  disabled,
  onOpen,
  onDelete,
  onClear,
}: {
  conversations: Conversation[];
  currentId: string | null;
  disabled?: boolean;
  onOpen: (id: string) => void;
  onDelete: (id: string) => void;
  onClear: () => void;
}) {
  const [open, setOpen] = useState(false);
  const [confirmClear, setConfirmClear] = useState(false);
  const [anchor, setAnchor] = useState({ top: 0, right: 0 });
  const triggerRef = useRef<HTMLButtonElement>(null);
  const closeRef = useRef<HTMLButtonElement>(null);

  const close = useCallback((restoreFocus = true) => {
    setOpen(false);
    if (restoreFocus) triggerRef.current?.focus();
  }, []);

  const place = useCallback(() => {
    const rect = triggerRef.current?.getBoundingClientRect();
    if (rect) setAnchor({ top: Math.round(rect.bottom + 8), right: Math.max(8, Math.round(window.innerWidth - rect.right)) });
  }, []);

  useLayoutEffect(() => {
    if (!open) return;
    place();
    window.addEventListener("resize", place);
    window.addEventListener("scroll", place, true);
    return () => {
      window.removeEventListener("resize", place);
      window.removeEventListener("scroll", place, true);
    };
  }, [open, place]);

  useEffect(() => {
    if (!open) return;
    closeRef.current?.focus();
    // Capture phase: History is the topmost overlay (above the tablet evidence sheet), so it
    // handles Escape first and marks it handled; the sheet ignores handled events.
    const onKey = (e: KeyboardEvent) => {
      if (e.key !== "Escape" || e.defaultPrevented || document.querySelector("dialog[open]")) return;
      e.preventDefault();
      close();
    };
    document.addEventListener("keydown", onKey, true);
    return () => document.removeEventListener("keydown", onKey, true);
  }, [open, close]);

  const panel = (
    <>
      {/* Phone: dimmed backdrop that closes the sheet. Not shown from 768px (popover). */}
      <div
        aria-hidden="true"
        data-testid="history-scrim"
        onClick={() => close()}
        className="fixed inset-0 z-40 bg-ink-900/20 md:hidden"
      />
      <div
        id="history-panel"
        role="region"
        aria-label="Recent conversations"
        style={{ "--pop-top": `${anchor.top}px`, "--pop-right": `${anchor.right}px` } as React.CSSProperties}
        className="glass-elevated fixed inset-x-2 bottom-2 z-50 flex max-h-[70dvh] flex-col rounded-sheet p-2 pb-[max(0.5rem,env(safe-area-inset-bottom))] md:inset-x-auto md:bottom-auto md:right-[var(--pop-right)] md:top-[var(--pop-top)] md:max-h-[min(28rem,calc(100dvh_-_var(--pop-top)_-_1rem))] md:w-80 md:rounded-panel md:pb-2"
      >
        <div aria-hidden="true" className="mx-auto mb-1 h-1 w-10 rounded-full bg-ink-900/15 md:hidden" />
        <div className="flex items-center justify-between px-2 py-1.5">
          <p className="text-footnote font-semibold text-ink-900">Recent conversations</p>
          <IconButton ref={closeRef} label="Close history" onClick={() => close()}>
            <CloseIcon size={14} />
          </IconButton>
        </div>
        {conversations.length === 0 ? (
          <p className="px-2 py-6 text-center text-caption text-ink-500">No saved conversations yet.</p>
        ) : (
          <ul className="min-h-0 flex-1 space-y-0.5 overflow-y-auto" data-testid="history-list">
            {conversations.map((c) => {
              const questions = c.turns.length;
              const current = c.id === currentId;
              return (
                <li key={c.id} className="group flex items-center gap-1">
                  <button
                    type="button"
                    onClick={() => {
                      onOpen(c.id);
                      close(false);
                    }}
                    aria-current={current ? "true" : undefined}
                    className={`min-w-0 flex-1 rounded-control px-2.5 py-2 text-left transition-colors duration-150 ease-glass hover:bg-ice-50 focus-visible:outline-2 focus-visible:outline-ice-600 pointer-coarse:py-3 ${
                      current ? "bg-ice-50 ring-1 ring-ice-700/15" : ""
                    }`}
                  >
                    <span className="block truncate text-footnote text-ink-900">{c.title}</span>
                    <span className="block text-caption tabular-nums text-ink-500">
                      {pluralise(questions, "question")} · {when(c.updatedAt)}
                    </span>
                  </button>
                  <IconButton label={`Delete conversation "${c.title}"`} variant="danger" onClick={() => onDelete(c.id)}>
                    <TrashIcon size={14} />
                  </IconButton>
                </li>
              );
            })}
          </ul>
        )}
        <div className="mt-1 flex items-center justify-between gap-2 border-t border-line px-2 pt-2">
          <p className="text-caption text-ink-500">Saved in this browser only. Includes answers and document excerpts.</p>
          <button
            type="button"
            onClick={() => setConfirmClear(true)}
            disabled={conversations.length === 0}
            className="shrink-0 rounded-md px-1 text-caption font-semibold text-rose-700 hover:underline focus-visible:outline-2 focus-visible:outline-ice-600 pointer-coarse:inline-flex pointer-coarse:min-h-11 pointer-coarse:items-center pointer-coarse:px-2 disabled:cursor-not-allowed disabled:text-ink-500/50 disabled:no-underline"
          >
            Clear history
          </button>
        </div>
      </div>
    </>
  );

  return (
    <div className="relative">
      <Button
        ref={triggerRef}
        size="sm"
        onClick={() => (open ? close() : setOpen(true))}
        aria-expanded={open}
        aria-controls="history-panel"
        disabled={disabled}
      >
        <ChatIcon size={14} /> History{conversations.length > 0 ? ` (${conversations.length})` : ""}
      </Button>
      {open && typeof document !== "undefined" && createPortal(panel, document.body)}
      <ConfirmDialog
        open={confirmClear}
        title="Clear conversation history?"
        description="All saved conversations will be removed from this browser. Your documents are not affected."
        confirmLabel="Clear history"
        onConfirm={() => {
          onClear();
          setConfirmClear(false);
          close(false);
        }}
        onCancel={() => setConfirmClear(false)}
      />
    </div>
  );
}
