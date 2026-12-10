"use client";

import { useCallback, useEffect, useMemo, useRef, useState } from "react";

import { type Health, useBackendHealth } from "@/hooks/useBackendHealth";
import { useChat } from "@/hooks/useChat";
import { useDocuments } from "@/hooks/useDocuments";
import { describeError } from "@/lib/errors";
import type { DocumentRecord } from "@/lib/types";

import { pluralise } from "@/lib/format";

import { ChatIcon, CloseIcon, LibraryIcon, LogoMark, QuoteIcon } from "../ui/Icons";
import { Surface } from "../ui/layout";
import { IconButton } from "../ui/primitives";
import { ToastProvider, useToast } from "../ui/Toasts";
import { ChatPanel } from "./ChatPanel";
import { DocumentPanel } from "./DocumentPanel";
import { EvidencePanel } from "./EvidencePanel";

type Tab = "library" | "chat" | "evidence";

const HEALTH: Record<Health, { label: string; dot: string }> = {
  checking: { label: "Connecting…", dot: "bg-ink-500/40" },
  online: { label: "Backend online", dot: "bg-mint-700" },
  degraded: { label: "Backend degraded", dot: "bg-champ-700" },
  offline: { label: "Backend offline", dot: "bg-rose-600" },
};

// Layout (Tailwind breakpoints): <768px one panel + tab capsule; 768–1023px library + chat,
// evidence as a right-side sheet driven by the same `tab` state; >=1024px three columns.
const SHEET_QUERY = "(min-width: 48rem) and (max-width: 63.98rem)";
const isSheetViewport = () =>
  typeof window !== "undefined" && typeof window.matchMedia === "function" && window.matchMedia(SHEET_QUERY).matches;

export function Workspace() {
  return (
    <ToastProvider>
      <WorkspaceInner />
    </ToastProvider>
  );
}

function WorkspaceInner() {
  const notify = useToast();
  const health = useBackendHealth();
  const docs = useDocuments();
  const chat = useChat();
  const [tab, setTab] = useState<Tab>("chat");
  const [selected, setSelected] = useState<Set<string>>(new Set());
  const [active, setActive] = useState<{ turnId: string; marker: number | null } | null>(null);
  const [highlighted, setHighlighted] = useState<string | null>(null);

  const readyDocuments = useMemo(() => docs.documents.filter((d) => d.status === "ready"), [docs.documents]);
  // Only ready documents can be in scope (the backend rejects others with 409).
  const scope = useMemo(() => readyDocuments.filter((d) => selected.has(d.id)).map((d) => d.id), [readyDocuments, selected]);

  // Citations in reopened conversations may point at documents deleted since.
  const documentIds = useMemo(() => new Set(docs.documents.map((d) => d.id)), [docs.documents]);

  const activeTurn = active ? chat.turns.find((t) => t.id === active.turnId) : undefined;
  const latestAnswered = [...chat.turns].reverse().find((t) => t.state === "done" && t.response.status === "answered");
  const evidenceTurn = activeTurn ?? latestAnswered;
  const evidenceResponse = evidenceTurn?.state === "done" ? evidenceTurn.response : null;

  const handleUpload = useCallback(
    async (files: File[]) => {
      setTab("library");
      const outcomes = await docs.upload(files);
      for (const o of outcomes) {
        if (o.result === "created") notify({ tone: "success", title: "Document ready", detail: o.name });
        else if (o.result === "duplicate") notify({ tone: "info", title: "Already in your library", detail: o.name });
        else if (o.result === "rejected") notify({ tone: "error", title: `${o.name} wasn't uploaded`, detail: o.message });
        else if (o.result === "failed") {
          const info = describeError(o.error);
          notify({ tone: "error", title: info.title, detail: `${o.name}: ${info.detail}` });
        }
      }
    },
    [docs, notify],
  );

  const handleDelete = useCallback(
    async (doc: DocumentRecord) => {
      try {
        await docs.remove(doc.id);
        setSelected((s) => {
          const next = new Set(s);
          next.delete(doc.id);
          return next;
        });
        notify({ tone: "success", title: "Document deleted", detail: doc.filename });
      } catch (error) {
        const info = describeError(error);
        notify({ tone: "error", title: info.title, detail: info.detail });
      }
    },
    [docs, notify],
  );

  // Tablet evidence sheet: Escape closes it (unless a modal dialog is open or a higher overlay
  // such as History already handled the key), focus moves into the sheet when it opens, and
  // closing it (button, Escape, scrim) returns focus to the element that opened it.
  const sheetCloseRef = useRef<HTMLButtonElement>(null);
  const sheetOpenerRef = useRef<HTMLElement | null>(null);
  const evidenceOpen = tab === "evidence";

  const closeSheet = useCallback(() => {
    setTab("chat");
    const opener = sheetOpenerRef.current;
    sheetOpenerRef.current = null;
    // Restore after React re-renders; fall back to the question box if the opener is gone.
    requestAnimationFrame(() => {
      if (opener?.isConnected && !opener.hasAttribute("disabled")) {
        opener.focus();
        if (document.activeElement === opener) return;
      }
      const question = document.getElementById("question");
      if (question instanceof HTMLTextAreaElement && !question.disabled) question.focus();
    });
  }, []);

  useEffect(() => {
    if (!evidenceOpen || !isSheetViewport()) return;
    const previous = document.activeElement;
    if (previous instanceof HTMLElement && previous !== document.body && previous !== sheetCloseRef.current) {
      sheetOpenerRef.current = previous;
    }
    sheetCloseRef.current?.focus();
    const onKey = (e: KeyboardEvent) => {
      if (e.key !== "Escape" || e.defaultPrevented || !isSheetViewport() || document.querySelector("dialog[open]")) return;
      e.preventDefault();
      closeSheet();
    };
    document.addEventListener("keydown", onKey);
    return () => document.removeEventListener("keydown", onKey);
  }, [evidenceOpen, closeSheet]);

  const tabs: { id: Tab; label: string; icon: React.ReactNode }[] = [
    { id: "library", label: "Library", icon: <LibraryIcon size={18} /> },
    { id: "chat", label: "Chat", icon: <ChatIcon size={18} /> },
    { id: "evidence", label: "Evidence", icon: <QuoteIcon size={18} /> },
  ];

  const documentSummary = docs.loading
    ? null
    : `Library: ${pluralise(docs.documents.length, "document")}, ${readyDocuments.length} ready`;

  return (
    <div className="flex h-dvh flex-col gap-3 p-3 text-ink-900">
      <Surface
        as="header"
        variant="chrome"
        className="flex h-14 shrink-0 items-center justify-between gap-3 rounded-panel px-3 shadow-e2 sm:px-4"
      >
        <div className="flex min-w-0 items-center gap-2.5">
          <span className="flex size-9 shrink-0 items-center justify-center rounded-control bg-white text-ice-600 shadow-e1 ring-1 ring-line">
            <LogoMark size={18} />
          </span>
          <div className="min-w-0 leading-tight">
            <p className="text-body font-semibold tracking-tight text-ink-900">DocuMind</p>
            <p className="hidden truncate text-caption text-ink-500 sm:block">Answers grounded in your documents</p>
          </div>
        </div>
        <div className="flex shrink-0 items-center gap-2">
          {documentSummary && (
            <span className="hidden rounded-full px-2.5 py-1 text-caption tabular-nums text-ink-500 sm:inline md:hidden">
              {documentSummary}
            </span>
          )}
          <div
            className="flex items-center gap-2 rounded-full bg-white/80 px-3 py-1.5 text-caption font-medium text-ink-700 ring-1 ring-line"
            role="status"
          >
            <span className={`size-2 rounded-full ${HEALTH[health].dot}`} aria-hidden="true" />
            {HEALTH[health].label}
          </div>
        </div>
      </Surface>

      <div className="grid min-h-0 flex-1 gap-3 md:grid-cols-[300px_minmax(0,1fr)] lg:grid-cols-[288px_minmax(0,1fr)_320px] xl:grid-cols-[320px_minmax(0,1fr)_360px]">
        <Surface
          as="aside"
          variant="panel"
          className={`min-h-0 overflow-hidden md:block ${tab === "library" ? "block" : "hidden"}`}
        >
          <DocumentPanel
            documents={docs.documents}
            loading={docs.loading}
            loadError={docs.loadError}
            uploads={docs.uploads}
            selected={selected}
            highlighted={highlighted}
            onToggleSelect={(id) =>
              setSelected((s) => {
                const next = new Set(s);
                if (next.has(id)) next.delete(id);
                else next.add(id);
                return next;
              })
            }
            onClearSelection={() => setSelected(new Set())}
            onUpload={handleUpload}
            onDismissUpload={docs.dismissUpload}
            onDelete={handleDelete}
            onRetryLoad={() => void docs.refresh()}
          />
        </Surface>

        <Surface
          as="main"
          variant="panel"
          className={`min-h-0 overflow-hidden md:block ${tab === "chat" ? "block" : "hidden"}`}
        >
          <ChatPanel
            turns={chat.turns}
            pending={chat.pending}
            readyDocuments={readyDocuments}
            scopeCount={scope.length}
            activeTurnId={evidenceTurn?.id ?? null}
            onSend={(q) => {
              setActive(null);
              chat.send(q, scope);
            }}
            onRetry={chat.retry}
            onCite={(turnId, marker) => {
              setActive({ turnId, marker });
              setTab("evidence");
            }}
            onNewChat={() => {
              chat.reset();
              setActive(null);
            }}
            conversations={chat.conversations}
            conversationId={chat.conversationId}
            onOpenConversation={(id) => {
              chat.open(id);
              setActive(null);
            }}
            onDeleteConversation={(id) => {
              if (id === chat.conversationId) setActive(null);
              chat.remove(id);
            }}
            onClearHistory={() => {
              chat.clearHistory();
              setActive(null);
              notify({ tone: "success", title: "Conversation history cleared" });
            }}
          />
        </Surface>

        {/* Tablet only: scrim behind the evidence sheet. */}
        {evidenceOpen && (
          <div
            aria-hidden="true"
            data-testid="evidence-scrim"
            onClick={closeSheet}
            className="fixed inset-0 z-30 hidden bg-ink-900/20 md:block lg:hidden"
          />
        )}

        {/* One EvidencePanel for every width: a tab panel on phones, a right-side sheet on
            tablets (open while tab === "evidence"), a static column from 1024px. */}
        <Surface
          as="aside"
          variant="panel"
          data-testid="evidence-region"
          className={`relative min-h-0 overflow-hidden lg:static lg:z-auto lg:block lg:w-auto lg:max-w-none ${
            evidenceOpen ? "block" : "hidden"
          } md:fixed md:bottom-3 md:right-3 md:top-20 md:z-40 md:w-[400px] md:max-w-[calc(100vw-1.5rem)] md:shadow-e3 lg:shadow-e2 md:max-lg:bg-white/96 md:max-lg:backdrop-blur-xl`}
        >
          <IconButton
            ref={sheetCloseRef}
            label="Close evidence"
            onClick={closeSheet}
            className="absolute right-3 top-3 z-10 hidden md:inline-flex lg:hidden"
          >
            <CloseIcon size={16} />
          </IconButton>
          <EvidencePanel
            response={evidenceResponse}
            activeMarker={active?.marker ?? null}
            availableDocumentIds={docs.loading ? undefined : documentIds}
            onShowInLibrary={(id) => {
              setHighlighted(id);
              setTab("library");
            }}
          />
        </Surface>
      </div>

      <nav
        aria-label="Workspace sections"
        className="glass-chrome mx-auto grid w-full max-w-sm shrink-0 grid-cols-3 gap-1 rounded-full p-1 shadow-e2 md:hidden"
        style={{ marginBottom: "env(safe-area-inset-bottom)" }}
      >
        {tabs.map((t) => (
          <button
            key={t.id}
            type="button"
            aria-current={tab === t.id ? "page" : undefined}
            onClick={() => setTab(t.id)}
            className={`flex min-h-11 flex-col items-center justify-center gap-0.5 rounded-full py-1.5 text-caption font-medium transition-colors duration-150 ease-glass focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-ice-600 ${
              tab === t.id ? "bg-white text-ice-700 shadow-e1" : "text-ink-500 hover:text-ink-900"
            }`}
          >
            {t.icon}
            {t.label}
          </button>
        ))}
      </nav>
    </div>
  );
}
