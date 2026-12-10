"use client";

import type { Turn } from "@/lib/conversation";
import { describeError } from "@/lib/errors";
import { pluralise } from "@/lib/format";
import type { ChatResponse } from "@/lib/types";

import { AlertIcon, LibraryIcon, LogoMark, RefreshIcon, SearchOffIcon, ShieldIcon } from "../ui/Icons";
import { Notice } from "../ui/layout";
import { Button, Pill, Spinner } from "../ui/primitives";
import { AnswerBody } from "./AnswerBody";

export function UserMessage({ text }: { text: string }) {
  return (
    <div className="flex justify-end">
      <div className="max-w-[85%] whitespace-pre-wrap rounded-card rounded-br-[6px] bg-ice-50 px-4 py-2.5 text-body text-ink-900 ring-1 ring-ice-700/10 [overflow-wrap:anywhere]">
        {text}
      </div>
    </div>
  );
}

function AssistantShell({ children, label }: { children: React.ReactNode; label: string }) {
  return (
    <div className="flex gap-3" aria-label={label}>
      <span className="mt-0.5 flex size-8 shrink-0 items-center justify-center rounded-control bg-white text-ice-600 shadow-e1 ring-1 ring-line">
        <LogoMark size={16} />
      </span>
      <div className="min-w-0 flex-1">{children}</div>
    </div>
  );
}

function Answered({
  response,
  active,
  onCite,
}: {
  response: ChatResponse;
  active: boolean;
  onCite: (marker: number | null) => void;
}) {
  return (
    <div>
      <div
        data-active={active || undefined}
        className={`surface-card rounded-card rounded-tl-[6px] px-4 py-3.5 text-body text-ink-900 transition-shadow duration-150 ease-glass sm:px-5 ${
          active ? "ring-2 ring-ice-600/30 forced-colors:outline-2 forced-colors:outline-offset-2 forced-colors:outline-[Highlight]" : ""
        }`}
      >
        <AnswerBody answer={response.answer ?? ""} citations={response.citations} onCite={onCite} />
      </div>
      {response.truncated && (
        <div className="mt-2">
          <Notice icon={<AlertIcon size={16} />} tone="warning" role="status" title="This answer reached the length limit and may be incomplete.">
            Ask a narrower follow-up question for the rest.
          </Notice>
        </div>
      )}
      <div className="mt-2 flex flex-wrap items-center gap-2">
        <Pill tone="success">
          <ShieldIcon size={12} /> Grounded in {pluralise(response.citations.length, "source")}
        </Pill>
        <button
          type="button"
          onClick={() => onCite(null)}
          className="rounded-md px-1 text-caption font-medium text-ice-700 underline-offset-2 hover:underline focus-visible:outline-2 focus-visible:outline-ice-600 pointer-coarse:inline-flex pointer-coarse:min-h-11 pointer-coarse:items-center pointer-coarse:px-2"
        >
          Inspect evidence
        </button>
        {response.invalid_citation_count > 0 && (
          <Pill tone="neutral">{pluralise(response.invalid_citation_count, "unsupported citation")} removed</Pill>
        )}
      </div>
    </div>
  );
}

export function AssistantMessage({
  turn,
  active,
  onCite,
  onRetry,
}: {
  turn: Turn;
  active: boolean;
  onCite: (marker: number | null) => void;
  onRetry: () => void;
}) {
  if (turn.state === "pending") {
    return (
      <AssistantShell label="Assistant is working">
        <div
          className="surface-card inline-flex items-center gap-2.5 rounded-card rounded-tl-[6px] px-4 py-3 text-footnote text-ink-700"
          role="status"
        >
          <Spinner className="text-ice-600" />
          Searching your documents and composing a grounded answer…
        </div>
      </AssistantShell>
    );
  }
  if (turn.state === "error") {
    const info = describeError(turn.error);
    return (
      <AssistantShell label="Assistant error">
        <Notice icon={<AlertIcon size={16} />} title={info.title} tone="danger">
          <p>{info.detail}</p>
          {info.retryable && (
            <Button size="sm" className="mt-3" onClick={onRetry}>
              <RefreshIcon size={14} /> Retry
            </Button>
          )}
        </Notice>
      </AssistantShell>
    );
  }
  const r = turn.response;
  return (
    <AssistantShell label="Assistant answer">
      {r.status === "answered" && r.answer ? (
        <Answered response={r} active={active} onCite={onCite} />
      ) : r.status === "not_found" ? (
        <Notice icon={<SearchOffIcon size={16} />} title="Not found in your documents" tone="neutral">
          None of the {pluralise(r.context.searched_document_count, "searched document")} contain an answer to
          this question. Try rephrasing it, or upload a document that covers it.
        </Notice>
      ) : r.status === "no_documents" ? (
        <Notice icon={<LibraryIcon size={16} />} title="No documents to search" tone="info">
          Upload a PDF or TXT file and wait until it shows Ready, then ask again.
        </Notice>
      ) : (
        <Notice icon={<AlertIcon size={16} />} title="Answer withheld" tone="warning">
          The model produced a response that couldn&apos;t be linked to your documents, so it isn&apos;t shown.
          Try a more specific question.
        </Notice>
      )}
    </AssistantShell>
  );
}
