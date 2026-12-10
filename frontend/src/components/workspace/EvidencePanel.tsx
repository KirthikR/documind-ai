"use client";

import { useEffect, useRef } from "react";

import { pluralise } from "@/lib/format";
import { scrollBehavior } from "@/lib/motion";
import type { ChatResponse } from "@/lib/types";

import { FileIcon, QuoteIcon, ShieldIcon } from "../ui/Icons";
import { EmptyState, PanelHeader } from "../ui/layout";
import { Pill } from "../ui/primitives";

export function EvidencePanel({
  response,
  activeMarker,
  onShowInLibrary,
  availableDocumentIds,
}: {
  response: ChatResponse | null;
  activeMarker: number | null;
  onShowInLibrary: (documentId: string) => void;
  /** Documents currently in the library; when given, citations to others are marked removed. */
  availableDocumentIds?: Set<string>;
}) {
  const refs = useRef<Record<number, HTMLLIElement | null>>({});

  useEffect(() => {
    if (activeMarker != null) refs.current[activeMarker]?.scrollIntoView({ behavior: scrollBehavior(), block: "nearest" });
  }, [activeMarker, response]);

  const citations = response?.status === "answered" ? response.citations : [];

  return (
    <section aria-labelledby="evidence-title" className="flex h-full min-h-0 flex-col">
      {/* Right padding leaves room for the tablet sheet's close button (Workspace). */}
      <PanelHeader
        id="evidence-title"
        title="Evidence"
        subtitle={citations.length > 0 ? `${pluralise(citations.length, "cited source")} for the selected answer` : "Sources behind an answer"}
        className="md:pr-14 lg:pr-5"
      />

      <div className="min-h-0 flex-1 overflow-y-auto px-4 pb-5 pt-4">
        {citations.length === 0 ? (
          <EmptyState
            className="mt-4"
            icon={<QuoteIcon />}
            title="No answer selected"
            description="Select a numbered citation in an answer to see the exact document passage it came from."
          />
        ) : (
          <ol className="space-y-3">
            {citations.map((c) => {
              const active = c.marker === activeMarker;
              return (
                <li
                  key={c.marker}
                  ref={(el) => {
                    refs.current[c.marker] = el;
                  }}
                  data-testid="citation-card"
                  data-active={active || undefined}
                  aria-current={active ? "true" : undefined}
                  className={`surface-card scroll-mt-4 rounded-card p-4 transition-shadow duration-150 ease-glass ${
                    active ? "ring-2 ring-ice-600/30 forced-colors:outline-2 forced-colors:outline-offset-2 forced-colors:outline-[Highlight]" : ""
                  }`}
                >
                  <div className="flex items-start gap-3">
                    <span
                      className={`flex size-6 shrink-0 items-center justify-center rounded-full text-caption font-semibold tabular-nums ring-1 ${
                        active ? "bg-lav-600 text-white ring-lav-600" : "bg-lav-50 text-lav-600 ring-lav-600/20"
                      }`}
                    >
                      {c.marker}
                    </span>
                    <div className="min-w-0 flex-1">
                      <p className="flex items-center gap-1.5 text-footnote font-medium text-ink-900" title={c.filename}>
                        <FileIcon size={14} className="shrink-0 text-ink-500" />
                        <span className="truncate">{c.filename}</span>
                      </p>
                      <p className="mt-0.5 text-caption tabular-nums text-ink-500">
                        {c.page != null ? `Page ${c.page}` : "Text file (no page numbers)"} · passage {c.chunk_index + 1} ·
                        characters {c.char_start}–{c.char_end}
                      </p>
                    </div>
                  </div>
                  <blockquote className="mt-3 max-w-prose border-l-2 border-ice-200 pl-3 text-footnote leading-6 text-ink-700 [overflow-wrap:anywhere]">
                    {(c.snippet_offset ?? 0) > 0 && <span className="text-ink-500">… </span>}
                    {c.snippet}
                    {c.char_end - c.char_start > (c.snippet_offset ?? 0) + c.snippet.length && (
                      <span className="text-ink-500"> …</span>
                    )}
                  </blockquote>
                  <div className="mt-3 flex items-center justify-between gap-2 border-t border-line pt-2.5">
                    <span
                      className="text-caption tabular-nums text-ink-500"
                      title="Cosine distance between question and passage (lower is closer)"
                    >
                      distance {c.distance.toFixed(3)}
                    </span>
                    {availableDocumentIds && !availableDocumentIds.has(c.document_id) ? (
                      <Pill tone="neutral">No longer in your library</Pill>
                    ) : (
                      <button
                        type="button"
                        onClick={() => onShowInLibrary(c.document_id)}
                        className="rounded-md px-1 text-caption font-medium text-ice-700 underline-offset-2 hover:underline focus-visible:outline-2 focus-visible:outline-ice-600 pointer-coarse:inline-flex pointer-coarse:min-h-11 pointer-coarse:items-center pointer-coarse:px-2"
                      >
                        Show in library
                      </button>
                    )}
                  </div>
                </li>
              );
            })}
          </ol>
        )}

        <div className="mt-5 flex gap-2 rounded-control bg-pearl p-3 text-caption leading-5 text-ink-500 ring-1 ring-line">
          <ShieldIcon size={14} className="mt-0.5 shrink-0 text-ink-500" />
          <p>
            Citations are generated by the server from the retrieved passages. They show where an answer came from,
            not that every claim is correct. Each excerpt is the part of the cited passage that best matches the
            question and answer wording; it is not a verified highlight of the supporting sentence.
          </p>
        </div>
      </div>
    </section>
  );
}
