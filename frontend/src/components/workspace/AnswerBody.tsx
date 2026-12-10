"use client";

import { segmentAnswer } from "@/lib/answer";
import { parseBlocks, parseInline } from "@/lib/markdown";
import type { Citation } from "@/lib/types";

// Renders a server-validated answer as a safe Markdown subset with clickable citations.
// Everything is rendered through React text nodes: no dangerouslySetInnerHTML, no anchors,
// no images. Citation chips appear only for markers with a server-built citation.

type CiteHandler = (marker: number) => void;

function Rich({ text, citations, onCite }: { text: string; citations: Citation[]; onCite: CiteHandler }) {
  return (
    <>
      {segmentAnswer(text, citations).map((seg, i) =>
        seg.kind === "text" ? (
          parseInline(seg.text).map((part, j) =>
            part.kind === "bold" ? (
              <strong key={`${i}-${j}`} className="font-semibold text-ink-900">
                {part.text}
              </strong>
            ) : part.kind === "code" ? (
              <code key={`${i}-${j}`} className="rounded-[6px] bg-pearl px-1.5 py-0.5 font-mono text-footnote text-ink-900 ring-1 ring-line">
                {part.text}
              </code>
            ) : (
              <span key={`${i}-${j}`}>{part.text}</span>
            ),
          )
        ) : (
          <span key={i} className="mx-0.5 inline-flex gap-0.5 align-baseline">
            {seg.markers.map((m) => (
              <button
                key={m}
                type="button"
                onClick={() => onCite(m)}
                aria-label={`View source ${m}`}
                className="min-w-5 pointer-coarse:min-h-8 pointer-coarse:min-w-8 rounded-full bg-lav-50 px-1.5 text-caption font-semibold leading-5 tabular-nums text-lav-600 ring-1 ring-lav-600/20 transition-[background-color,transform] duration-150 ease-glass hover:bg-lav-600 hover:text-white active:scale-95 focus-visible:outline-2 focus-visible:outline-offset-1 focus-visible:outline-ice-600"
              >
                {m}
              </button>
            ))}
          </span>
        ),
      )}
    </>
  );
}

export function AnswerBody({
  answer,
  citations,
  onCite,
}: {
  answer: string;
  citations: Citation[];
  onCite: CiteHandler;
}) {
  const blocks = parseBlocks(answer);
  return (
    <div className="space-y-3 leading-7" data-testid="answer-body">
      {blocks.map((b, i) => {
        switch (b.kind) {
          case "heading":
            return (
              <p
                key={i}
                role="heading"
                aria-level={Math.min(b.level + 2, 6)}
                className="pt-1 text-headline font-semibold text-ink-900 [overflow-wrap:anywhere]"
              >
                <Rich text={b.text} citations={citations} onCite={onCite} />
              </p>
            );
          case "list": {
            const items = b.items.map((item, j) => (
              <li key={j} className="pl-1 [overflow-wrap:anywhere]">
                <Rich text={item} citations={citations} onCite={onCite} />
              </li>
            ));
            return b.ordered ? (
              <ol key={i} className="list-decimal space-y-1.5 pl-5 marker:text-ink-500">
                {items}
              </ol>
            ) : (
              <ul key={i} className="list-disc space-y-1.5 pl-5 marker:text-ink-500">
                {items}
              </ul>
            );
          }
          case "table":
            return (
              <div key={i} className="overflow-x-auto rounded-control ring-1 ring-line">
                <table className="w-full border-collapse text-left text-footnote">
                  <thead className="bg-pearl text-ink-700">
                    <tr>
                      {b.header.map((h, j) => (
                        <th key={j} scope="col" className="px-3 py-2 font-semibold whitespace-nowrap">
                          <Rich text={h} citations={citations} onCite={onCite} />
                        </th>
                      ))}
                    </tr>
                  </thead>
                  <tbody>
                    {b.rows.map((row, r) => (
                      <tr key={r} className="border-t border-line">
                        {row.map((cell, j) => (
                          <td key={j} className="px-3 py-2 align-top">
                            <Rich text={cell} citations={citations} onCite={onCite} />
                          </td>
                        ))}
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            );
          case "code":
            return (
              <pre key={i} className="overflow-x-auto rounded-control bg-pearl p-3 font-mono text-footnote leading-5 text-ink-900 ring-1 ring-line">
                {b.text}
              </pre>
            );
          default:
            return (
              <p key={i} className="whitespace-pre-wrap [overflow-wrap:anywhere]">
                <Rich text={b.text} citations={citations} onCite={onCite} />
              </p>
            );
        }
      })}
    </div>
  );
}
