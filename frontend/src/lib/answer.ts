// Split a server-validated answer into text and citation-marker segments for rendering.
// Markers in `answer` were already validated by the backend; a marker is rendered as a
// clickable citation only if a server-built citation with that number exists.

import type { Citation } from "./types";

export type AnswerSegment =
  | { kind: "text"; text: string }
  | { kind: "citation"; markers: number[]; raw: string };

const MARKER = /\[(\d+(?:\s*,\s*\d+)*)\]/g;

export function segmentAnswer(answer: string, citations: Citation[]): AnswerSegment[] {
  const known = new Set(citations.map((c) => c.marker));
  const segments: AnswerSegment[] = [];
  let last = 0;
  for (const match of answer.matchAll(MARKER)) {
    const markers = match[1].split(",").map((n) => Number.parseInt(n.trim(), 10));
    const linked = markers.filter((n) => known.has(n));
    if (linked.length === 0) continue; // leave as plain text
    const start = match.index ?? 0;
    if (start > last) segments.push({ kind: "text", text: answer.slice(last, start) });
    segments.push({ kind: "citation", markers: linked, raw: match[0] });
    last = start + match[0].length;
  }
  if (last < answer.length) segments.push({ kind: "text", text: answer.slice(last) });
  return segments;
}

/** Remove citation markers (used before sending prior answers back as history). */
export function stripMarkers(text: string): string {
  return text
    .replace(MARKER, "")
    .replace(/[ \t]+([.,;:!?])/g, "$1")
    .replace(/[ \t]{2,}/g, " ")
    .trim();
}
