// Small, pure formatting helpers (no locale-dependent output in tests: callers pass dates).

export function formatBytes(bytes: number): string {
  if (!Number.isFinite(bytes) || bytes < 0) return "—";
  if (bytes < 1024) return `${bytes} B`;
  const kb = bytes / 1024;
  if (kb < 1024) return `${kb < 10 ? kb.toFixed(1) : Math.round(kb)} KB`;
  const mb = kb / 1024;
  return `${mb < 10 ? mb.toFixed(1) : Math.round(mb)} MB`;
}

export function formatDate(iso: string): string {
  const date = new Date(iso);
  if (Number.isNaN(date.getTime())) return "";
  return date.toLocaleString(undefined, {
    day: "numeric",
    month: "short",
    hour: "2-digit",
    minute: "2-digit",
  });
}

export function fileKind(contentType: string): "PDF" | "TXT" {
  return contentType === "application/pdf" ? "PDF" : "TXT";
}

export function pluralise(count: number, singular: string, plural = `${singular}s`): string {
  return `${count} ${count === 1 ? singular : plural}`;
}

/** "larkspur_handbook.pdf" -> "larkspur handbook" (display-only title). */
export function displayTitle(filename: string): string {
  return filename.replace(/\.(pdf|txt)$/i, "").replace(/[_-]+/g, " ").trim() || filename;
}
