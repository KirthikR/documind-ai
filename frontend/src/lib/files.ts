// Client-side pre-checks for uploads. The backend remains authoritative: it re-validates
// extension, MIME type, file signature, size and content, and its errors are shown as-is.

export const MAX_UPLOAD_BYTES = 10 * 1024 * 1024; // mirrors backend MAX_UPLOAD_BYTES default
export const ACCEPTED_EXTENSIONS = [".pdf", ".txt"] as const;
export const ACCEPT_ATTRIBUTE = ".pdf,.txt,application/pdf,text/plain";

export type FileCheck = { ok: true; contentType: "application/pdf" | "text/plain" } | {
  ok: false;
  reason: string;
};

export function checkFile(file: { name: string; size: number }): FileCheck {
  const name = file.name.toLowerCase();
  const ext = ACCEPTED_EXTENSIONS.find((e) => name.endsWith(e));
  if (!ext) return { ok: false, reason: "Only PDF and TXT files are supported." };
  if (file.size === 0) return { ok: false, reason: "The file is empty." };
  if (file.size > MAX_UPLOAD_BYTES) {
    return { ok: false, reason: "The file is larger than the 10 MB limit." };
  }
  return { ok: true, contentType: ext === ".pdf" ? "application/pdf" : "text/plain" };
}
