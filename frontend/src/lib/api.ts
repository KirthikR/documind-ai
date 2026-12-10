// The only module that talks to the FastAPI backend.
//
// NEXT_PUBLIC_API_BASE_URL is inlined into the browser bundle at BUILD time and is
// called from the user's browser, so it must be a host-reachable URL
// (e.g. http://localhost:8000) — never a Docker-internal name like http://backend:8000.
// It is a URL, not a secret. No secret may ever use a NEXT_PUBLIC_ variable.

import type {
  ChatRequest,
  ChatResponse,
  DocumentList,
  DocumentRecord,
  ErrorResponse,
  LivenessResponse,
  ReadinessResponse,
  UploadResponse,
} from "./types";

const DEFAULT_API_BASE_URL = "http://localhost:8000";

export const API_BASE_URL = (
  process.env.NEXT_PUBLIC_API_BASE_URL || DEFAULT_API_BASE_URL
).replace(/\/+$/, "");

export class ApiError extends Error {
  constructor(
    readonly status: number,
    readonly code: string,
    message: string,
    readonly documentId?: string,
  ) {
    super(message);
    this.name = "ApiError";
  }
}

function isErrorResponse(body: unknown): body is ErrorResponse {
  if (typeof body !== "object" || body === null || !("error" in body)) return false;
  const error = (body as { error: unknown }).error;
  return (
    typeof error === "object" &&
    error !== null &&
    typeof (error as { code?: unknown }).code === "string" &&
    typeof (error as { message?: unknown }).message === "string"
  );
}

async function request<T>(
  path: string,
  init?: RequestInit,
  okStatuses: readonly number[] = [],
): Promise<T> {
  let response: Response;
  try {
    response = await fetch(`${API_BASE_URL}/api${path}`, init);
  } catch {
    throw new ApiError(0, "network_error", `Cannot reach the backend at ${API_BASE_URL}`);
  }

  if (response.status === 204) return undefined as T;
  const body: unknown = await response.json().catch(() => null);
  if (response.ok || okStatuses.includes(response.status)) {
    return body as T;
  }
  if (isErrorResponse(body)) {
    throw new ApiError(
      response.status,
      body.error.code,
      body.error.message,
      body.error.document_id,
    );
  }
  throw new ApiError(response.status, "http_error", `Request failed (${response.status})`);
}

export const api = {
  live: (signal?: AbortSignal) =>
    request<LivenessResponse>("/health/live", { signal, cache: "no-store" }),
  // 503 still carries a ReadinessResponse body describing which check failed.
  ready: (signal?: AbortSignal) =>
    request<ReadinessResponse>("/health/ready", { signal, cache: "no-store" }, [503]),

  // 201 = newly indexed, 200 = duplicate (same content already ready).
  uploadDocument: (file: File, signal?: AbortSignal) => {
    const form = new FormData();
    form.append("file", file, file.name);
    return request<UploadResponse>("/documents", { method: "POST", body: form, signal });
  },
  listDocuments: (signal?: AbortSignal) =>
    request<DocumentList>("/documents", { signal, cache: "no-store" }),
  getDocument: (id: string, signal?: AbortSignal) =>
    request<DocumentRecord>(`/documents/${encodeURIComponent(id)}`, {
      signal,
      cache: "no-store",
    }),
  deleteDocument: (id: string, signal?: AbortSignal) =>
    request<void>(`/documents/${encodeURIComponent(id)}`, { method: "DELETE", signal }),

  // Non-streaming: the answer is returned only after server-side citation validation.
  // Errors surface as ApiError (e.g. invalid_history, chat_quota_exhausted).
  chat: (body: ChatRequest, signal?: AbortSignal) =>
    request<ChatResponse>("/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
      signal,
    }),
};
