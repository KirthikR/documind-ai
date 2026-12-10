// Map backend error codes (see README error table) to user-facing copy.

import { ApiError } from "./api";

export interface FriendlyError {
  title: string;
  detail: string;
  retryable: boolean;
}

const BY_CODE: Record<string, FriendlyError> = {
  network_error: {
    title: "Can't reach the DocuMind server",
    detail: "Check that the backend is running, then try again.",
    retryable: true,
  },
  invalid_query: {
    title: "That question can't be used",
    detail: "Write a question containing at least one word (up to 2,000 characters).",
    retryable: false,
  },
  invalid_history: {
    title: "This conversation is too long to continue",
    detail: "Start a new conversation to keep asking questions.",
    retryable: false,
  },
  not_found: {
    title: "Document not found",
    detail: "It may have been deleted. Refresh the library and try again.",
    retryable: false,
  },
  document_not_ready: {
    title: "A selected document isn't ready",
    detail: "Wait until processing finishes, or remove it from the selection.",
    retryable: false,
  },
  ingestion_in_progress: {
    title: "Still processing",
    detail: "This document is being processed. Try again in a moment.",
    retryable: true,
  },
  deletion_in_progress: {
    title: "Deletion in progress",
    detail: "This document is being deleted. Try again in a moment.",
    retryable: true,
  },
  file_too_large: { title: "File too large", detail: "The limit is 10 MB.", retryable: false },
  unsupported_file_type: {
    title: "Unsupported file",
    detail: "Only PDF and TXT files are supported.",
    retryable: false,
  },
  invalid_file: {
    title: "The file couldn't be read",
    detail: "Make sure it is a valid PDF or a UTF-8 text file.",
    retryable: false,
  },
  encrypted_pdf: {
    title: "Encrypted PDF",
    detail: "Password-protected PDFs aren't supported.",
    retryable: false,
  },
  too_many_pages: { title: "Too many pages", detail: "The limit is 300 pages.", retryable: false },
  no_extractable_text: {
    title: "No text found",
    detail: "Scanned or image-only PDFs aren't supported.",
    retryable: false,
  },
  too_many_chunks: {
    title: "Document too large to index",
    detail: "Split it into smaller documents.",
    retryable: false,
  },
  embedding_quota_exhausted: {
    title: "Daily AI quota reached",
    detail: "The free allocation resets at 00:00 UTC.",
    retryable: false,
  },
  chat_quota_exhausted: {
    title: "Daily AI quota reached",
    detail: "The free allocation resets at 00:00 UTC.",
    retryable: false,
  },
  embedding_unavailable: {
    title: "The AI service is busy",
    detail: "This is usually temporary. Try again shortly.",
    retryable: true,
  },
  chat_unavailable: {
    title: "The AI service is busy",
    detail: "This is usually temporary. Try again shortly.",
    retryable: true,
  },
  vector_store_unavailable: {
    title: "Search index temporarily unavailable",
    detail: "Try again in a few seconds.",
    retryable: true,
  },
  embedding_auth_failed: {
    title: "AI provider rejected the credentials",
    detail: "The server's provider configuration needs attention.",
    retryable: false,
  },
  chat_auth_failed: {
    title: "AI provider rejected the credentials",
    detail: "The server's provider configuration needs attention.",
    retryable: false,
  },
  embedding_model_unavailable: {
    title: "AI model unavailable",
    detail: "The configured model isn't available for this account.",
    retryable: false,
  },
  chat_model_unavailable: {
    title: "AI model unavailable",
    detail: "The configured model isn't available for this account.",
    retryable: false,
  },
  embedding_failed: {
    title: "The AI provider rejected the request",
    detail: "Try again; if it persists, the document may be unusual.",
    retryable: true,
  },
  chat_failed: {
    title: "The AI provider returned an invalid response",
    detail: "Try asking again.",
    retryable: true,
  },
};

export function describeError(error: unknown): FriendlyError {
  if (error instanceof ApiError) {
    const known = BY_CODE[error.code];
    if (known) return known;
    if (error.status >= 500) {
      return { title: "Server error", detail: "Something went wrong. Try again.", retryable: true };
    }
    return { title: "Request failed", detail: error.message, retryable: false };
  }
  return { title: "Unexpected error", detail: "Something went wrong. Try again.", retryable: true };
}
