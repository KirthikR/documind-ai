// TypeScript mirrors of the backend Pydantic schemas (backend/app/schemas).
// Keep in sync by hand; the contract is small enough that codegen is not justified yet.

export type CheckStatus = "ok" | "error";

export interface LivenessResponse {
  status: "ok";
}

export interface ReadinessResponse {
  status: "ready" | "not_ready";
  checks: {
    config: CheckStatus;
    sqlite: CheckStatus;
    chroma: CheckStatus;
    tmp_dir: CheckStatus;
  };
  // Selected embedding provider's credentials are configured (no chat readiness implied).
  provider_configured: boolean;
  pending_vector_cleanup: number | null;
}

export interface ErrorResponse {
  error: { code: string; message: string; document_id?: string };
}

// ---- Documents (Phase 2A) ----

export type DocumentStatus = "processing" | "ready" | "failed" | "deleting";

export interface DocumentRecord {
  id: string; // sha256 of the content
  filename: string;
  content_type: "application/pdf" | "text/plain";
  size_bytes: number;
  page_count: number | null;
  chunk_count: number | null;
  status: DocumentStatus;
  error_code: string | null;
  error_message: string | null;
  embedding_model: string;
  created_at: string;
  updated_at: string;
}

export interface UploadResponse extends DocumentRecord {
  duplicate: boolean;
}

export interface DocumentList {
  documents: DocumentRecord[];
}

// ---- Retrieval diagnostics (subset used by chat) ----

export interface RetrievalDiagnostics {
  depth: number;
  eligible_chunk_count: number;
  expected_count: number;
  candidates_requested: number;
  candidates_returned: number;
  dropped_invalid: number;
  dropped_not_ready: number;
  filtered_by_distance: number;
  inconsistent_document_ids: string[];
  warnings: string[];
  truncated: boolean;
  truncation_causes: string[];
  truncation_limitations: string[];
}

// ---- Chat (Phase 2C) ----

export interface ChatHistoryMessage {
  role: "user" | "assistant";
  content: string;
}

export interface ChatRequest {
  question: string;
  // Alternating user/assistant messages, starting with user and ending with assistant.
  history?: ChatHistoryMessage[];
  document_ids?: string[];
  top_k?: number; // 1..10
}

// Built only from server-side chunk metadata. Proves source provenance, not that the
// cited text supports the claim.
export interface Citation {
  marker: number;
  document_id: string;
  filename: string;
  page: number | null;
  chunk_id: string;
  chunk_index: number;
  char_start: number;
  char_end: number;
  snippet: string;
  /** Start of `snippet` within the cited chunk (additive; absent from older backends). */
  snippet_offset?: number;
  distance: number;
}

export type ChatStatus = "answered" | "not_found" | "no_documents" | "ungrounded";

export interface ChatResponse {
  status: ChatStatus;
  request_id: string;
  answer: string | null; // non-null only when status === "answered"
  citations: Citation[];
  invalid_citation_count: number;
  truncated: boolean;
  context: {
    sources_used: number;
    sources_dropped_for_budget: number;
    searched_document_count: number;
  };
  retrieval_diagnostics: RetrievalDiagnostics;
  model: { provider: string; model: string };
  usage: Record<string, number> | null;
  timings_ms: { retrieval: number; generation: number; total: number };
}
