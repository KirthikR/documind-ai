import type { ChatResponse, Citation, DocumentRecord } from "@/lib/types";

export function doc(overrides: Partial<DocumentRecord> = {}): DocumentRecord {
  return {
    id: "a".repeat(64),
    filename: "ferry_facts.txt",
    content_type: "text/plain",
    size_bytes: 413,
    page_count: null,
    chunk_count: 1,
    status: "ready",
    error_code: null,
    error_message: null,
    embedding_model: "@cf/google/embeddinggemma-2",
    created_at: "2026-12-10T10:00:00+00:00",
    updated_at: "2026-12-10T10:00:00+00:00",
    ...overrides,
  };
}

export function citation(overrides: Partial<Citation> = {}): Citation {
  return {
    marker: 1,
    document_id: "a".repeat(64),
    filename: "ferry_facts.txt",
    page: null,
    chunk_id: `${"a".repeat(64)}:0`,
    chunk_index: 0,
    char_start: 0,
    char_end: 413,
    snippet: "The ferry crosses in 35 minutes.",
    distance: 0.17,
    ...overrides,
  };
}

export function response(overrides: Partial<ChatResponse> = {}): ChatResponse {
  return {
    status: "answered",
    request_id: "r1",
    answer: "The crossing takes 35 minutes [1].",
    citations: [citation()],
    invalid_citation_count: 0,
    truncated: false,
    context: { sources_used: 3, sources_dropped_for_budget: 0, searched_document_count: 3 },
    retrieval_diagnostics: {
      depth: 5, eligible_chunk_count: 3, expected_count: 3, candidates_requested: 3,
      candidates_returned: 3, dropped_invalid: 0, dropped_not_ready: 0, filtered_by_distance: 0,
      inconsistent_document_ids: [], warnings: [], truncated: false, truncation_causes: [],
      truncation_limitations: [],
    },
    model: { provider: "cloudflare", model: "@cf/meta/llama-3.3-70b-instruct-fp8-fast" },
    usage: null,
    timings_ms: { retrieval: 1, generation: 1, total: 2 },
    ...overrides,
  };
}
