import { afterEach, describe, expect, it, vi } from "vitest";

import { response } from "@/test/fixtures";

import { api, ApiError } from "./api";

function mockFetch(status: number, body: unknown) {
  const fn = vi.fn(async () =>
    new Response(status === 204 ? null : JSON.stringify(body), {
      status,
      headers: { "Content-Type": "application/json" },
    }),
  );
  vi.stubGlobal("fetch", fn);
  return fn;
}

afterEach(() => vi.unstubAllGlobals());

describe("api client (contract with the FastAPI backend)", () => {
  it("POSTs chat requests as JSON to /api/chat", async () => {
    const fetchFn = mockFetch(200, response());
    const res = await api.chat({ question: "Q?", history: [], document_ids: ["a".repeat(64)] });
    expect(res.status).toBe("answered");
    const [url, init] = fetchFn.mock.calls[0] as unknown as [string, RequestInit];
    expect(url).toMatch(/\/api\/chat$/);
    expect(init.method).toBe("POST");
    expect(JSON.parse(init.body as string)).toEqual({
      question: "Q?",
      history: [],
      document_ids: ["a".repeat(64)],
    });
  });

  it("uploads multipart with a `file` field", async () => {
    const fetchFn = mockFetch(201, { id: "x", duplicate: false });
    await api.uploadDocument(new File(["hello"], "a.txt", { type: "text/plain" }));
    const [url, init] = fetchFn.mock.calls[0] as unknown as [string, RequestInit];
    expect(url).toMatch(/\/api\/documents$/);
    expect((init.body as FormData).get("file")).toBeInstanceOf(File);
  });

  it("raises ApiError with the backend's code and document_id", async () => {
    mockFetch(409, { error: { code: "document_not_ready", message: "not ready", document_id: "d1" } });
    await expect(api.chat({ question: "Q?" })).rejects.toMatchObject({
      status: 409,
      code: "document_not_ready",
      documentId: "d1",
    });
  });

  it("treats 204 as success and network failure as network_error", async () => {
    mockFetch(204, null);
    await expect(api.deleteDocument("a".repeat(64))).resolves.toBeUndefined();
    vi.stubGlobal("fetch", vi.fn(async () => {
      throw new TypeError("Failed to fetch");
    }));
    const err = await api.listDocuments().catch((e) => e);
    expect(err).toBeInstanceOf(ApiError);
    expect(err.code).toBe("network_error");
  });
});
