import path from "node:path";

import type { APIRequestContext } from "@playwright/test";

export const API = process.env.E2E_API_URL ?? "http://localhost:8000/api";
export const FIXTURES = path.join(__dirname, "fixtures");
export const SCREENSHOTS = path.join(__dirname, "..", "..", "docs", "screenshots");
export const E2E_FILES = [
  "tallowmere_ferry_facts.txt",
  "kestrel_ferry_facts.txt",
  "ferry_operations_memo.txt",
];

type Doc = { id: string; filename: string; status: string };

export async function listDocuments(request: APIRequestContext): Promise<Doc[]> {
  const res = await request.get(`${API}/documents`);
  return (await res.json()).documents as Doc[];
}

/** Delete ONLY documents created by this suite (matched by fixture filename). */
export async function removeE2EDocuments(request: APIRequestContext): Promise<number> {
  const docs = await listDocuments(request);
  let removed = 0;
  for (const d of docs.filter((x) => E2E_FILES.includes(x.filename))) {
    const res = await request.delete(`${API}/documents/${d.id}`);
    if (res.status() === 204) removed++;
  }
  return removed;
}
