import { expect, test } from "@playwright/test";

import { API, listDocuments, removeE2EDocuments } from "./helpers";

// Run AFTER `docker compose restart backend` (see docs/TESTING.md): documents uploaded by
// 01-workspace.spec.ts must still be ready and answerable. Then the suite cleans up only
// the documents it created, restoring the original library.
test.describe.configure({ mode: "serial" });

test("uploaded documents persist across a backend restart and still answer", async ({ page, request }) => {
  const docs = await listDocuments(request);
  for (const f of ["tallowmere_ferry_facts.txt", "kestrel_ferry_facts.txt"]) {
    expect(docs.find((d) => d.filename === f)?.status).toBe("ready");
  }
  await page.goto("/");
  await expect(page.getByText("Backend online")).toBeVisible();
  const responsePromise = page.waitForResponse((r) => r.url().endsWith("/api/chat"), { timeout: 90_000 });
  await page.getByLabel("Your question").fill("What is the adult fare on the Kestrel Sound ferry?");
  await page.getByRole("button", { name: "Send question" }).click();
  const body = await (await responsePromise).json();
  expect(body.status).toBe("answered");
  expect(body.answer).toMatch(/6/);
  expect(body.citations.some((c: { filename: string }) => c.filename === "kestrel_ferry_facts.txt")).toBe(true);
});

test("cleanup removes only the suite's documents", async ({ request }) => {
  const before = await listDocuments(request);
  const removed = await removeE2EDocuments(request);
  const after = await listDocuments(request);
  expect(after.length).toBe(before.length - removed);
  const gone = before.filter((d) => !after.some((a) => a.id === d.id));
  for (const d of gone) {
    expect((await request.get(`${API}/documents/${d.id}`)).status()).toBe(404);
  }
});
