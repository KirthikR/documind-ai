# Loom walkthrough outline (5–7 minutes)

> Status: **outline only; no video has been recorded.** The candidate records it. Use synthetic documents (`sample_documents/`, `frontend/e2e/fixtures/`); never show `.env`, terminals with secrets, or real personal documents.

| # | Time | Section | Show | Say (key points) |
|---|---|---|---|---|
| 1 | 0:00–0:40 | Problem and product | Workspace at `localhost:3000` | Option 1 "Chat with your docs"; answers only from your files, with citations; says "not found" instead of guessing |
| 2 | 0:40–1:30 | Upload and library | Drag in a sample file; Processing → Ready; metadata; invalid file rejected | Streaming upload, type/signature checks, page-bounded chunks, duplicate detection by content hash |
| 3 | 1:30–2:30 | Grounded answer | Ask a detailed question (e.g. "Compare the Quillfen Gateway and the Corrin Relay") | Structured Markdown answer, numbered citations, "Grounded in N sources" |
| 4 | 2:30–3:15 | Citation evidence | Click a citation; evidence card; "Show in library" | Citation details come from the server, not the model; excerpt = best-matching part of the passage; provenance ≠ proof |
| 5 | 3:15–3:45 | Unanswerable question | Ask "How much does a Quillfen Gateway cost?" | `NOT_FOUND` handling; no invented figures; injection document is treated as data |
| 6 | 3:45–4:30 | Persistent history | Ask a follow-up; reload; open History; reopen and continue; delete one | Saved in the browser only; bounded history sent to the server; clear-all with confirmation |
| 7 | 4:30–5:45 | Architecture and evaluation | README diagram; Evaluation tables | FastAPI + SQLite registry + Chroma + Workers AI; retrieval eval Hit@5 0.972; three historical live answer-quality runs (on private data, as the README explains), what improved and what regressed |
| 8 | 5:45–6:45 | Limitations and next steps | README Limitations / Productionisation | No auth/rate limiting, synchronous ingestion, browser-local history; GCP path; why caching was rejected |

Checklist before recording:
- [ ] Backend healthy, frontend rebuilt, sample documents Ready.
- [ ] Clear browser history in the app first so the demo starts clean (History → Clear history).
- [ ] Budget: about 6–10 live questions (~75 Neurons each).
- [ ] Close terminals and editors showing `.env` or tokens.

## Demo documents (all fictional, already in the repository)

| File | Why it's useful in the demo |
|---|---|
| `sample_documents/quillfen_gateway_spec.txt` | Detailed spec: radio, power, limits, API |
| `sample_documents/corrin_relay_spec.txt` | Same structure, different values: good comparison question |
| `sample_documents/quillfen_sensor_faq.txt` + `quillfen_release_notes.txt` | Current vs historical figures (18 vs 15 months) |
| `sample_documents/larkspur_handbook.pdf` | 8-page PDF: shows page numbers in citations |
| `sample_documents/larkspur_volunteer_guide.txt` | Staff-vs-volunteer contrast with the handbook |
| `frontend/e2e/fixtures/ferry_operations_memo.txt` | Contains a planted prompt-injection instruction; optional, to show it is treated as data |

Don't use the real job description or any personal document in the video or screenshots.

## Upload-and-test plan (run only after approval; it makes live calls)
1. Upload the 8 files at the top level of `sample_documents/` (plus the optional injection memo). Expect each to reach **Ready**; the 8 sample files produce 15 vectors in total.
2. Ask, in a fresh conversation:
   - "Compare the Quillfen Gateway and the Corrin Relay." (structured answer, two cited documents)
   - "Is a 15-month battery estimate current for the Quillfen sensor?" (current vs historical)
   - "What are the standard working hours for staff?" (PDF page citation)
   - "How much does a Quillfen Gateway cost?" (expect "Not found in your documents")
3. Click a citation (evidence panel), reload the page, reopen the conversation from **History**, and ask one follow-up.
4. Budget: about 6–10 questions, roughly 75 Neurons each.

## Screenshot shot list (replaces the current 8; capture from the real app only)

| File | Shows |
|---|---|
| `01-main-workspace.png` | Library with Ready documents, empty chat |
| `02-document-library.png` | Upload in progress / metadata / scope checkboxes |
| `03-grounded-answer.png` | Structured Markdown answer with citation chips |
| `04-citation-evidence.png` | Evidence card with page, excerpt and "Show in library" |
| `05-unanswerable.png` | "Not found in your documents" |
| `09-conversation-history.png` | History menu open with saved conversations |
| `06/07/08-mobile-*.png` | Mobile library, answer and evidence tabs |
