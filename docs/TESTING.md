# Testing DocuMind AI

## Layers

| Layer | Command | Network | What it covers |
|---|---|---|---|
| Backend unit and integration | `cd backend && pytest -q` | None (fake or mocked providers; real SQLite and Chroma in temp directories) | Configuration validation, streaming uploads, extraction, chunking, registry state machine, vector cleanup and recovery, retrieval isolation and diagnostics, citation grammar, prompt budget, injection escaping, provider error mapping, Compose isolation, evaluation code |
| Backend strict | `pytest -q -W error::DeprecationWarning` | None | Same suite with deprecation warnings treated as errors |
| Backend lint | `ruff check . && ruff format --check .` | None | Style and static checks |
| Retrieval evaluation | `python -m eval.runner --embedder fake` (plumbing) or `--embedder cloudflare` (live) | Live mode only | Hit@K, MRR, coverage, hard negatives, scope adherence and repeat stability ([backend/eval/README.md](../backend/eval/README.md)) |
| Frontend unit and component | `cd frontend && npm test` | None (`fetch` stubbed) | API-client contract, history builder, citation segmentation, file checks, error mapping, rendering of every chat status, evidence panel, library, delete confirmation |
| Frontend static | `npm run lint && npx tsc --noEmit && npm run build` | None | ESLint, strict TypeScript, production build |
| End-to-end | `npm run test:e2e` | **Live Cloudflare** | The real Docker stack in the locally installed Chrome |

## End-to-end procedure (live)
1. **Start the stack:** `docker compose up -d --build`, then wait until `http://localhost:8000/api/health/ready` returns `ready`.
2. **Main suite:** `cd frontend && npx playwright test e2e/01-workspace.spec.ts`. It runs 12 scenarios:
   - upload rejection of an invalid file;
   - three synthetic TXT uploads;
   - a grounded answer with citation inspection;
   - an unanswerable question;
   - a prompt-injection document;
   - a follow-up question with history;
   - document scope;
   - network failure;
   - backend offline;
   - deletion;
   - mobile layout.

   It writes screenshots to `docs/screenshots/`.
3. **Restart:** `docker compose restart backend`.
4. **Persistence suite:** `npx playwright test e2e/02-persistence.spec.ts`. It checks that uploads survived the restart and still answer, then deletes **only** the suite's documents. Any existing documents are never touched.

The suites make about 7 chat calls in total, about 190 Neurons as reported by Cloudflare in the recorded run. Fixture documents are fictional (`frontend/e2e/fixtures/`).

## Results recorded on 2026-12-10

| Check | Result |
|---|---|
| Backend pytest | 566 passed (normal and warnings-as-errors) |
| Ruff | Clean |
| Frontend Vitest | 30 passed |
| ESLint, `tsc` and build | Clean |
| Playwright | 12/12 and 2/2 passed against the live stack |
| Data safety | The original 7 documents and 14 vectors had identical IDs after the run, with no orphans |

## Answer-quality evaluation: public vs private data
- **Public (in the repository, runnable by anyone):** `backend/eval/datasets/answers_v1.yaml`, 50 cases on fictional documents: 26 on `sample_documents/` and 24 `JD-*` cases on the fictional job posting in `sample_documents/job_posting/`. From `backend/`:
  `python -m eval.answer_quality --check` and `python -m eval.answer_quality --selftest` (offline, no extra files; result on 2026-12-10: 50 checked, 0 skipped, 0 issues; gold 50/50, bad variants 90/90, flags 165/165).
- **Private (not published):** the original 24 `JD-*` cases were written against a real third-party job description. They live in `backend/eval/datasets/private/` (git-ignored) with the source document kept outside the repository.
- **Historical sections below** (from "P0 answer-quality changes" to "Final state") were all run **with the private cases**: every `JD-*` ID and every 45/50-case figure in them refers to the private real-document set, not to the public fictional posting.

## P0 answer-quality changes (2026-12-10, offline only)

| Check | Result |
|---|---|
| Backend pytest | 595 passed (566 original, 1 contract test updated for the additive `snippet_offset` field, 1 config test updated for the 1,024 default; 29 new) |
| Backend pytest, warnings as errors | 595 passed |
| Backend ruff, format | Clean |
| Frontend Vitest | 47 passed (30 original, unchanged; 17 new) |
| Frontend ESLint, `tsc`, production build | Clean |
| Answer-quality dataset `--check` (with the private job description) | 45 cases, 75 quotes verified verbatim, 105 facts traced, 34 absences verified, 0 issues |
| Answer-quality `--selftest` | Gold 45/45 pass, bad variants 80/80 rejected |
| Playwright end-to-end | **Not re-run** after P0 (needs live calls) |
| Live answer-quality evaluation | **Not run** |

## Live P0 answer-quality run (2026-12-10, before the prompt refinement)
45 questions, 45 calls, 3,195.3 Neurons, 0 failures, 0 truncated. Status correct 45/45. Human review found 4 unsupported claims (S-C05, S-U03, JD-D02, JD-M03), 2 omissions (JD-D02, JD-D08), frequent unnecessary gap lines and some duplication.

## P0 prompt refinement (2026-12-10, offline only)

| Check | Result |
|---|---|
| Backend pytest (normal and warnings as errors) | 617 passed |
| Backend ruff, format | Clean |
| Frontend Vitest / ESLint / `tsc` / build | 47 passed / clean / clean / clean |
| Compose (both configurations) | Valid |
| Dataset `--check` with the private job description | 50 cases, 83 quotes, 118 facts traced, 38 absences verified, 0 issues |
| `--selftest` | Gold 50/50; bad variants 90/90 rejected; quality-flag variants 85/85 detected |
| Re-scoring the saved live answers with the new scorer | 40/45 pass; the 4 human-found unsupported claims and the JD-D08 omission now fail automatically; 5 former false alarms now pass |
| Live run with the refined prompt | **Not run** |

## Live run with the refined prompt (2026-12-10)
50 questions, 50 calls, 3,672.0 Neurons. 47/50 passed automatically; status 50/50. Remaining human-found issues: JD-M03, S-U03, JD-R02, JD-C01 (mild), padding gap lines.

## Final prompt refinement (2026-12-10, offline only)

| Check | Result |
|---|---|
| Backend pytest (normal and warnings as errors) | 629 passed |
| Backend ruff, format | Clean |
| Frontend Vitest / ESLint / `tsc` / build | 47 passed / clean / clean / clean |
| Compose (both configurations) | Valid |
| Dataset `--check` with the private job description | 50 cases, 83 quotes, 119 facts traced, 39 absences, 0 issues |
| `--selftest` | Gold 50/50; bad variants 90/90 rejected; flag variants 165/165 detected |
| Re-scoring the second live run's answers | 46/50 pass; failures S-U03, JD-D08, JD-M03, JD-R02 (all human-confirmed) |
| Live run with the final prompt | **Not run** |

## Persistent chat history (2026-12-10)
- Vitest: 75 passed (47 earlier + 28 for history: storage, hook, menu, deleted-document citations, page-unload handling).
- Scripted browser check against the rebuilt frontend container (real Chrome; `/api/chat` intercepted in the browser, so **no model calls**; real document list): 12/12 — History button, save, survives reload, reopen, continue with bounded history, new conversation keeps old, delete one, failed question reopened and retried, unanswered question not saved, deleted-document citation label, clear needs confirmation, clear all. The first run found that a reload during a pending answer saved a false network error; fixed in `useChat.ts` and re-verified.
- Browser end-to-end suite (`npm run test:e2e`): **not re-run** (not approved at this stage).

## Live run with the final prompt (2026-12-10)
50 questions, 50 calls, 3,941.6 Neurons; data unchanged before and after (9 documents, 17 vectors, same IDs). Re-scored with the final scorer: 43/50 passed, 20 clean, status 48/50 (S-U01 and JD-U04 withheld as `ungrounded` instead of `NOT_FOUND`). Compared with the P0 refinement prompt on the same scorer (46/50 passed, 24 clean, status 50/50), the final refinement is **not an overall improvement**; see README, Evaluation.

## Final state (2026-12-10)
- Prompt: the final refinement was **reverted**; the active prompt is the P0 refinement (46/50 live), hash `91fb4b5a2088206d`, pinned by `test_prompt_is_the_live_validated_p0_refinement`. Backend rebuilt (`--no-deps backend`); running container reports the same hash.
- Backend pytest: 629 passed (normal and warnings as errors); ruff and format clean.
- Dataset check: 50 cases, 0 issues. Scorer self-test: 50/50 gold, 90/90 bad rejected, 165/165 flags.
- Frontend: 75 tests, lint, `tsc`, build clean (unchanged since the history work).
- Not re-run: browser end-to-end suite and screenshots (awaiting approval). No live calls after the reversion; the 46/50 result is from the earlier live run of this exact prompt.

## Public/private dataset split (2026-12-10, offline only)
- The 24 real job-description cases were moved to `backend/eval/datasets/private/` (git-ignored; an untouched copy of the pre-split dataset is kept there too) and replaced in the public dataset by 24 fictional cases with the same IDs and categories.
- Public `--check`: 50 checked, 0 skipped, 0 issues (84 quotes, 114 facts traced, 41 absences). Public `--selftest`: gold 50/50, bad variants 90/90, flags 165/165.
- Private set (with the original document, run locally): 24 checked, 0 issues; gold 24/24, bad variants 43/43, flags 76/76.
- Backend pytest: 632 passed (normal and warnings as errors); ruff and format clean.
- No live runs on the public fictional set yet; all live answer-quality figures above are historical, on the private set.

## Visual redesign of the frontend (2026-12-10, no live calls)
- Frontend Vitest: 145 passed; ESLint, `tsc` and the production build clean.
- One-off scripted browser check (real Chrome, a local production build on port 3001, every API call answered in the browser with mock data, so no backend or model calls): 188/188 checks across 1440, 1280, 1100, 1024, 900, 768, 430 and 375 px, plus keyboard focus, reduced motion, reduced transparency and high-contrast emulation. The script and screenshots were review material and are not in the repository.
- Browser end-to-end suite (`npm run test:e2e`) and the README screenshots were **not** re-run after the redesign.

## Current totals
| Suite | Result |
|---|---|
| Backend pytest (normal and warnings as errors) | 632 passed |
| Frontend Vitest | 145 passed |
| Answer-quality `--check` / `--selftest` (public dataset) | 50 checked, 0 issues / gold 50/50, bad 90/90, flags 165/165 |
| Browser end-to-end (Playwright) | 14 scenarios, last run before the visual redesign |
