# Testing DocuMind AI

## How to run the tests
From the repository root:

| Layer | Command | Network | What it covers |
|---|---|---|---|
| Backend unit and integration | `cd backend && pytest -q` | None (fake or mocked providers; real SQLite and Chroma in temp directories) | Configuration validation, streaming uploads, extraction, chunking, registry state machine, vector cleanup and recovery, retrieval isolation and diagnostics, citation grammar, prompt budget, injection escaping, provider error mapping, Compose isolation, evaluation code |
| Backend strict | `pytest -q -W error::DeprecationWarning` | None | Same suite with deprecation warnings treated as errors |
| Backend lint | `ruff check . && ruff format --check .` | None | Style and static checks |
| Answer-quality dataset and scorer | `python -m eval.answer_quality --check` and `--selftest` (from `backend/`) | None | Every expected fact is traced to the exact source text; unanswerable questions are confirmed absent; the scorer separates correct from wrong answers |
| Retrieval evaluation | `python -m eval.runner --embedder fake` (plumbing) or `--embedder cloudflare` (live) | Live mode only | Hit@K, MRR, coverage, hard negatives, scope adherence and repeat stability ([backend/eval/README.md](../backend/eval/README.md)) |
| Frontend unit and component | `cd frontend && npm test` | None (`fetch` stubbed) | API client, history builder and storage, citation segmentation, Markdown safety, file checks, error mapping, every chat status, evidence panel, library, responsive shell, keyboard and focus behaviour |
| Frontend static | `npm run lint && npx tsc --noEmit && npm run build` | None | ESLint, strict TypeScript, production build |
| End-to-end | `npm run test:e2e` | **Live Cloudflare** | The real Docker stack in the locally installed Chrome |

## Latest verified results
| Suite | Result |
|---|---|
| Backend pytest (normal and warnings as errors) | 632 passed |
| Ruff lint and format | Clean |
| Answer-quality `--check` (public dataset) | 50 checked, 0 skipped, 0 issues (84 quotes, 114 facts traced, 41 absences) |
| Answer-quality `--selftest` (public dataset) | Gold 50/50, bad variants 90/90, quality flags 165/165 |
| Frontend Vitest | 145 passed |
| ESLint, `tsc`, production build | Clean |
| Browser end-to-end (Playwright) | 12/12 and 2/2 passed against the live stack, **last run before the visual redesign** |

## End-to-end procedure (live)
1. **Start the stack:** `docker compose up -d --build`, then wait until `http://localhost:8000/api/health/ready` returns `ready`.
2. **Main suite:** `cd frontend && npx playwright test e2e/01-workspace.spec.ts`. It runs 12 scenarios: an invalid-file rejection, three synthetic TXT uploads, a grounded answer with citation inspection, an unanswerable question, a prompt-injection document, a follow-up question with history, document scope, network failure, backend offline, deletion and mobile layout. It writes screenshots to `docs/screenshots/`.
3. **Restart:** `docker compose restart backend`.
4. **Persistence suite:** `npx playwright test e2e/02-persistence.spec.ts`. It checks that uploads survived the restart and still answer, then deletes **only** the suite's own documents.

The suites make about 7 chat calls in total (about 190 Neurons in the recorded run). Fixture documents are fictional (`frontend/e2e/fixtures/`).

## Answer-quality evaluation: public vs private data
- **Public (runnable by anyone):** `backend/eval/datasets/answers_v1.yaml`, 50 cases on fictional documents: 26 on `sample_documents/` and 24 `JD-*` cases on the fictional job posting in `sample_documents/job_posting/`. `--check` and `--selftest` need no extra files.
- **Private (not published):** the original 24 `JD-*` cases were written against a real third-party job description. They are kept in `backend/eval/datasets/private/` (git-ignored), with the source document outside the repository.
- **All live answer-quality results below were measured with the private cases.** Every `JD-*` ID and every 45- or 50-case live figure in the history refers to the private set. The public fictional set has only been verified offline.

## Development history
All entries are from 2026-12-10.

**Initial end-to-end run (before the answer-quality work).** Backend 566 passed, frontend 30 passed, Playwright 12/12 and 2/2 against the live stack. The 7 documents and 14 vectors that existed before the run had identical IDs afterwards, with no orphans.

**Answer-quality work (private dataset):**

| Step | Offline checks | Live result |
|---|---|---|
| Structured answers (P0) | Backend 595, frontend 47; dataset 45 cases, 0 issues; self-test 45/45 gold, 80/80 bad | 45 questions, 3,195.3 Neurons, status 45/45. Human review: 4 unsupported claims, 2 omissions, unnecessary gap lines, some duplication |
| P0 refinement | Backend 617; dataset 50 cases, 0 issues; self-test 50/50, 90/90, flags 85/85. Re-scoring the first run's answers: 40/45, with the human-found problems now failing automatically | 50 questions, 3,672.0 Neurons, status 50/50; 46/50 with the final scorer |
| Stricter refinement | Backend 629; self-test 50/50, 90/90, flags 165/165 | 50 questions, 3,941.6 Neurons; 43/50, status 48/50 (two unanswerable questions withheld instead of `NOT_FOUND`). Not an improvement, so it was **reverted** |

The active prompt is the P0 refinement (SHA-256 prefix `91fb4b5a2088206d`), pinned by `test_prompt_is_the_live_validated_p0_refinement`. Data was unchanged before and after each live run.

**Persistent chat history.** Frontend 75 passed (28 new tests for storage, hook, menu, deleted-document citations and page unload). A scripted browser check against the rebuilt container (real Chrome; chat requests answered in the browser, so no model calls) passed 12/12. Its first run found that reloading during a pending answer saved a false network error; that was fixed in `useChat.ts` and re-checked.

**Public/private dataset split.** The 24 real job-description cases moved to the private folder and were replaced by fictional cases with the same IDs and categories. Public `--check` 50/0/0, `--selftest` 50/90/165; private set (with the original document, run locally) 24 checked, 0 issues; backend 632 passed.

**Visual redesign of the frontend.** Frontend 145 passed; ESLint, `tsc` and the build clean. A one-off scripted browser check (real Chrome, a local production build on port 3001, every API call answered in the browser with mock data, so no backend or model calls) passed 188/188 checks across 1440, 1280, 1100, 1024, 900, 768, 430 and 375 px, plus keyboard focus, reduced motion, reduced transparency and high-contrast emulation. That script and its screenshots were review material and are not in the repository. The browser end-to-end suite and the README screenshots were not re-run after the redesign.
