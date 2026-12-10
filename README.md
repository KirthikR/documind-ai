# DocuMind AI

DocuMind is a document question-answering app. You upload PDF and TXT files, ask questions in plain language, and get answers built only from those files, with numbered citations you can open to see the passage behind each claim. When the documents don't contain the answer, it says so instead of guessing.

It is my submission for the AI FDE assessment, **Option 1: "Chat With Your Docs"**. It runs locally with Docker Compose and uses Cloudflare Workers AI for embeddings and answers.

| Grounded answer | Citation evidence | Mobile |
|---|---|---|
| ![Grounded answer](docs/screenshots/03-grounded-answer.png) | ![Citation evidence](docs/screenshots/04-citation-evidence.png) | ![Mobile answer](docs/screenshots/07-mobile-answer.png) |

These screenshots were captured from the running app, with live models and synthetic documents. **They show an earlier version of the interface:** they predate the current visual design, the Markdown answer formatting and the conversation History menu. See [Known limitations](#known-limitations).

## Contents
- [What it does](#what-it-does)
- [A. Quick setup](#a-quick-setup)
- [B. Architecture](#b-architecture)
- [C. Productionisation, scaling and deployment](#c-productionisation-scaling-and-deployment)
- [D. RAG and LLM approach](#d-rag-and-llm-approach)
- [E. Key technical decisions](#e-key-technical-decisions)
- [F. Engineering standards](#f-engineering-standards)
- [G. AI-assisted development](#g-ai-assisted-development)
- [H. What I'd do differently with more time](#h-what-id-do-differently-with-more-time)
- [Testing](#testing) · [API](#api-reference) · [Known limitations](#known-limitations) · [Repository layout](#repository-layout)

Supporting documents: [docs/architecture.md](docs/architecture.md) (detailed design), [docs/TESTING.md](docs/TESTING.md) (test and evaluation log), [docs/ASSESSMENT_CHECKLIST.md](docs/ASSESSMENT_CHECKLIST.md), [docs/DEMO_SCRIPT.md](docs/DEMO_SCRIPT.md).

## What it does
1. **Upload** PDF or TXT files (up to 10 MB each). Each file is validated, split into page-bounded passages and indexed; the library shows Processing, then Ready (or Failed with the reason).
2. **Ask** a question, optionally limited to selected documents.
3. **Read** the answer. Every factual sentence carries a citation like `[1]`. If nothing relevant is found the app shows "Not found in your documents"; if the model's text can't be tied to a citation the answer is withheld rather than shown.
4. **Inspect** a citation to see the file, page, passage position and the matching excerpt.
5. **Follow up and continue later.** The model receives a bounded window of the conversation so far (up to the last 10 messages), but the document search embeds only the latest question; short follow-ups such as "what about the gateway?" are not rewritten into standalone search queries, so they work best when they name what they refer to. Conversations are saved in the browser (History menu: reopen, delete, clear).

The interface is a light, glass-style workspace: three panels on desktop, library and chat with a slide-over evidence sheet on tablets, and one panel with a bottom tab bar on phones. It respects reduced-motion, reduced-transparency and high-contrast settings.

Not implemented: user accounts, rate limiting, streaming answers, OCR for scanned PDFs, and summarisation or analytics features.

---

## A. Quick setup

### Prerequisites
- **Docker** with Docker Compose **2.24 or later** (the Compose file uses the `env_file` `path`/`required` form).
- A **Cloudflare account with Workers AI**. The free plan works (10,000 Neurons per day).
  - Account ID: Cloudflare dashboard → Workers AI → *Use REST API*.
  - API token: create one from the "Workers AI" template (Workers AI Read and Edit).
- Only for running without Docker or running the tests: **Python 3.12** (`requires-python = ">=3.12,<3.13"`) and **Node.js 20** (the frontend image uses `node:20-alpine`). The browser end-to-end tests also need **Google Chrome** installed (Playwright uses the `chrome` channel).

### Run with Docker
```bash
git clone <repository-url> documind-ai
cd documind-ai
cp .env.example .env
# edit .env: set CLOUDFLARE_ACCOUNT_ID and CLOUDFLARE_API_TOKEN (leave the provider settings as cloudflare)
docker compose up -d --build
```

| Service | URL | Notes |
|---|---|---|
| Frontend | http://localhost:3000 | Port set by `FRONTEND_PORT` (default 3000) |
| Backend API | http://localhost:8000/api | Bound to **127.0.0.1 only** (the API has no authentication); `BACKEND_PORT` changes it |

**Check that it is running:**
```bash
docker compose ps                                  # backend should show "(healthy)"
curl http://localhost:8000/api/health/ready        # {"status":"ready", ...}
```
Then open http://localhost:3000: the header should show **Backend online**. Upload a file from `sample_documents/` and ask a question about it.

**Stop:** `docker compose down`. Data (the SQLite registry and Chroma index) lives in the named volume `<project>_documind-data-cloudflare` (`documind-ai_documind-data-cloudflare` when cloned into a folder named `documind-ai`) and survives restarts. **Don't use `docker compose down -v`**: it deletes that volume.

### Configuration
All settings are read by the backend from `.env` and validated at startup; the process refuses to start with invalid settings and never echoes secret values. [.env.example](.env.example) lists every variable with comments. The ones most people need:

| Variable | Default | Purpose |
|---|---|---|
| `CLOUDFLARE_ACCOUNT_ID`, `CLOUDFLARE_API_TOKEN` | — | Required for the default provider |
| `EMBEDDING_PROVIDER`, `CHAT_PROVIDER` | `cloudflare` | `cloudflare` or `openai`; credentials for each selected provider are required |
| `CLOUDFLARE_EMBEDDING_MODEL`, `CLOUDFLARE_CHAT_MODEL` | `@cf/google/embeddinggemma-2`, `@cf/meta/llama-3.3-70b-instruct-fp8-fast` | Only EmbeddingGemma 2 is supported for Cloudflare embeddings (its prompt prefixes are model-specific) |
| `CHUNK_SIZE_TOKENS`, `CHUNK_OVERLAP_TOKENS` | 800, 120 | Chunking |
| `RETRIEVAL_TOP_K`, `CHAT_CONTEXT_CHUNKS` | 5, 5 | Search depth and passages sent to the model |
| `CHAT_MAX_CONTEXT_TOKENS`, `CHAT_MAX_PROMPT_TOKENS`, `CHAT_MAX_TOKENS` | 4000, 8000, 1024 | Token budgets |
| `MAX_UPLOAD_BYTES`, `MAX_PDF_PAGES`, `MAX_CHUNKS_PER_DOCUMENT` | 10 MB, 300, 2000 | Upload limits |
| `CORS_ALLOW_ORIGINS` | `http://localhost:3000` | Exact origins only |
| `NEXT_PUBLIC_API_BASE_URL` | `http://localhost:8000` | URL the **browser** uses for the API; baked in at frontend build time |

### Run without Docker (development)
```bash
# Terminal 1: backend
cd backend
python3.12 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
set -a; source ../.env; set +a
DATA_DIR=./data-cloudflare uvicorn app.main:create_app --factory --reload --port 8000

# Terminal 2: frontend
cd frontend
npm ci
echo "NEXT_PUBLIC_API_BASE_URL=http://localhost:8000" > .env.local
npm run dev                        # http://localhost:3000
```
Run the backend as a **single process** (no `--workers`): ingestion atomicity and startup recovery assume one process. `backend/data-*/` is git-ignored.

### Optional: OpenAI instead of Cloudflare
`docker-compose.openai.yml` switches the backend to OpenAI (`text-embedding-3-small`, `gpt-4o-mini`) and to a separate data volume, because vectors from different embedding models must never share an index (startup refuses a mismatch). That volume is declared `external`, so **on a new machine create it first**:
```bash
docker volume create documind-ai_documind-data
docker compose -f docker-compose.yml -f docker-compose.openai.yml up -d --build   # needs OPENAI_API_KEY in .env
```
The OpenAI path is implemented and unit-tested, but I could not verify it live (the account had no quota).

### Running the tests
See [Testing](#testing). In short, from the repository root:
```bash
(cd backend && source .venv/bin/activate && pytest -q)
(cd frontend && npm ci && npm test)
```

---

## B. Architecture

```mermaid
flowchart LR
    subgraph Browser["Browser · Next.js 16 / React 19 (port 3000)"]
        UI["Workspace UI<br/>library · chat · evidence"]
        LS[("localStorage<br/>conversation history")]
        UI --- LS
    end

    subgraph API["FastAPI backend · Python 3.12 (127.0.0.1:8000)"]
        direction TB
        subgraph Ingest["Ingestion: POST /api/documents"]
            direction TB
            UP["Stream upload, size limit, SHA-256,<br/>extension + MIME + signature check"]
            EX["Extract text<br/>PyMuPDF per page / strict UTF-8"]
            NM["Normalise<br/>NFC, ligatures, hyphenation"]
            CH["Chunk<br/>800 / 120 tokens, page-bounded,<br/>exact character offsets"]
            UP --> EX --> NM --> CH
        end
        subgraph Query["Question: POST /api/chat"]
            direction TB
            VQ["Validate question<br/>and bounded history"]
            RT["Scoped vector search over<br/>Ready documents only"]
            RK["Re-check hits against registry,<br/>rank by cosine distance"]
            PB["Build grounded prompt<br/>within token budget"]
            CV["Parse and validate citation markers,<br/>build citations server-side"]
            VQ --> RT --> RK --> PB
        end
        REG[("SQLite registry<br/>documents, metadata, states")]
        VEC[("ChromaDB<br/>768-d vectors + chunk text")]
    end

    subgraph CF["Cloudflare Workers AI"]
        EMB["EmbeddingGemma 2<br/>768 dimensions"]
        LLM["Llama 3.3 70B<br/>instruct fp8-fast"]
    end
    OAI["OpenAI (optional)<br/>text-embedding-3-small · gpt-4o-mini"]

    UI -- "upload" --> UP
    CH -- "passage embeddings" --> EMB
    CH --> REG
    EMB --> VEC
    UI -- "question + history" --> VQ
    VQ -- "query embedding" --> EMB
    RT --> VEC
    RK --> REG
    PB --> LLM
    LLM --> CV
    CV -- "answer, status, citations" --> UI
    EMB -.-> OAI
    LLM -.-> OAI
```

- **Ingestion** turns an upload into page-bounded chunks, embeds them, stores vectors and chunk text in Chroma and the document's metadata and state in SQLite; the document only becomes Ready (searchable) once both stores are consistent.
- **Answering** embeds the question, searches only Ready (and optionally selected) documents, re-checks every hit against the registry, and sends whole passages to the model inside a fixed token budget. The model returns text with marker numbers; the backend turns those into citations from its own chunk data.
- The dashed OpenAI link is an alternative provider behind the same interfaces, selected by configuration.

Code layout: `backend/app/` (`api/`, `ingestion/`, `stores/`, `retrieval/`, `rag/`, `services/`) and `frontend/src/` (`lib/`, `hooks/`, `components/`). [docs/architecture.md](docs/architecture.md) has the state machine, failure handling, budgets and frontend details.

---

## C. Productionisation, scaling and deployment

This is a **local, single-user** application. It is a reasonable base, not a production system. Below, "today" describes what exists; everything else is a proposal.

**What exists today that production would build on:** strict input validation, one error format with request IDs, structured JSON logs that exclude document and question text, provider calls with timeouts and retries (exponential backoff, `Retry-After` respected), a registry state machine with startup recovery and orphan-vector cleanup, a startup check that refuses a vector store built with a different embedding model, and a test suite plus offline evaluation checks.

### What would need to change
| Area | Today | Production direction and trade-offs |
|---|---|---|
| Authentication and authorisation | None; the API listens on loopback only | An identity provider (OIDC) in front of the app; every document, chunk and conversation carries an owner/tenant ID, and every query filters on it server-side. This is the first thing to add, because everything else assumes it |
| API security and rate limiting | Input validation, upload size/type checks, exact CORS origins | Per-user request and upload quotas, plus a WAF/rate limit at the edge. Quotas also cap model spend |
| Document storage and access | Originals are discarded after indexing; data in a local volume | Keep originals in object storage with per-tenant prefixes, encryption at rest, signed access and retention rules, so documents can be re-indexed and deleted on request |
| Ingestion | Synchronous inside the upload request, single process | Upload to object storage, put a job on a queue, and let workers parse, chunk and embed; the UI already polls the `processing` status. Parsing untrusted PDFs belongs in a sandboxed worker with CPU and time limits. Workers and the API then scale independently: API on request load, workers on queue depth and provider rate limits |
| Vectors and metadata | Embedded ChromaDB + SQLite (single writer) | Moving both into **PostgreSQL with pgvector** keeps the registry and vectors in one transactional store, so the current consistency logic gets simpler and managed backups and point-in-time recovery come for free. A dedicated vector service only makes sense if the corpus outgrows that. Changing the embedding model still means a full re-index |
| Model provider reliability | Timeouts and retries; no automatic fallback | Circuit breaking, a second provider or model as fallback, and per-tenant budgets. The provider interfaces already exist, but a fallback embedding model needs its own index |
| Caching | None (deliberately; see [E](#e-key-technical-decisions)) | Only once real traffic shows repeated questions: cache query embeddings by (model, normalised question). Cached answers would need invalidation on any document, scope or history change, so I'd be cautious there |
| Streaming | Not implemented; the full answer is returned after citation validation | Worth adding because detailed answers take several seconds. Stream the text, then send citations and the final status once validation finishes, replacing the text if the answer turns out to be ungrounded |
| Observability | JSON logs, request IDs, usage (tokens/Neurons) and timings per answer, readiness endpoint | Ship logs to a central store; add metrics (latency, error rate, token spend, `not_found`/`ungrounded` rates), OpenTelemetry traces across retrieval and generation, dashboards and alerts |
| Quality monitoring | Offline evaluation checks; capped manual live runs | Run the evaluation set in CI as a regression gate on prompt or model changes, sample live answers for human review, and track grounding rates over time |
| Secrets | `.env`, read only by the backend, never logged | A secret manager, separate credentials per environment, rotation |
| CI/CD | None (tests run locally) | Lint, tests and offline evaluation on every change; build images once, promote them through environments, and roll back by redeploying the previous image |
| Privacy and isolation | Single user; conversation history only in the browser | Tenant isolation in queries and storage paths, data-retention and deletion that removes originals, chunks, vectors and history together, and a decision on PyMuPDF's AGPL licence (or a replacement parser) |

### Deployment options
The same split applies on any provider: a **web frontend**, a **stateless API**, **ingestion workers**, a **queue**, **object storage**, **PostgreSQL with pgvector**, a **secret store**, and **logging/monitoring**, with the model provider called over HTTPS.

| Provider | Reasonable mapping | Trade-off |
|---|---|---|
| **GCP** | Cloud Run (frontend, API, workers) · Pub/Sub or Cloud Tasks · Cloud Storage · Cloud SQL for PostgreSQL + pgvector · Secret Manager · Identity Platform or IAP · Cloud Logging/Trace/Monitoring | The closest fit to the current containers; Cloud Run scales the API and workers separately with little operational work |
| **AWS** | ECS on Fargate (or App Runner) · SQS · S3 · RDS/Aurora PostgreSQL + pgvector · Secrets Manager · Cognito · WAF · CloudWatch and X-Ray | Mature and flexible, with more networking and IAM to set up yourself |
| **Azure** | Container Apps · Service Bus · Blob Storage · Azure Database for PostgreSQL + pgvector · Key Vault · Entra ID · Front Door/WAF · Azure Monitor/Application Insights | Similar shape to GCP; a natural choice if the organisation already uses Entra ID |
| **Cloudflare** | Pages or Workers for the frontend · Workers AI (already used) · R2 · Queues · Vectorize · Access | Keeps inference and storage on one network, but the FastAPI backend would have to be rewritten for Workers or kept on a container platform elsewhere, and Vectorize/D1 would replace the current Chroma/SQLite code |

I'd lean towards the GCP layout for a first deployment because it changes the least, but that is a starting point, not a requirement.

---

## D. RAG and LLM approach

### 1. Language model
- **Current:** Cloudflare Workers AI, `@cf/meta/llama-3.3-70b-instruct-fp8-fast` (24k-token context window), temperature 0, answers capped at 1,024 tokens. Called through Cloudflare's OpenAI-compatible endpoint.
- **Retained:** OpenAI `gpt-4o-mini`, selectable with `CHAT_PROVIDER=openai`. It is implemented and unit-tested but was never verified live.
- **Why Cloudflare:** I implemented OpenAI first, but the account had no quota when I tried to verify it live. Workers AI provides both an embedding model and a capable 70B instruction model on one account with a free daily allowance, which suited an assessment that needs to run cheaply and repeatably.
- **Trade-offs:** a hosted open-weight model is cheaper and avoids lock-in to one vendor's API, but its tokenizer isn't available locally (I budget with `cl100k_base` and a 25% margin), and answer quality is lower than the strongest commercial models. I did not benchmark other models against it.

### 2. Embeddings
- **Current:** `@cf/google/embeddinggemma-2`, **768 dimensions**, via Cloudflare's native endpoint. Passages are embedded as `title: none | text: …` and questions as `task: search result | query: …`, which is how this model expects documents and queries to be distinguished.
- **Why:** it is available on the same account, and in the retrieval evaluation (46 questions over the fictional corpus) it reached Hit@5 0.972 and MRR@20 0.863.
- **Trade-offs:** the prefixes are model-specific, so the configuration only allows this model for Cloudflare. Switching models (e.g. back to OpenAI's `text-embedding-3-small`) requires a separate index; startup refuses to open an index built with a different model or dimension.

### 3. Vector store and metadata
- **ChromaDB** (embedded, persistent, cosine distance) stores one vector per chunk together with the chunk text and its metadata (document, page, offsets), and does the similarity search.
- **SQLite** is the source of truth for documents: metadata, lifecycle state (`processing`, `ready`, `failed`, `deleting`), chunk counts, the embedding model used, and a flag for vectors that still need cleaning up.
- **Why two stores:** Chroma alone can't give transactional document states. Keeping state in SQLite lets the app answer only from fully indexed documents, recover after a crash, and remove orphaned vectors.
- **At production scale:** PostgreSQL with pgvector would hold both in one store (see [C](#c-productionisation-scaling-and-deployment)).

### 4. Orchestration
The pipeline is plain Python: ingest → embed → store; validate → embed → retrieve → re-check → prompt → generate → validate citations. I assessed LangChain and LangGraph and chose not to use them. The flow is short and linear, and the parts that matter most here (model-specific embedding prefixes, server-built citations, strict status rules, a whole-prompt token budget) would have been custom code inside a framework anyway. A framework would make sense if the flow grew into multi-step agents, tool use or many interchangeable retrievers.

### 5. Prompt and context management
- **Chunking:** 800-token windows with 120-token overlap (counted with `cl100k_base`), never crossing a page, with exact character offsets so citations point at real text.
- **Retrieval:** the top 5 passages by cosine distance, only from Ready documents (and the selected ones, if any). Every hit is re-checked against the registry; ties break deterministically. There is **no distance threshold**, because answerable and unanswerable questions had overlapping distances in the evaluation.
- **Budget:** whole passages are added in rank order until the context budget (4,000 tokens) or the whole-prompt budget (8,000 tokens, including system prompt and history) would be exceeded. Startup checks that `1.25 × prompt budget + answer budget` fits the model's context window.
- **Prompt:** one fixed system prompt asks the model to use only the numbered sources, cite each claim, reply exactly `NOT_FOUND` when the sources don't answer the question, answer directly and then give detail in proportion to the question (lists, or a table for comparisons), keep the source's own categories, and add a "Not stated in the documents:" line only for parts that are genuinely missing. Sources sit in delimited `<sources>` blocks after the conversation history.
- **History:** the browser sends at most the last 10 messages (2,000 characters each, 8,000 in total), with citation markers stripped; the server rejects anything outside those limits rather than truncating it.

### 6. Citations and guardrails
- **Citations:** the model only contributes marker numbers. A strict parser accepts `[n]` and `[n, m]` within the range of passages actually sent; anything else is removed and counted. The document, page, offsets and excerpt in each citation come from the backend's own chunk data.
- **Answer status:** no valid citation → `ungrounded` and the text is **withheld**; an exact `NOT_FOUND` → `not_found`; no documents or no search results → `no_documents`/`not_found` **without calling the model**.
- **Prompt injection (risk reduction, not prevention):** document text and history are treated as untrusted data; tag look-alikes are escaped so a document can't close its block; the client can't add a system message; the model has no tools; and a canary string detects verbatim leaks of the system prompt. In live tests a planted "system override" document was ignored, but that only shows it held for those cases.
- **Input validation:** uploads are checked while streaming (size), by extension, MIME type and file signature, plus page and chunk limits; questions and history are length-checked; every error uses one JSON shape with a stable code.
- **Limits:** a citation shows provenance (this passage was retrieved and given to the model), **not** that the sentence is faithful to it. The evidence excerpt is chosen by word overlap with the question and the citing sentence, which helps the reader but proves nothing.

### 7. Quality and evaluation
There are two evaluations, both in [backend/eval/](backend/eval/README.md).

**Retrieval evaluation (46 questions, fictional corpus, live):** Hit@1 0.806, Hit@3 0.889, Hit@5 0.972, MRR@20 0.863, scope adherence 1.0, identical across three repeats. It was run with a small evaluation chunking profile (120/24 tokens), not the production 800/120.

**Answer-quality evaluation (50 questions):**
- **Public dataset** ([answers_v1.yaml](backend/eval/datasets/answers_v1.yaml)): 26 questions on the fictional sample corpus and 24 (`JD-*`) on a fictional job posting written for this purpose ([sample_documents/job_posting/](sample_documents/job_posting/)). They cover detailed, multi-document, comparison, unanswerable and partly answerable questions, plus requirement-vs-responsibility distinctions and permission scope. Every expected fact is checked offline against the exact text the app extracts, and the "unanswerable" ones are checked to be genuinely absent. `--check` and `--selftest` run on a fresh clone with no extra files.
- **Scoring:** correctness (right status, all required facts, no forbidden claim) and, separately, quality flags (unnecessary or missing "Not stated" lines, repeated facts, citations attached to statements of absence, gap answers where `NOT_FOUND` was expected). Scoring is pattern-based, so every live run was also read by a person.

**Historical live results.** During development the 24 `JD-*` cases were written against a real third-party job description. Those cases and that document are kept private and are **not** in this repository. All live answer-quality runs used them, so the table below is historical and **was not measured on the public fictional set**, which has only been verified offline.

| Prompt version | Questions | Passed | No flags | Correct status | Forbidden claims | Neurons |
|---|---|---|---|---|---|---|
| Structured answers (P0) | 45 | 40 | 12 | 45/45 | 4 | 3,195 |
| P0 refinement (**current prompt**) | 50 | **46** | **24** | **50/50** | 3 | 3,672 |
| Stricter refinement (reverted) | 50 | 43 | 20 | 48/50 | 4 | 3,942 |

What these runs showed: the structured prompt fixed one-sentence answers; the first refinement removed most unsupported inferences; a stricter follow-up made two unanswerable questions come back withheld instead of `NOT_FOUND`, so I reverted it. The current prompt is pinned by a test (SHA-256 prefix `91fb4b5a2088206d`). Remaining weaknesses: unnecessary "Not stated" lines (15–17 per 50), facts repeated in a paragraph and then a list, one omitted list item and one permission over-generalised to other hiring stages (both private-set cases), and one sample-corpus case (S-U03) still asserting something the source doesn't say. No run produced invalid citations, truncated answers or invented figures, and no answerable question was refused.

**Limits:** one human reviewer, self-written questions, pattern-based scoring, one run per question, and production chunking not evaluated live.

### 8. Observability
What exists:
- JSON log lines with a request ID on every record (also returned in the `X-Request-ID` header).
- One log record per answer with status, whether the model was called, citation counts, prompt and completion tokens, Cloudflare Neurons and timings. Document text, questions and answers are never logged; HTTP client loggers are kept at WARNING because request URLs contain the account ID.
- Every chat response includes `usage`, `timings_ms` and retrieval diagnostics (candidate counts, dropped hits, warnings).
- `GET /api/health/ready` checks configuration, SQLite, Chroma and the temp directory, and reports the vector-cleanup backlog.

What is missing: a metrics system, tracing, dashboards and alerting. Logs go to stdout only.

---

## E. Key technical decisions

| Decision | Problem it addressed | Chosen approach | Trade-off |
|---|---|---|---|
| Server-validated citations | A model can invent or misnumber references | The model returns marker numbers only; citation details come from retrieved chunks; no valid citation means the answer is withheld | Users sometimes see "withheld" instead of a partly correct answer; provenance is checked, faithfulness isn't |
| SQLite registry beside ChromaDB | Partial ingestion and failed deletes could leave the index inconsistent | Document state machine in SQLite, vectors in Chroma, recovery and cleanup at startup | Two stores to keep in step; single writer |
| Page-bounded chunks with exact offsets | Citations need to point at a real page and passage | 800/120-token windows that never cross a page | Short pages produce small chunks; long passages may be split |
| No relevance threshold | A distance cut-off would reject real questions | Always send the top passages and let the model answer `NOT_FOUND` | One model call is spent on questions the documents can't answer |
| Reject, never truncate, history | Silent truncation can change what a follow-up means | The client builds a compliant window; the server returns 422 otherwise | The client has to manage the limits |
| Cloudflare as default provider | OpenAI quota was unavailable; costs needed to stay low | Workers AI for both models; OpenAI kept behind the same interfaces | OpenAI path not verified live |
| Prompt chosen by measurement | Prompt changes can quietly make things worse | Capped live evaluation runs; reverted the variant that scored worse; prompt pinned by a test | Live runs cost Neurons and need human review |
| Browser-local conversation history | Reloading lost conversations | Versioned `localStorage` with limits and safe handling of bad data | No sync across devices; stored excerpts stay in the browser until cleared |
| No application-level caching | Single user, low volume; caching answers risks staleness | None | Repeated questions cost a model call each time |
| Public vs private evaluation data | A real job description can't be published | Real cases kept private; fictional posting with the same case structure published | Historical live results don't apply directly to the public set |

### Why I made these decisions
**1. Custom RAG pipeline instead of LangChain/LangGraph**

I chose to implement the RAG pipeline directly in Python rather than introducing LangChain or LangGraph. The application has a relatively straightforward retrieval and generation workflow, so a custom implementation gave me direct control over document processing, chunking, embedding, retrieval, context construction and citation validation. It also kept the dependencies and abstractions smaller, making the pipeline easier to understand, debug and test.

**2. Separating ChromaDB and SQLite responsibilities**

I used ChromaDB for vector storage and similarity search (it also stores each chunk's text), while SQLite manages document metadata and lifecycle state. This separation gives each component a clear responsibility: SQLite acts as the source of truth for document state, while ChromaDB handles semantic retrieval. I also implemented cleanup and recovery handling to keep the two stores consistent when document operations fail.

**3. Server-validated citations**

I decided not to trust citation references generated by the language model. Instead, the backend validates citation markers and constructs citation metadata from the retrieved source chunks. This makes citations traceable to actual stored evidence and prevents the frontend from blindly accepting references supplied by the model. It improves citation integrity, although it does not by itself guarantee that every generated statement is semantically supported by its citation.

---

## F. Engineering standards

I followed these engineering standards throughout the development of DocuMind AI:

1. **Testing before completion:** I treated a feature as complete only after testing its functionality. I used backend unit and integration tests, frontend tests, and Docker-based verification.
2. **Protecting existing behaviour:** I kept changes focused on the approved scope and avoided unnecessary modifications that could introduce regressions.
3. **Input validation and error handling:** I used structured validation, clear API error responses and defensive handling of invalid inputs and failure scenarios.
4. **Reviewing AI-generated code:** I treated AI-generated code as a proposal rather than an unquestionable solution. I reviewed changes, checked assumptions and ran tests before accepting them.
5. **Secrets and configuration management:** I kept environment-specific configuration outside application source code and provided an example environment file without real credentials.
6. **Git change review:** I reviewed file changes and diffs before considering commits or pushes, with the intention of keeping changes limited to the approved scope.
7. **Documenting limitations:** I documented known gaps and unfinished production requirements rather than presenting the application as production-ready.

**Standards deliberately deferred:** Given the assessment timeframe, I did not implement authentication, rate limiting, distributed ingestion workers, streaming responses, full metrics and tracing, or automated backup and recovery. These are documented as future productionisation work rather than claimed as completed features.

Other gaps worth stating plainly: there is no CI pipeline, no pre-commit hooks and no coverage threshold; tests and checks are run locally. The browser end-to-end suite was last run before the current visual design (the redesign was checked with unit tests and a one-off scripted browser run against mocked API responses, whose script is not part of the repository). Answer quality was reviewed by one person. `npm audit` reports advisories in the development-only test runner (Vitest 3); runtime dependencies are clean.

---

## G. AI-assisted development

I used Cursor with Claude Code as my primary AI-assisted development environment throughout DocuMind AI.

I treated Claude Code as a development assistant rather than allowing it to make unrestricted decisions. My workflow included:

1. **Giving explicit instructions:** I provided detailed prompts defining the task, expected behaviour, files within scope, restrictions and required tests.
2. **Reviewing generated changes:** I reviewed proposed code changes instead of accepting them blindly, checking whether they matched the intended architecture and existing behaviour.
3. **Test-driven verification:** I asked Claude to run relevant tests and development checks, then reviewed the results before considering a change complete.
4. **Investigating failures:** When tests failed, I asked Claude to investigate the underlying cause rather than simply suppressing the failure or weakening the assertion.
5. **Rejecting unsuitable changes:** When an implementation introduced regressions or was worse than the previous approach, I rejected or reverted it instead of keeping it just because AI had generated it.

**My approach to AI coding assistants:**

- **Do:** give clear scope, constraints and acceptance criteria.
- **Do:** review diffs, test results and technical assumptions.
- **Do:** ask for root-cause analysis when something fails.
- **Don't:** trust generated code without verification.
- **Don't:** allow unrelated changes or unnecessary refactoring.
- **Don't:** hide failures by weakening tests or removing assertions.

My goal was to use AI to improve development speed while keeping technical decisions, review and acceptance under my control.

**Disclosure:** AI tools assisted with implementation and helped draft, structure and polish this documentation. I reviewed the technical decisions, verified the changes and take responsibility for the final submission.

Examples from this project where that review changed the outcome:
- An investigation into short answers traced them to one line in the system prompt, not to the token limit, which is why the fix was a prompt change rather than a bigger budget.
- Human review of the first live evaluation found keyword false positives and unsupported claims the scorer had missed; the scorer and dataset were corrected before the next run.
- A browser check of the conversation history found that reloading during a pending answer saved it as a failed question; that was fixed and re-checked.
- A stricter prompt refinement scored worse in a live run and was reverted.
- Before publication, evaluation cases built on a real third-party document were moved out of the public repository and replaced with fictional ones.

---

## H. What I'd do differently with more time

With more time, I would focus on RAG retrieval and answer quality. Everything the model writes depends on the handful of passages it receives, and the citation checks only prove that an answer came from those passages, not that they were the best ones to use. The evaluation results show where that matters.

**What the evidence shows today**
- The retrieval evaluation finds the right passage in the top five for 97% of questions, but in the top position for only 81%, and in 4 of 25 hard-negative cases a near-miss document ranked above the real evidence. Ranking uses raw cosine distance only, and I couldn't use a distance threshold because answerable and unanswerable questions overlapped.
- Search uses only the current question, so a follow-up such as "what about the gateway?" is retrieved without the conversation's context.
- The historical answer-quality runs had no invented figures or invalid citations, but the answers still added unnecessary "Not stated" lines, repeated facts, and in a few cases stated something more broadly than the source did.
- The evidence behind these numbers is limited: the retrieval evaluation used a smaller chunk size than the app does, the public fictional answer set has only been checked offline, and one person reviewed the answers.

**What I would do first**
1. Get a current baseline: run both evaluations with the production chunking (800/120) and run the public answer set live, so every later change is measured against the same data.
2. Improve ranking and test it against the hard negatives: combine keyword search with the vector search (SQLite's full-text search is one option, since SQLite is already part of the stack), then try a reranker, and keep a change only if Hit@1 and the hard-negative results improve without hurting the rest.
3. Use the conversation for follow-up questions, by rewriting short follow-ups into standalone queries before searching.
4. Handle incomplete and conflicting evidence more deliberately: make partial answers say clearly what is missing, show both sides when sources disagree, and avoid stretching what a source says.
5. Make the evaluation harder and less dependent on me: more questions with misleading or near-duplicate evidence, some written by someone else, and a second reviewer for the answers.

---

## Testing
From the repository root:
```bash
# Backend: lint, format, tests (providers are faked; no network)
(cd backend && source .venv/bin/activate && ruff check . && ruff format --check . && pytest -q && pytest -q -W error::DeprecationWarning)

# Offline evaluation checks (no network, no extra files)
(cd backend && source .venv/bin/activate && python -m eval.answer_quality --check && python -m eval.answer_quality --selftest && python -m eval.runner --embedder fake)

# Frontend: lint, types, unit/component tests, production build
(cd frontend && npm ci && npm run lint && npx tsc --noEmit && npm test && npm run build)

# Browser end-to-end tests against the running Docker stack (makes LIVE Cloudflare calls, about 190 Neurons;
# needs Google Chrome; deletes only the fixture files it uploads)
(cd frontend && npm run test:e2e -- e2e/01-workspace.spec.ts)
docker compose restart backend && (cd frontend && npm run test:e2e -- e2e/02-persistence.spec.ts)
```

| Suite | Count (last run) | Covers |
|---|---|---|
| Backend (pytest) | 632 passed | Configuration, upload streaming, extraction, chunking, registry state machine, cleanup and recovery, retrieval isolation, ranking, citation grammar, prompt budgets, injection escaping, provider errors, evaluation code |
| Frontend (Vitest) | 145 passed | API client, Markdown safety, citations, chat statuses, history storage, library, evidence panel, responsive shell, keyboard and focus behaviour |
| Browser end-to-end (Playwright) | 14 scenarios, last run **before the current visual design** | Upload, invalid file, grounded answer and citations, unanswerable question, injection document, follow-up, scope, network failure, backend offline, deletion, mobile layout, persistence across restart |

`python -m eval.runner --embedder fake` only checks the evaluation plumbing; its numbers are not quality figures. More detail is in [docs/TESTING.md](docs/TESTING.md).

## API reference
All routes are under `/api`. Errors share one shape, `{"error": {"code", "message", "document_id"?}}`, and every response carries `X-Request-ID`.

| Method and path | Purpose |
|---|---|
| `GET /health/live`, `GET /health/ready` | Liveness; readiness of configuration, SQLite, Chroma and temp storage |
| `POST /documents` | Multipart `file`; `201` when indexed, `200` with `duplicate: true` for identical content |
| `GET /documents`, `GET /documents/{id}` | List documents; get one (`id` is the content's SHA-256) |
| `DELETE /documents/{id}` | `204`; removes the registry entry and its vectors |
| `POST /retrieval/search` | Evidence only: ranked passages with distances and diagnostics |
| `POST /chat` | `{question, history?, document_ids?, top_k?}` → `{status, answer, citations, truncated, context, retrieval_diagnostics, model, usage, timings_ms, …}` |

Error codes by status: 400 `invalid_multipart`, `missing_file` · 404 `not_found` · 409 `ingestion_in_progress`, `deletion_in_progress`, `document_not_ready` · 413 `file_too_large` · 415 `unsupported_file_type` · 422 `invalid_file`, `encrypted_pdf`, `too_many_pages`, `no_extractable_text`, `too_many_chunks`, `invalid_query`, `invalid_history`, `validation_error` · 502 `embedding_*`/`chat_*` provider errors · 503 `vector_store_unavailable` (with `Retry-After`).

## Known limitations
- **No authentication or rate limiting**; the API is only reachable from the local machine.
- **Synchronous ingestion in a single process**; large PDFs (up to the 300-page limit) haven't been timed, and PDF parsing runs in-process without a time limit.
- **No streaming**; detailed answers take several seconds.
- **Cost:** answers in the evaluation cost about 45–130 Neurons each (about 75 on average), so the free 10,000 Neurons per day allow roughly 130 answers.
- **Retrieval** embeds only the latest question. The conversation is sent to the model as context, but it isn't used to rewrite follow-ups into standalone search queries, so a vague follow-up can retrieve the wrong passages.
- **Citations** are passage-level; TXT files have no page numbers; a bracketed number such as `[2023]` in an answer is treated as a citation marker and removed.
- **Conversation history** is stored per browser, isn't synchronised and holds answer text and excerpts until cleared.
- **OCR, document viewer and summarisation** are not built.
- **Not verified:** the OpenAI provider live; there is no backup or restore procedure for the Docker volumes.
- **Screenshots and end-to-end tests** predate the current visual design.
- **Licence:** PyMuPDF is AGPL-3.0, which needs a decision before any commercial distribution.

## Repository layout
```
backend/            FastAPI app (app/), tests (tests/), evaluation (eval/), Dockerfile
frontend/           Next.js app (src/), unit tests (*.test.ts[x]), Playwright tests (e2e/), Dockerfile
docs/               architecture.md, TESTING.md, ASSESSMENT_CHECKLIST.md, DEMO_SCRIPT.md, screenshots/
sample_documents/   fictional documents for trying the app and for the evaluations
docker-compose.yml  default stack (Cloudflare) · docker-compose.openai.yml: optional OpenAI override
```
