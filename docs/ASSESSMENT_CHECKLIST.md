# Assessment checklist

## Submission requirements
| Requirement | Where it is answered | Status |
|---|---|---|
| Quick setup | README → [A. Quick setup](../README.md#a-quick-setup) | Done |
| Architecture overview | README → [B. Architecture](../README.md#b-architecture) (Mermaid diagram); [architecture.md](architecture.md) | Done |
| Productionise, scale, deploy on a hyper-scaler | README → [C](../README.md#c-productionisation-scaling-and-deployment) (AWS, GCP, Azure, Cloudflare) | Done |
| RAG/LLM approach and decisions | README → [D](../README.md#d-rag-and-llm-approach) | Done |
| Key technical decisions | README → [E](../README.md#e-key-technical-decisions) | Done |
| Engineering standards followed and deferred | README → [F](../README.md#f-engineering-standards) | Done |
| AI coding tools in development | README → [G](../README.md#g-ai-assisted-development) | Done |
| What I'd do differently with more time | README → [H](../README.md#h-what-id-do-differently-with-more-time) | Done |
| Screenshots | `docs/screenshots/` | Present, but they show the interface **before** the current visual design; new shot list in [DEMO_SCRIPT.md](DEMO_SCRIPT.md) |
| Video | Outline in [DEMO_SCRIPT.md](DEMO_SCRIPT.md) | **Not recorded yet** |
| GitHub repository | https://github.com/KirthikR/documind-ai | Published |

## Functionality and evidence
| Capability | Implementation | Evidence |
|---|---|---|
| Upload PDF and TXT, with validation | `backend/app/ingestion/`, `POST /api/documents`; library panel | Backend tests; end-to-end upload and invalid-file scenarios |
| Chunking and embeddings | Page-bounded 800/120-token chunks; EmbeddingGemma 2 (768-d) | Backend tests; live retrieval evaluation (Hit@5 0.972) |
| Storage and persistence | ChromaDB (vectors, chunk text) and SQLite registry on a named volume | End-to-end persistence after a restart |
| Grounded answers with citations | `backend/app/rag/`, Llama 3.3 70B; citations built by the server | Backend tests; end-to-end citation scenario; historical live answer-quality runs |
| Unanswerable questions | `not_found` status, no invented answer | End-to-end scenario; evaluation unanswerable cases |
| Prompt-injection handling | Delimited, escaped sources; citation gate; canary | Unit tests; end-to-end injection document (risk reduction, not a guarantee) |
| Conversation history | `lib/conversation.ts`, `lib/history.ts`, `useChat.ts`, `HistoryMenu.tsx` | Unit, hook and component tests; scripted browser check |
| Responsive, accessible UI | Desktop three panels, tablet evidence sheet, phone tab bar; reduced-motion, reduced-transparency and high-contrast support | Frontend tests; one-off scripted browser check with mocked API (script not in the repository) |
| Docker | `docker-compose.yml`, API bound to 127.0.0.1 | Compose isolation test |
| Tests | 632 backend, 145 frontend, 14 end-to-end scenarios | [TESTING.md](TESTING.md); end-to-end last run before the current visual design |
| Evaluation | Retrieval (46 questions) and answer quality (50 public questions on fictional documents) | [TESTING.md](TESTING.md); historical live results used private data, see README D.7 |
| Authentication, rate limiting | Not implemented | Disclosed in README (C and Known limitations) |
