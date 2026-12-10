# Retrieval evaluation

A reproducible evaluation of DocuMind's retrieval engine (Phase 2B). It covers retrieval only; there is no answer generation.

## Run

```bash
cd backend
python -m eval.runner --embedder fake                        # no network; pipeline check only
python -m eval.runner --embedder cloudflare                  # real figures (needs CLOUDFLARE_ACCOUNT_ID/TOKEN in env)
OPENAI_API_KEY=sk-... python -m eval.runner --embedder openai # real figures (optional provider)
python -m eval.runner --embedder openai --chunk-size 800 --overlap 120  # production chunking
python -m eval.runner --embedder openai --depth 50                      # internal depth
```

- **Isolation.** Each run ingests `sample_documents/` into a **new temporary data directory** and never touches the application's data. It uses the same `DocumentService` and `RetrievalService` code as the API.
- **Output.** Reports go to `eval/reports/<timestamp>-<embedder>/`, which is git-ignored:
  - `report.json` keeps full precision;
  - `report.md` rounds values for presentation only.
- **`openai` and `cloudflare` modes** refuse to run without their credentials in the environment. Credentials are never printed.
- **Injected transports.** In tests, `run(..., http_client=...)` injects a mock transport. Such runs are labelled `transport: injected` and `meaningful_quality_figures: false`, and their report says "Not a quality measurement". **Live Cloudflare runs were made on 2026-12-09:** Hit@5 0.972, MRR@20 0.863, scope adherence 1.0, with identical metrics across 3 repeats (see the main README, "Evaluation").

## Fake mode is not a quality measurement

`--embedder fake` uses a lexical bag-of-words hashing embedder. It runs without network and is fully deterministic. It shows that ingestion, retrieval, the dataset, the metrics and the scope rules all work. **Its numbers say nothing about retrieval quality**, and every fake report says so at the top. Only `openai` runs produce meaningful figures.

## Corpus (`sample_documents/`)

Eight original, **fictional** documents written for this project. Every organisation and product name in them is invented.

| File | Role |
|---|---|
| `larkspur_handbook.pdf` | Staff handbook, 8 pages. It is generated from `sources/handbook_pages.txt` by `python -m eval.build_corpus`, and the bytes are committed so its document ID stays stable. Pages 7 (visitor nights) and 8 (mileage) are hard negatives for the leave and allowance questions. |
| `larkspur_volunteer_guide.txt` | **Hard negative.** Volunteer rules that sound like the staff rules but differ: rest days instead of leave, a radio interval of two hours, no daily allowance, Birch Share instead of the Cedar Vault. |
| `larkspur_safety_bulletin.txt` | **Hard negative.** Glacier, radio and battery advice that overlaps the handbook's safety page. |
| `quillfen_sensor_faq.txt` | Product FAQ (current specifications) |
| `quillfen_release_notes.txt` | **Hard negative.** Firmware history that mentions battery estimates, pairing times and measurement intervals but describes past values. |
| `quillfen_gateway_spec.txt` | Gateway specification |
| `corrin_relay_spec.txt` | **Hard negative.** A competing gateway with the same section structure and different values (915 MHz, 32 sensors, 24 V, 60 requests per minute). |
| `marrowby_air_monitor_faq.txt` | **Confuser.** A different product whose FAQ uses similar wording. |

### Chunking profiles

| Profile | Chunk / overlap (tokens) | Corpus chunks | Used for |
|---|---|---|---|
| **Production** (application default, unchanged) | 800 / 120 | 15 | The application |
| **Evaluation** (`EVAL_CHUNK_SIZE`, `EVAL_CHUNK_OVERLAP` in `eval/dataset.py`) | 120 / 24 | **35** | Default for `eval.runner` and the anchor pins |

At the production defaults, the documents are so short that each becomes one or two chunks. Rank metrics then can't tell systems apart; Hit@5 would be close to trivial. The evaluation profile splits documents into passages of about 90 words, so a hard negative and the true evidence compete as separate candidates. **Results at the evaluation profile do not transfer directly to production chunking.** To measure production behaviour, run with `--chunk-size 800 --overlap 120`; the report labels which profile was used.

## Dataset (`datasets/retrieval_v1.jsonl`, 46 questions)

| Category | n | Purpose |
|---|---|---|
| single | 13 | One passage answers the question |
| multi | 7 | Needs two passages (on different pages or in different documents) |
| paraphrase | 7 | Reworded version of a `single` question (`paraphrase_of`), avoiding its key words |
| lexical | 4 | Wording copied from the text |
| scoped | 7 | `scope` restricts the documents searched. Two questions (q27, q44) have a scope that excludes the answer. |
| unanswerable | 8 | Absent from the corpus, off-topic, adversarial or vague |

There are 36 answerable questions, and 25 of them declare `hard_negatives`.

**Relevance is anchor-based.** A returned chunk is relevant to an expected item `{filename, page, anchor}` when:
- it comes from the same file (and the same page, for PDFs); and
- its text contains the anchor, with whitespace collapsed in both.

**Hard negatives.** A returned chunk is a hard negative when it comes from a declared file or page and is not relevant to any expected item. The loader rejects a hard negative that overlaps expected evidence.

### Pinned chunk IDs: generated, never hand-written
`expected_chunk_ids_eval` is produced by `python -m eval.pin_anchors`:
1. It ingests the corpus through the real `DocumentService` pipeline (extract, normalise, chunk, store) at the evaluation profile.
2. It reads the stored chunks back from Chroma.
3. It records every chunk that matches each anchor.

It fails if any anchor matches no chunk. `python -m eval.pin_anchors --check` only verifies. `tests/test_eval_runner.py` re-derives the pins from the pipeline and also checks that:
- every answer anchor occurs exactly once in its own document and in no other document;
- every declared hard negative exists as chunks and never contains the answer;
- the production chunking defaults are still 800/120.

A few anchors pin two chunks, because the 24-token overlap repeats the sentence in the next chunk. Either chunk counts as relevant.

## Metrics

A = the answerable questions. Ranks start at 1 and count positions in the list that was **actually returned**.

| Metric | Definition |
|---|---|
| Hit@K | Fraction of A with at least one relevant chunk in the top K |
| MRR@D | Mean over A of 1/rank of the first relevant chunk within the returned list (requested depth D). Counts 0 when none is returned. |
| Coverage@K | For each question, the fraction of its expected evidence items matched in the top K. Reported as the mean over A. |
| FullCoverage@K | Fraction of A with **every** expected item matched in the top K. This is the key metric for `multi` questions. |
| Scope adherence | Fraction of returned chunks that fall inside the requested scope. **Must be 1.0.** |
| HardNegAbove (`hard_negative_outranks_evidence`) | Among answerable questions with declared hard negatives, the fraction where a hard-negative chunk ranks above the first relevant chunk, or is returned when no relevant chunk is. **Lower is better.** |
| Latency | Nearest-rank p50, p95 and max of the embed, search and total timings, over every query × repeat |

**Depth honesty.** Every query records its requested depth, the depth actually returned, its eligible chunk count, `truncated`, `truncation_causes`, `truncation_limitations` and `warnings`.
- Hit@K is reported only for K values that were reachable: K ≤ D and K ≤ the deepest list actually returned.
- Runs with D > 20 (the public API limit) are labelled "internal depth".
- Results are never padded to D.

**Unanswerable questions** are left out of Hit, MRR and Coverage. Without a calibrated threshold there is no correct retrieval outcome to score, so only their rank-1 distance distribution is reported.

## Calibrating a distance threshold (not done; procedure only)

1. Run in `openai` mode. Compare the `rank1_distance` distributions for answerable and unanswerable questions in `report.json`.
2. List candidate thresholds with their trade-off: the share of unanswerable questions rejected against the share of answerable questions wrongly rejected.
3. Adopt a threshold through `RETRIEVAL_MAX_DISTANCE` only if the distributions separate clearly, and record the evidence in `docs/decisions.md`.

With 46 questions (8 + 2 scoped unanswerable), "insufficient data" is a likely and acceptable conclusion.

## Limitations

- The dataset and corpus are small and self-authored, so the statistics are weak and the wording may favour the corpus. With 36 answerable questions, one question moves Hit@K by about 2.8 percentage points. Differences of a few points are not meaningful.
- The hard negatives were designed by the same author as the questions, so they test anticipated confusions, not real-world ones.
- HNSW search is approximate. At this scale it is effectively exact; if it weren't, the report's diagnostics would show it.
- Fake-mode latency excludes the network round-trip for embeddings.

## Answer-quality evaluation (P0)

`python -m eval.answer_quality --check | --selftest | --live`. See the module docstring and `datasets/answers_v1.yaml`.
- **Offline modes** make no network calls. `--check` verifies the dataset against the real document text; `--selftest` verifies the scorer. Neither is a measurement of answer quality.
- **`--live`** needs `--max-calls` and `--max-neurons`, uses only documents already ready in the running backend (it never uploads or deletes), and writes `reports/<timestamp>-answers-live/report.json`. Automatic metrics are lexical; the report leaves human rubric fields blank.
- **Dataset:** 50 cases. 26 use the fictional `sample_documents/` corpus; the 24 `JD-*` cases use a fictional job posting written for this evaluation (`sample_documents/job_posting/aldermoor_junior_data_platform_engineer.txt`). They cover requirements vs responsibilities vs nice-to-haves, hiring stages, pay wording, permission scope and five unanswerable questions. Everything is in the repository, so a fresh clone runs `--check` and `--selftest` on all 50 cases with no extra files.
- **Private datasets:** a dataset built on a real, third-party document must not be published. Keep it in `eval/datasets/private/` (git-ignored) and run it with `--dataset eval/datasets/private/<file>.yaml --jd <document>`.
