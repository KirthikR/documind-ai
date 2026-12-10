"""Reproducible retrieval evaluation.

    python -m eval.runner --embedder fake                     # pipeline check, no network
    OPENAI_API_KEY=... python -m eval.runner --embedder openai  # real retrieval-quality run

The runner ingests ``sample_documents/`` into a fresh temporary data directory (never the
application's data) through ``DocumentService`` and queries through ``RetrievalService``:
the same code paths the API uses. It writes ``report.json`` (full precision) and
``report.md`` (rounded for presentation).

* ``fake`` mode uses a lexical bag-of-words stand-in embedder. Its numbers say nothing
  about retrieval quality; they only prove the pipeline, dataset and scope rules work.
* ``openai`` mode is the only source of meaningful figures.
* ``--depth`` may exceed the public API limit (20) up to RETRIEVAL_MAX_DEPTH; such runs
  are labelled "internal depth". Every query records the depth actually returned.
"""

import argparse
import hashlib
import json
import math
import os
import platform
import re
import sys
import tempfile
import time
from collections.abc import Sequence
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path

import httpx

from app.config import PUBLIC_MAX_TOP_K, Settings
from app.ingestion.tokenizer import get_tokenizer
from app.ingestion.upload import ReceivedFile
from app.logging_config import configure_logging
from app.retrieval.service import RetrievalService
from app.services.document_service import DocumentService
from app.services.embeddings import Embedder, SymmetricEmbedder, build_embedder
from app.stores.registry import SQLiteRegistry
from app.stores.vector_store import ChromaVectorStore
from eval.dataset import (
    CORPUS_DIR,
    CORPUS_FILES,
    DEFAULT_DATASET,
    EVAL_CHUNK_OVERLAP,
    EVAL_CHUNK_SIZE,
    PRODUCTION_CHUNK_OVERLAP,
    PRODUCTION_CHUNK_SIZE,
    Question,
    anchor_chunk_ids,
    chunk_matches,
    is_hard_negative,
    load_dataset,
)
from eval.diagnostics import (
    RecordingEmbedder,
    classify_origin,
    compare_rankings,
    compare_vectors,
    metric_variation,
    summarise_stability,
)
from eval.metrics import (
    QueryOutcome,
    distribution,
    first_relevant_rank,
    full_coverage_at_k,
    hard_negative_outranks,
    hit_at_k,
    latency_summary,
    mean_coverage_at_k,
    mrr,
    scope_adherence,
)

FAKE_DIMS = 256
K_VALUES = (1, 3, 5, 10, 20, 50)


class LexicalFakeEmbedder(SymmetricEmbedder):
    """Deterministic bag-of-words hashing embedder. NOT a semantic model."""

    model = "lexical-fake (not semantic)"

    def __init__(self, dimensions: int = FAKE_DIMS) -> None:
        self.dimensions = dimensions

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        out = []
        for text in texts:
            vec = [0.0] * self.dimensions
            for word in re.findall(r"[a-z0-9]+", text.lower()):
                h = int.from_bytes(hashlib.sha256(word.encode()).digest()[:4], "big")
                vec[h % self.dimensions] += 1.0
            norm = math.sqrt(sum(v * v for v in vec)) or 1.0
            out.append(
                [v / norm for v in vec] if any(vec) else [1.0] + [0.0] * (self.dimensions - 1)
            )
        return out


def _settings(
    data_dir: Path,
    *,
    api_key: str | None = None,
    dims: int = 1536,
    chunk_size: int,
    overlap: int,
    provider: str = "openai",
    cloudflare_account_id: str | None = None,
    cloudflare_api_token: str | None = None,
) -> Settings:
    """Explicit settings for an isolated evaluation run (init values override the env)."""
    values: dict[str, object] = {
        "embedding_provider": provider,
        # D6 validates the chat provider's credentials; the runner never chats, so the
        # chat provider simply mirrors the embedding provider it already has keys for.
        "chat_provider": provider,
        "data_dir": data_dir,
        "chunk_size_tokens": chunk_size,
        "chunk_overlap_tokens": overlap,
        "log_level": "WARNING",
    }
    if provider == "cloudflare":
        values["cloudflare_account_id"] = cloudflare_account_id
        values["cloudflare_api_token"] = cloudflare_api_token
    else:
        values["openai_api_key"] = api_key
        values["openai_embedding_dimensions"] = dims
    return Settings(_env_file=None, **values)  # type: ignore[arg-type]


def build_services(
    settings: Settings, embedder: Embedder
) -> tuple[SQLiteRegistry, ChromaVectorStore, DocumentService, RetrievalService]:
    settings.tmp_dir.mkdir(parents=True, exist_ok=True)
    registry = SQLiteRegistry(settings.sqlite_path)
    registry.initialise()
    store = ChromaVectorStore(
        settings.chroma_dir,
        settings.chroma_collection,
        embedding_model=settings.openai_embedding_model,
        embedding_dimensions=settings.embedding_dimensions,
    )
    store.initialise()
    tokenizer = get_tokenizer()
    docs = DocumentService(
        settings=settings,
        registry=registry,
        vector_store=store,
        embedder=embedder,
        tokenizer=tokenizer,
    )
    retrieval = RetrievalService(
        settings=settings,
        registry=registry,
        vector_store=store,
        embedder=embedder,
        tokenizer=tokenizer,
    )
    return registry, store, docs, retrieval


def ingest_corpus(docs: DocumentService, corpus_dir: Path = CORPUS_DIR) -> dict[str, str]:
    """Ingest every corpus file; returns ``{filename: document_id}``."""
    ids: dict[str, str] = {}
    for filename, content_type in CORPUS_FILES.items():
        path = corpus_dir / filename
        data = path.read_bytes()
        received = ReceivedFile(
            path=path,
            filename=filename,
            declared_type=content_type,
            size=len(data),
            sha256=hashlib.sha256(data).hexdigest(),
        )
        result = docs.ingest(received)
        if result.document.status.value != "ready":
            raise RuntimeError(f"{filename} did not become ready: {result.document.error_code}")
        ids[filename] = result.document.id
    return ids


def corpus_chunks(
    store: ChromaVectorStore, ids: dict[str, str]
) -> list[tuple[str, int, int | None, str]]:
    chunks = []
    for filename, doc_id in ids.items():
        got = store.collection.get(
            where={"document_id": doc_id}, include=["metadatas", "documents"]
        )
        for meta, text in zip(got["metadatas"], got["documents"], strict=True):
            chunks.append((filename, int(meta["chunk_index"]), meta.get("page"), text))
    return sorted(chunks, key=lambda c: (c[0], c[1]))


def _outcome(
    q: Question,
    run,
    by_id: dict[str, str],
    allowed: set[str],
    depth: int,  # noqa: ANN001
) -> tuple[QueryOutcome, list[tuple[int, ...]], list[int], int]:
    item_ranks = [
        tuple(
            r.rank for r in run.results if chunk_matches(by_id[r.document_id], r.page, r.text, item)
        )
        for item in q.expected
    ]
    out_of_scope = sum(1 for r in run.results if r.document_id not in allowed)
    hard_neg_ranks = [
        r.rank for r in run.results if is_hard_negative(by_id[r.document_id], r.page, r.text, q)
    ]
    outcome = QueryOutcome(
        query_id=q.id,
        category=q.category,
        answerable=q.answerable,
        requested_depth=depth,
        returned_depth=len(run.results),
        item_ranks=tuple(item_ranks),
        rank1_distance=run.results[0].distance if run.results else None,
        out_of_scope_results=out_of_scope,
        has_hard_negatives=bool(q.hard_negatives),
        first_hard_negative_rank=min(hard_neg_ranks) if hard_neg_ranks else None,
    )
    return outcome, item_ranks, hard_neg_ranks, out_of_scope


def _ranked(run, by_id: dict[str, str]) -> list[dict]:  # noqa: ANN001
    return [
        {
            "rank": r.rank,
            "chunk": f"{by_id[r.document_id]}:{r.chunk_index}",
            "document_id": r.document_id,
            "chunk_index": r.chunk_index,
            "distance": r.distance,  # raw, full precision
        }
        for r in run.results
    ]


def evaluate(
    questions: Sequence[Question],
    retrieval: RetrievalService,
    ids: dict[str, str],
    *,
    depth: int,
    repeats: int,
    recorder: RecordingEmbedder | None = None,
) -> tuple[list[QueryOutcome], list[dict], dict]:
    """First-repeat outcomes/rows (the reported metrics, unchanged) plus repeat diagnostics:
    per-repeat outcomes, query-vector comparison and ranked-list comparison per question."""
    by_id = {v: k for k, v in ids.items()}
    outcomes: list[QueryOutcome] = []
    rows: list[dict] = []
    per_repeat_outcomes: list[list[QueryOutcome]] = [[] for _ in range(repeats)]
    query_diags: list[dict] = []
    if recorder is not None:
        recorder.take()  # discard anything recorded before evaluation
    for q in questions:
        scope_ids = [ids[f] for f in q.scope] if q.scope else None
        allowed = set(scope_ids) if scope_ids else set(ids.values())
        runs = []
        vectors: list[list[float] | None] = []
        for _ in range(repeats):
            runs.append(retrieval.retrieve(q.question, document_ids=scope_ids, depth=depth))
            if recorder is not None:
                taken = recorder.take()
                vectors.append(taken[0] if len(taken) == 1 else None)
        first = runs[0]
        deterministic = all(
            [r.chunk_id for r in run.results] == [r.chunk_id for r in first.results] for run in runs
        )
        repeat_results = [_outcome(q, run, by_id, allowed, depth) for run in runs]
        for i, (o, *_rest) in enumerate(repeat_results):
            per_repeat_outcomes[i].append(o)
        outcome, item_ranks, hard_neg_ranks, out_of_scope = repeat_results[0]
        outcomes.append(outcome)
        ranked = [_ranked(run, by_id) for run in runs]
        vec_cmp = (
            compare_vectors(vectors) if recorder is not None else compare_vectors([None] * repeats)
        )
        rank_cmp = compare_rankings(ranked)
        query_diags.append(
            {
                "id": q.id,
                "category": q.category,
                "origin": classify_origin(vec_cmp, rank_cmp),
                "vectors": vec_cmp,
                "rankings": rank_cmp,
                "first_relevant_rank_by_repeat": [
                    first_relevant_rank(o) for o, *_rest in repeat_results
                ],
                "ranked_by_repeat": ranked,
            }
        )
        d = first.diagnostics
        rows.append(
            {
                "id": q.id,
                "category": q.category,
                "answerable": q.answerable,
                "scope": list(q.scope) if q.scope else None,
                "requested_depth": depth,
                "returned_depth": len(first.results),
                "eligible_chunk_count": d.eligible_chunk_count,
                "truncated": d.truncated,
                "truncation_causes": d.truncation_causes,
                "truncation_limitations": d.truncation_limitations,
                "warnings": d.warnings,
                "deterministic_across_repeats": deterministic,
                "item_ranks": [list(r) for r in item_ranks],
                "hard_negative_ranks": hard_neg_ranks,
                "out_of_scope_results": out_of_scope,
                "results": [
                    {
                        "rank": r.rank,
                        "chunk": f"{by_id[r.document_id]}:{r.chunk_index}",
                        "page": r.page,
                        "distance": r.distance,
                    }
                    for r in first.results
                ],
                "timings_ms": [run.timings_ms.model_dump() for run in runs],
            }
        )
    extra = {"per_repeat_outcomes": per_repeat_outcomes, "query_diagnostics": query_diags}
    return outcomes, rows, extra


def reachable_ks(outcomes: Sequence[QueryOutcome], depth: int) -> list[int]:
    max_returned = max((o.returned_depth for o in outcomes), default=0)
    # Report Hit@K only for K that were actually reachable: K <= D and K <= the deepest
    # list returned. Larger K would silently restate Hit@max_returned.
    return [k for k in K_VALUES if k <= depth and k <= max(max_returned, 1)]


def metrics_block(subset: Sequence[QueryOutcome], ks: Sequence[int], depth: int) -> dict:
    return {
        "queries": len(subset),
        "answerable": sum(o.answerable for o in subset),
        **{f"hit@{k}": hit_at_k(subset, k) for k in ks},
        f"mrr@{depth}": mrr(subset),
        **{f"coverage@{k}": mean_coverage_at_k(subset, k) for k in ks if k <= 5},
        **{f"full_coverage@{k}": full_coverage_at_k(subset, k) for k in ks if k <= 5},
        "hard_negative_outranks_evidence": hard_negative_outranks(subset),
    }


def summarise(outcomes: list[QueryOutcome], rows: list[dict], depth: int) -> dict:
    max_returned = max((o.returned_depth for o in outcomes), default=0)
    ks = reachable_ks(outcomes, depth)

    def block(subset: list[QueryOutcome]) -> dict:
        return metrics_block(subset, ks, depth)

    categories = sorted({o.category for o in outcomes})
    all_t = [t for r in rows for t in r["timings_ms"]]
    natural = sum(1 for r in rows if r["returned_depth"] < depth and not r["truncated"])
    truncated = sum(1 for r in rows if r["truncated"])
    return {
        "overall": block(outcomes),
        "by_category": {c: block([o for o in outcomes if o.category == c]) for c in categories},
        "scope_adherence": scope_adherence(outcomes),
        "rank1_distance": {
            "answerable": distribution(
                [
                    o.rank1_distance
                    for o in outcomes
                    if o.answerable and o.rank1_distance is not None
                ]
            ),
            "unanswerable": distribution(
                [
                    o.rank1_distance
                    for o in outcomes
                    if not o.answerable and o.rank1_distance is not None
                ]
            ),
        },
        "latency_ms": {
            "embed": latency_summary([t["embed"] for t in all_t]),
            "search": latency_summary([t["search"] for t in all_t]),
            "total": latency_summary([t["total"] for t in all_t]),
        },
        "returned_fewer_than_depth": {"natural_corpus_limit": natural, "truncated": truncated},
        "max_returned_depth": max_returned,
        "all_deterministic": all(r["deterministic_across_repeats"] for r in rows),
    }


def _fmt(v: object) -> str:
    if v is None:
        return "n/a"
    if isinstance(v, float) and v == 0:
        return "0.000"
    if isinstance(v, float):
        return f"{v:.6f}" if v < 1e-3 or v != round(v, 3) else f"{v:.3f}"
    return str(v)


def _stability_lines(st: dict | None) -> list[str]:
    if not st:
        return ["- not recorded"]
    lines = [
        f"- Repeats per question: {st['repeats']}; headline metrics use"
        f" {st['metrics_source_for_headline']}.",
        f"- Variation origin per question: {st['origin_counts']}",
        f"- Ranking changed across repeats: {st['queries_with_ranking_change'] or 'none'}",
        f"- Query-embedding variation (vectors not bit-identical):"
        f" {st['queries_with_embedding_variation'] or 'none'}",
        f"- Retrieval variation (identical vectors, different results):"
        f" {st['queries_with_retrieval_variation'] or 'none'}",
        f"- Largest max-abs difference between repeated query vectors:"
        f" {st['max_abs_vector_diff_overall']:.3e}",
        "",
        "| Metric | per repeat | range |",
        "|---|---|---|",
    ]
    for key, v in st["metric_variation_across_repeats"].items():
        if key in {"queries", "answerable"}:
            continue
        per = " / ".join(_fmt(x) for x in v["per_repeat"])
        lines.append(f"| {key} | {per} | {_fmt(v['range'])} |")
    return lines


def render_markdown(report: dict) -> str:
    m, s = report["meta"], report["summary"]
    lines = [f"# Retrieval evaluation report ({m['embedder']})", ""]
    if m["embedder"] == "fake":
        lines += [
            "> **Not a quality measurement.** This run used a lexical bag-of-words stand-in",
            "> embedder. The figures below only demonstrate that the pipeline, dataset and",
            "> scope rules work; they say nothing about real retrieval quality.",
            "",
        ]
    elif not m["meaningful_quality_figures"]:
        lines += [
            "> **Not a quality measurement.** The provider transport was injected (mocked),",
            "> so no real embedding model was called. This run only checks the provider",
            "> integration path, dataset and scope rules.",
            "",
        ]
    if m["internal_depth"]:
        lines += [
            f"> Depth {m['depth']} exceeds the public API limit ({PUBLIC_MAX_TOP_K}):"
            " internal depth.",
            "",
        ]
    lines += [
        f"- Dataset: `{m['dataset']}` ({m['questions']} questions)",
        f"- Embedding model: `{m['embedding_model']}`",
        f"- Chunking: {m['chunk_size_tokens']} tokens, overlap {m['chunk_overlap_tokens']}"
        f" (profile: {m['chunking_profile']}; {m['corpus_chunks']} chunks in corpus)",
        f"- Requested depth D = {m['depth']}; deepest list actually returned ="
        f" {s['max_returned_depth']}; repeats per query = {m['repeats']}",
        f"- MRR@{m['depth']} is computed over each query's returned list (never padded to D).",
        f"- Generated: {m['generated_at']} on {m['platform']}",
        "",
        "## Overall (answerable queries)",
        "",
        "| Metric | Value |",
        "|---|---|",
    ]
    for key, val in s["overall"].items():
        lines.append(f"| {key} | {_fmt(val)} |")
    lines += ["", "## By category", ""]
    cats = s["by_category"]
    keys = [k for k in next(iter(cats.values())) if k not in {"queries", "answerable"}]
    lines.append("| Category | Queries | Answerable | " + " | ".join(keys) + " |")
    lines.append("|---" * (len(keys) + 3) + "|")
    for cat, block in cats.items():
        lines.append(
            f"| {cat} | {block['queries']} | {block['answerable']} | "
            + " | ".join(_fmt(block[k]) for k in keys)
            + " |"
        )
    r1 = s["rank1_distance"]
    lines += [
        "",
        "## Other checks",
        "",
        f"- Scope adherence: {_fmt(s['scope_adherence'])} (must be 1.0)",
        f"- Deterministic across repeats: {s['all_deterministic']}",
        f"- Queries returning fewer than D results: "
        f"{s['returned_fewer_than_depth']['natural_corpus_limit']} because the eligible corpus "
        f"is smaller than D, {s['returned_fewer_than_depth']['truncated']} truncated",
        "",
        "## Repeat stability (diagnostics)",
        "",
        *_stability_lines(s.get("repeat_stability")),
        "",
        "## Rank-1 cosine distance (threshold calibration input)",
        "",
        "| Set | n | min | q1 | median | q3 | max |",
        "|---|---|---|---|---|---|---|",
    ]
    for name in ("answerable", "unanswerable"):
        dist = r1[name]
        if dist:
            lines.append(
                f"| {name} | {dist['n']} | "
                + " | ".join(_fmt(dist[k]) for k in ("min", "q1", "median", "q3", "max"))
                + " |"
            )
    lat = s["latency_ms"]
    lines += [
        "",
        "## Latency (ms, nearest-rank percentiles)",
        "",
        "| Stage | n | p50 | p95 | max |",
        "|---|---|---|---|---|",
    ]
    for stage in ("embed", "search", "total"):
        v = lat[stage]
        if v:
            lines.append(
                f"| {stage} | {v['n']} | {_fmt(v['p50'])} | {_fmt(v['p95'])} | {_fmt(v['max'])} |"
            )
    if not m["meaningful_quality_figures"]:
        lines += ["", "Latency excludes any real provider round trip (fake or injected transport)."]
    lines += [
        "",
        "## Limitations",
        "",
        "- Small, self-authored dataset and corpus: weak statistics; wording may favour"
        " the corpus.",
        "- MRR and Hit@K are computed over the list actually returned for each query.",
        "- hard_negative_outranks_evidence: share of answerable queries with declared hard"
        " negatives where a hard-negative chunk ranks above the first relevant chunk"
        " (lower is better).",
        "- The evaluation chunking profile differs from production (800/120); results do"
        " not transfer directly to production chunking.",
        "- No distance threshold is applied; unanswerable questions are characterised only by",
        "  their rank-1 distance distribution.",
    ]
    return "\n".join(lines) + "\n"


def run(
    *,
    embedder_kind: str,
    depth: int,
    repeats: int,
    chunk_size: int,
    overlap: int,
    out_dir: Path | None,
    dataset_path: Path = DEFAULT_DATASET,
    api_key: str | None = None,
    cloudflare_account_id: str | None = None,
    cloudflare_api_token: str | None = None,
    http_client: httpx.Client | None = None,
) -> dict:
    """``http_client`` injects a transport (tests use httpx.MockTransport); a run with an
    injected transport is labelled ``transport: injected`` and never meaningful."""
    questions = load_dataset(dataset_path)
    with tempfile.TemporaryDirectory(prefix="documind-eval-") as tmp:
        if embedder_kind == "openai":
            if not api_key or api_key.startswith("replace-with"):
                raise SystemExit("openai mode requires a real OPENAI_API_KEY in the environment")
            settings = _settings(
                Path(tmp), api_key=api_key, dims=1536, chunk_size=chunk_size, overlap=overlap
            )
            embedder: Embedder = build_embedder(settings, http_client=http_client)
            model_name = settings.embedding_model
        elif embedder_kind == "cloudflare":
            if not (cloudflare_account_id and cloudflare_api_token):
                raise SystemExit(
                    "cloudflare mode requires CLOUDFLARE_ACCOUNT_ID and CLOUDFLARE_API_TOKEN"
                    " in the environment"
                )
            try:
                settings = _settings(
                    Path(tmp),
                    provider="cloudflare",
                    cloudflare_account_id=cloudflare_account_id,
                    cloudflare_api_token=cloudflare_api_token,
                    chunk_size=chunk_size,
                    overlap=overlap,
                )
            except ValueError as exc:  # pydantic ValidationError; never echoes secrets
                raise SystemExit(f"invalid Cloudflare configuration: {exc}") from None
            embedder = build_embedder(settings, http_client=http_client)
            model_name = settings.embedding_model
        elif embedder_kind == "fake":
            settings = _settings(
                Path(tmp),
                api_key="fake-mode-key-unused",
                dims=FAKE_DIMS,
                chunk_size=chunk_size,
                overlap=overlap,
            )
            embedder = LexicalFakeEmbedder()
            model_name = LexicalFakeEmbedder.model
        else:
            raise SystemExit(f"unknown embedder {embedder_kind!r}")
        if not 1 <= depth <= settings.retrieval_max_depth:
            raise SystemExit(f"--depth must be within 1..{settings.retrieval_max_depth}")
        configure_logging("WARNING")
        recorder = RecordingEmbedder(embedder)
        _registry, store, docs, retrieval = build_services(settings, recorder)
        ids = ingest_corpus(docs)
        chunks = corpus_chunks(store, ids)
        outcomes, rows, extra = evaluate(
            questions, retrieval, ids, depth=depth, repeats=repeats, recorder=recorder
        )

    summary = summarise(outcomes, rows, depth)
    ks = reachable_ks(outcomes, depth)
    per_repeat_blocks = [metrics_block(o, ks, depth) for o in extra["per_repeat_outcomes"]]
    summary["repeat_stability"] = {
        **summarise_stability(extra["query_diagnostics"]),
        "repeats": repeats,
        "metrics_source_for_headline": "repeat 1 (unchanged from earlier reports)",
        "metric_variation_across_repeats": metric_variation(per_repeat_blocks),
    }
    summary["paraphrase_pairs"] = [
        {
            "original": q.paraphrase_of,
            "paraphrase": q.id,
            "original_first_rank": next(
                (
                    min((r for item in row["item_ranks"] for r in item), default=None)
                    for row in rows
                    if row["id"] == q.paraphrase_of
                ),
                None,
            ),
            "paraphrase_first_rank": next(
                (
                    min((r for item in row["item_ranks"] for r in item), default=None)
                    for row in rows
                    if row["id"] == q.id
                ),
                None,
            ),
        }
        for q in questions
        if q.paraphrase_of
    ]
    report = {
        "meta": {
            "embedder": embedder_kind,
            "embedding_model": model_name,
            "meaningful_quality_figures": (
                embedder_kind in ("openai", "cloudflare") and http_client is None
            ),
            "transport": "injected" if http_client is not None else "default",
            "dataset": dataset_path.name,
            "questions": len(questions),
            "depth": depth,
            "public_max_top_k": PUBLIC_MAX_TOP_K,
            "internal_depth": depth > PUBLIC_MAX_TOP_K,
            "repeats": repeats,
            "chunk_size_tokens": chunk_size,
            "chunk_overlap_tokens": overlap,
            "chunking_profile": (
                "evaluation"
                if (chunk_size, overlap) == (EVAL_CHUNK_SIZE, EVAL_CHUNK_OVERLAP)
                else "production"
                if (chunk_size, overlap) == (PRODUCTION_CHUNK_SIZE, PRODUCTION_CHUNK_OVERLAP)
                else "custom"
            ),
            "corpus_documents": ids,
            "corpus_chunks": len(chunks),
            "expected_chunk_ids_current": {
                q.id: sorted({cid for item in q.expected for cid in anchor_chunk_ids(item, chunks)})
                for q in questions
            },
            "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
            "platform": (
                f"{platform.system()} {platform.machine()} / Python {platform.python_version()}"
            ),
        },
        "summary": summary,
        "queries": rows,
        "repeat_diagnostics": extra["query_diagnostics"],
        "outcomes": [asdict(o) for o in outcomes],
    }
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "report.json").write_text(json.dumps(report, indent=2))
        (out_dir / "report.md").write_text(render_markdown(report))
    return report


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--embedder", choices=["fake", "openai", "cloudflare"], required=True)
    parser.add_argument("--depth", type=int, default=20)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--chunk-size", type=int, default=EVAL_CHUNK_SIZE)
    parser.add_argument("--overlap", type=int, default=EVAL_CHUNK_OVERLAP)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    out = args.out or Path(__file__).resolve().parent / "reports" / f"{stamp}-{args.embedder}"
    started = time.perf_counter()
    report = run(
        embedder_kind=args.embedder,
        depth=args.depth,
        repeats=max(1, args.repeats),
        chunk_size=args.chunk_size,
        overlap=args.overlap,
        out_dir=out,
        api_key=os.environ.get("OPENAI_API_KEY"),
        cloudflare_account_id=os.environ.get("CLOUDFLARE_ACCOUNT_ID"),
        cloudflare_api_token=os.environ.get("CLOUDFLARE_API_TOKEN"),
    )
    print(f"wrote {out}/report.md and report.json in {time.perf_counter() - started:.1f}s")
    if not report["meta"]["meaningful_quality_figures"]:
        print("NOTE: not a live provider run - figures are not retrieval-quality measurements.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
