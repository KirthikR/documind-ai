"""Regenerate ``expected_chunk_ids_eval`` from the real ingestion + chunking pipeline.

    python -m eval.pin_anchors          # rewrite pins in the dataset
    python -m eval.pin_anchors --check  # verify only; non-zero exit on any mismatch

The corpus is ingested through ``DocumentService`` (extract -> normalise -> chunk -> store)
into a temporary directory with the offline lexical embedder (vectors are irrelevant here:
only the stored chunk texts and metadata are read back). Every expected item must match
at least one stored chunk, otherwise the tool fails: pins are never invented by hand.
"""

import argparse
import json
import sys
import tempfile
from pathlib import Path

from eval.dataset import (
    DEFAULT_DATASET,
    EVAL_CHUNK_OVERLAP,
    EVAL_CHUNK_SIZE,
    anchor_chunk_ids,
    load_dataset,
)
from eval.runner import LexicalFakeEmbedder, _settings, build_services, corpus_chunks, ingest_corpus


def pipeline_chunks(chunk_size: int = EVAL_CHUNK_SIZE, overlap: int = EVAL_CHUNK_OVERLAP):  # noqa: ANN201
    with tempfile.TemporaryDirectory(prefix="documind-pin-") as tmp:
        settings = _settings(
            Path(tmp), api_key="pin-mode-unused", dims=256, chunk_size=chunk_size, overlap=overlap
        )
        _reg, store, docs, _ret = build_services(settings, LexicalFakeEmbedder())
        ids = ingest_corpus(docs)
        return corpus_chunks(store, ids)


def derive_pins(path: Path = DEFAULT_DATASET) -> dict[str, list[str]]:
    chunks = pipeline_chunks()
    pins: dict[str, list[str]] = {}
    for q in load_dataset(path):
        found: set[str] = set()
        for item in q.expected:
            matched = anchor_chunk_ids(item, chunks)
            if not matched:
                raise SystemExit(f"{q.id}: anchor {item.anchor!r} matches no generated chunk")
            found.update(matched)
        pins[q.id] = sorted(found)
    return pins


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args(argv)
    pins = derive_pins()
    lines = DEFAULT_DATASET.read_text(encoding="utf-8").splitlines()
    rows = [json.loads(line) for line in lines if line.strip()]
    stale = [r["id"] for r in rows if sorted(r.get("expected_chunk_ids_eval", [])) != pins[r["id"]]]
    if args.check:
        print("pins OK" if not stale else f"stale pins: {stale}")
        return 1 if stale else 0
    for r in rows:
        r["expected_chunk_ids_eval"] = pins[r["id"]]
    DEFAULT_DATASET.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    print(f"pinned {len(rows)} questions ({len(stale)} changed)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
