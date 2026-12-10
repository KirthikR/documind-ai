"""Deterministic test doubles and fixture builders (no network)."""

import hashlib
import math
import re
from collections.abc import Callable, Sequence
from pathlib import Path

from app.errors import EmbeddingError
from app.ingestion.pdf_backend import pymupdf
from app.services.embeddings import SymmetricEmbedder
from app.stores.vector_store import ChromaVectorStore, RawHit, VectorRecord

# --------------------------------------------------------------------------- embeddings


class FakeEmbedder(SymmetricEmbedder):
    """Hash-derived unit vectors. Can be told to fail on the Nth call."""

    def __init__(self, dimensions: int = 1536, fail_on_call: int | None = None) -> None:
        self.dimensions = dimensions
        self.fail_on_call = fail_on_call
        self.calls: list[list[str]] = []

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        self.calls.append(list(texts))
        if self.fail_on_call is not None and len(self.calls) == self.fail_on_call:
            raise EmbeddingError(code="embedding_unavailable")
        return [self._vector(t) for t in texts]

    def _vector(self, text: str) -> list[float]:
        seed = hashlib.sha256(text.encode()).digest()
        raw = [((seed[i % 32] + i) % 251) / 251.0 + 0.01 for i in range(self.dimensions)]
        norm = math.sqrt(sum(v * v for v in raw))
        return [v / norm for v in raw]

    @property
    def texts_embedded(self) -> int:
        return sum(len(c) for c in self.calls)


class KeywordFakeEmbedder(SymmetricEmbedder):
    """Deterministic bag-of-words vectors (hashing trick), L2-normalised.

    Texts sharing more words are closer in cosine distance, so ordering tests are
    meaningful. Not a model of semantic similarity: paraphrases do not match.
    """

    def __init__(self, dimensions: int) -> None:
        self.dimensions = dimensions
        self.calls: list[list[str]] = []

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        self.calls.append(list(texts))
        return [self._vector(t) for t in texts]

    def _vector(self, text: str) -> list[float]:
        vec = [0.0] * self.dimensions
        for word in re.findall(r"[a-z0-9]+", text.lower()):
            bucket = int.from_bytes(hashlib.sha256(word.encode()).digest()[:4], "big")
            vec[bucket % self.dimensions] += 1.0
        norm = math.sqrt(sum(v * v for v in vec))
        if norm == 0:
            vec[0] = 1.0
            return vec
        return [v / norm for v in vec]


class MappedEmbedder(SymmetricEmbedder):
    """Returns preset vectors for exact texts (unit-normalised); unknown text raises."""

    def __init__(self, mapping: dict[str, Sequence[float]]) -> None:
        self.mapping = {k: _unit(v) for k, v in mapping.items()}
        self.calls: list[list[str]] = []

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        self.calls.append(list(texts))
        return [list(self.mapping[t]) for t in texts]


def _unit(v: Sequence[float]) -> list[float]:
    norm = math.sqrt(sum(x * x for x in v))
    return [x / norm for x in v]


# --------------------------------------------------------------------------- vector store


class StoreFault(RuntimeError):
    pass


class FailingVectorStore:
    """Wraps the real Chroma store and injects failures deterministically.

    ``fail_on[op]`` is a predicate over the 1-based call ordinal of that operation,
    e.g. ``{"delete_document": lambda n: n >= 2}`` lets the first delete succeed and
    fails every later one. ``write_then_fail_upsert`` writes the batch *then* raises,
    simulating a partially committed write. ``drop_one_on_upsert`` silently loses one
    record (verification mismatch).
    """

    def __init__(self, inner: ChromaVectorStore) -> None:
        self.inner = inner
        self.fail_on: dict[str, Callable[[int], bool]] = {}
        self.write_then_fail_upsert = False
        self.drop_one_on_upsert = False
        self.counts: dict[str, int] = {}
        # Retrieval: post-process query results (inject/drop hits, run side effects).
        self.query_hook: Callable[[list[RawHit]], list[RawHit]] | None = None

    def heal(self) -> None:
        self.fail_on.clear()
        self.write_then_fail_upsert = False
        self.drop_one_on_upsert = False
        self.query_hook = None

    def query(
        self, embedding: Sequence[float], document_ids: Sequence[str], n_results: int
    ) -> list[RawHit]:
        if self._tick("query"):
            raise StoreFault("injected query failure")
        hits = self.inner.query(embedding, document_ids, n_results)
        return self.query_hook(hits) if self.query_hook else hits

    def _tick(self, op: str) -> bool:
        self.counts[op] = self.counts.get(op, 0) + 1
        predicate = self.fail_on.get(op)
        return bool(predicate and predicate(self.counts[op]))

    def upsert(self, records: Sequence[VectorRecord]) -> None:
        fail = self._tick("upsert")
        if fail and not self.write_then_fail_upsert:
            raise StoreFault("injected upsert failure")
        if self.drop_one_on_upsert and records:
            records = list(records)[:-1]
        self.inner.upsert(records)
        if fail:
            raise StoreFault("injected upsert failure after partial write")

    def delete_document(self, document_id: str) -> None:
        if self._tick("delete_document"):
            raise StoreFault("injected delete failure")
        self.inner.delete_document(document_id)

    def ids_for_document(self, document_id: str) -> set[str]:
        if self._tick("ids_for_document"):
            raise StoreFault("injected get failure")
        return self.inner.ids_for_document(document_id)

    def __getattr__(self, name: str):  # noqa: ANN204 - delegate check(), count(), etc.
        return getattr(self.inner, name)


# --------------------------------------------------------------------------- fixtures


def make_pdf(path: Path, pages: Sequence[str], *, encrypt: bool = False) -> bytes:
    doc = pymupdf.open()
    for text in pages:
        page = doc.new_page()
        if text:
            page.insert_textbox(pymupdf.Rect(36, 36, 559, 806), text, fontsize=9)
    kwargs = {}
    if encrypt:
        kwargs = {
            "encryption": pymupdf.PDF_ENCRYPT_AES_256,
            "owner_pw": "owner",
            "user_pw": "user",
        }
    doc.save(path, **kwargs)
    doc.close()
    return path.read_bytes()


def make_image_only_pdf(path: Path) -> bytes:
    doc = pymupdf.open()
    page = doc.new_page()
    pix = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 20, 20), False)
    pix.clear_with(200)
    page.insert_image(pymupdf.Rect(50, 50, 150, 150), pixmap=pix)
    doc.save(path)
    doc.close()
    return path.read_bytes()


def words(n: int, prefix: str = "word") -> str:
    return " ".join(f"{prefix}{i}" for i in range(n))


# --------------------------------------------------------------------------- chat (Phase 2C)


class FakeChatProvider:
    """Scripted chat provider. Each reply is a str (answer text), a ChatCompletion, or an
    Exception to raise. Records every message list it receives."""

    provider = "fake"
    model = "fake-chat-model"

    def __init__(self, replies: Sequence[object] = ("Answer [1].",)) -> None:
        self.replies = list(replies)
        self.calls: list[list] = []

    def complete(self, messages, *, max_tokens: int, temperature: float):  # noqa: ANN001, ANN201
        from app.services.chat import ChatCompletion

        self.calls.append(list(messages))
        reply = self.replies[min(len(self.calls) - 1, len(self.replies) - 1)]
        if isinstance(reply, Exception):
            raise reply
        if isinstance(reply, ChatCompletion):
            return reply
        return ChatCompletion(
            text=str(reply),
            finish_reason="stop",
            usage={"prompt_tokens": 100, "completion_tokens": 10},
        )
