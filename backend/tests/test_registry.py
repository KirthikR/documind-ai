import sqlite3
import threading
from pathlib import Path

import pytest

from app.stores.registry import (
    SCHEMA_VERSION,
    ClaimOutcome,
    DocumentStatus,
    SQLiteRegistry,
    TransitionConflict,
)

DOC = "a" * 64
DOC2 = "b" * 64


@pytest.fixture
def reg(tmp_path: Path) -> SQLiteRegistry:
    r = SQLiteRegistry(tmp_path / "registry.sqlite3")
    r.initialise()
    return r


def claim(reg: SQLiteRegistry, doc: str = DOC) -> ClaimOutcome:
    outcome, _ = reg.claim(
        doc,
        filename="f.txt",
        content_type="text/plain",
        size_bytes=10,
        embedding_model="text-embedding-3-small",
    )
    return outcome


def test_migrations_idempotent(reg: SQLiteRegistry) -> None:
    assert reg.schema_version() == SCHEMA_VERSION == 1
    reg.initialise()
    reg.migrate()
    assert reg.schema_version() == SCHEMA_VERSION


def test_newer_schema_refuses(reg: SQLiteRegistry) -> None:
    conn = sqlite3.connect(reg.path)
    conn.execute(f"PRAGMA user_version = {SCHEMA_VERSION + 1}")
    conn.close()
    with pytest.raises(RuntimeError, match="newer"):
        reg.migrate()


def test_claim_new_sets_processing_and_flag(reg: SQLiteRegistry) -> None:
    assert claim(reg) is ClaimOutcome.CLAIMED
    rec = reg.get(DOC)
    assert rec is not None
    assert rec.status is DocumentStatus.PROCESSING
    assert rec.needs_vector_cleanup is True
    assert rec.attempts == 1


def test_claim_outcomes_by_state(reg: SQLiteRegistry) -> None:
    claim(reg)
    assert claim(reg) is ClaimOutcome.IN_PROGRESS
    reg.mark_ready(DOC, page_count=2, chunk_count=3)
    assert claim(reg) is ClaimOutcome.ALREADY_READY
    reg.begin_delete(DOC)
    assert claim(reg) is ClaimOutcome.DELETING


def test_ready_clears_flag_atomically(reg: SQLiteRegistry) -> None:
    claim(reg)
    reg.mark_ready(DOC, page_count=None, chunk_count=4)
    rec = reg.get(DOC)
    assert rec is not None
    assert (rec.status, rec.needs_vector_cleanup, rec.chunk_count) == (
        DocumentStatus.READY,
        False,
        4,
    )
    assert reg.ready_ids() == {DOC}


def test_failed_retry_increments_attempts(reg: SQLiteRegistry) -> None:
    claim(reg)
    reg.mark_failed(DOC, error_code="embedding_failed", error_message="x", vectors_clean=True)
    rec = reg.get(DOC)
    assert rec is not None and rec.needs_vector_cleanup is False
    assert claim(reg) is ClaimOutcome.CLAIMED
    rec = reg.get(DOC)
    assert rec is not None
    assert (rec.status, rec.attempts, rec.error_code, rec.needs_vector_cleanup) == (
        DocumentStatus.PROCESSING,
        2,
        None,
        True,
    )


def test_failed_with_dirty_vectors_keeps_flag(reg: SQLiteRegistry) -> None:
    claim(reg)
    reg.mark_failed(DOC, error_code="e", error_message="m", vectors_clean=False)
    assert [r.id for r in reg.flagged_for_cleanup()] == [DOC]
    assert reg.pending_cleanup_count() == 1
    assert reg.ready_ids() == set()
    reg.clear_cleanup_flag(DOC)
    assert reg.flagged_for_cleanup() == []


@pytest.mark.parametrize(
    "op",
    [
        lambda r: r.mark_ready(DOC, page_count=1, chunk_count=1),
        lambda r: r.mark_failed(DOC, error_code="e", error_message="m", vectors_clean=True),
        lambda r: r.mark_vectors_pending(DOC),
        lambda r: r.remove_deleted(DOC),
    ],
)
def test_illegal_transitions_from_ready_conflict(reg: SQLiteRegistry, op) -> None:  # noqa: ANN001
    claim(reg)
    reg.mark_ready(DOC, page_count=1, chunk_count=1)
    with pytest.raises(TransitionConflict):
        op(reg)


def test_cannot_delete_processing(reg: SQLiteRegistry) -> None:
    claim(reg)
    with pytest.raises(TransitionConflict):
        reg.begin_delete(DOC)
    with pytest.raises(KeyError):
        reg.begin_delete(DOC2)


def test_delete_flow(reg: SQLiteRegistry) -> None:
    claim(reg)
    reg.mark_ready(DOC, page_count=1, chunk_count=1)
    rec = reg.begin_delete(DOC)
    assert (rec.status, rec.needs_vector_cleanup) == (DocumentStatus.DELETING, True)
    assert reg.ready_ids() == set()
    assert reg.begin_delete(DOC).status is DocumentStatus.DELETING  # retry allowed
    reg.remove_deleted(DOC)
    assert reg.get(DOC) is None


def test_ready_with_flag_violates_constraint(reg: SQLiteRegistry) -> None:
    claim(reg)
    conn = sqlite3.connect(reg.path)
    with pytest.raises(sqlite3.IntegrityError):
        conn.execute("UPDATE documents SET status = 'ready', needs_vector_cleanup = 1")
    conn.close()


def test_interrupt_processing(reg: SQLiteRegistry) -> None:
    claim(reg)
    claim(reg, DOC2)
    reg.mark_ready(DOC2, page_count=1, chunk_count=1)
    assert reg.interrupt_processing() == [DOC]
    rec = reg.get(DOC)
    assert rec is not None
    assert (rec.status, rec.error_code, rec.needs_vector_cleanup) == (
        DocumentStatus.FAILED,
        "interrupted",
        True,
    )
    assert reg.get(DOC2).status is DocumentStatus.READY  # type: ignore[union-attr]


def test_concurrent_claims_single_winner(reg: SQLiteRegistry) -> None:
    results: list[ClaimOutcome] = []
    barrier = threading.Barrier(8)

    def worker() -> None:
        barrier.wait()
        results.append(claim(reg))

    threads = [threading.Thread(target=worker) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert results.count(ClaimOutcome.CLAIMED) == 1
    assert results.count(ClaimOutcome.IN_PROGRESS) == 7


def test_flagged_limit_orders_oldest_first(reg: SQLiteRegistry) -> None:
    ids = [c * 64 for c in "cdefg"]
    for d in ids:
        claim(reg, d)
        reg.mark_failed(d, error_code="e", error_message="m", vectors_clean=False)
    assert [r.id for r in reg.flagged_for_cleanup(limit=3)] == ids[:3]
