"""SQLite document registry: schema migrations and the document state machine.

States: processing -> ready | failed ; failed -> processing (retry) ;
ready | failed | deleting -> deleting -> (row removed).

Every transition is a compare-and-set (``UPDATE ... WHERE status = ?``) inside
``BEGIN IMMEDIATE`` so concurrent requests in the single backend process cannot race.

``needs_vector_cleanup = 1`` means Chroma *may* hold vectors for this document that must
not exist. It is set before any vector write and cleared only after a verified delete, or
atomically with the transition to ``ready`` (whose vectors are the intended ones).
"""

import sqlite3
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path


class DocumentStatus(StrEnum):
    PROCESSING = "processing"
    READY = "ready"
    FAILED = "failed"
    DELETING = "deleting"


class ClaimOutcome(StrEnum):
    CLAIMED = "claimed"  # new row, or failed -> processing retry; caller must ingest
    ALREADY_READY = "already_ready"
    IN_PROGRESS = "in_progress"
    DELETING = "deleting"


class TransitionConflict(Exception):
    """A compare-and-set transition found the row in an unexpected state."""


@dataclass(frozen=True)
class DocumentRecord:
    id: str
    filename: str
    content_type: str
    size_bytes: int
    page_count: int | None
    chunk_count: int | None
    status: DocumentStatus
    error_code: str | None
    error_message: str | None
    embedding_model: str
    attempts: int
    needs_vector_cleanup: bool
    created_at: str
    updated_at: str


# Ordered, append-only. Each entry runs once, in a transaction, then bumps user_version.
MIGRATIONS: tuple[tuple[str, ...], ...] = (
    (
        """
        CREATE TABLE IF NOT EXISTS documents (
            id                   TEXT PRIMARY KEY CHECK (length(id) = 64),
            filename             TEXT NOT NULL,
            content_type         TEXT NOT NULL
                                 CHECK (content_type IN ('application/pdf', 'text/plain')),
            size_bytes           INTEGER NOT NULL CHECK (size_bytes > 0),
            page_count           INTEGER,
            chunk_count          INTEGER,
            status               TEXT NOT NULL
                                 CHECK (status IN ('processing', 'ready', 'failed', 'deleting')),
            error_code           TEXT,
            error_message        TEXT,
            embedding_model      TEXT NOT NULL,
            attempts             INTEGER NOT NULL DEFAULT 1,
            needs_vector_cleanup INTEGER NOT NULL DEFAULT 0
                                 CHECK (needs_vector_cleanup IN (0, 1)),
            created_at           TEXT NOT NULL,
            updated_at           TEXT NOT NULL,
            CHECK (NOT (status = 'ready' AND needs_vector_cleanup = 1))
        )
        """,
        "CREATE INDEX IF NOT EXISTS idx_documents_status ON documents(status)",
        "CREATE INDEX IF NOT EXISTS idx_documents_cleanup ON documents(needs_vector_cleanup) "
        "WHERE needs_vector_cleanup = 1",
    ),
)

SCHEMA_VERSION = len(MIGRATIONS)

_COLUMNS = (
    "id, filename, content_type, size_bytes, page_count, chunk_count, status, error_code, "
    "error_message, embedding_model, attempts, needs_vector_cleanup, created_at, updated_at"
)


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="microseconds")


def _row(r: tuple) -> DocumentRecord:
    return DocumentRecord(
        id=r[0],
        filename=r[1],
        content_type=r[2],
        size_bytes=r[3],
        page_count=r[4],
        chunk_count=r[5],
        status=DocumentStatus(r[6]),
        error_code=r[7],
        error_message=r[8],
        embedding_model=r[9],
        attempts=r[10],
        needs_vector_cleanup=bool(r[11]),
        created_at=r[12],
        updated_at=r[13],
    )


class SQLiteRegistry:
    def __init__(self, path: Path) -> None:
        self.path = path

    # ---------------------------------------------------------------- connection helpers
    def _connect(self) -> sqlite3.Connection:
        # Autocommit mode; transactions are explicit (BEGIN IMMEDIATE) where needed.
        conn = sqlite3.connect(self.path, timeout=5, isolation_level=None)
        conn.execute("PRAGMA foreign_keys = ON")
        conn.execute("PRAGMA busy_timeout = 5000")
        return conn

    @contextmanager
    def _tx(self) -> Iterator[sqlite3.Connection]:
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            try:
                yield conn
            except BaseException:
                conn.execute("ROLLBACK")
                raise
            conn.execute("COMMIT")
        finally:
            conn.close()

    @contextmanager
    def _read(self) -> Iterator[sqlite3.Connection]:
        conn = self._connect()
        try:
            yield conn
        finally:
            conn.close()

    # ---------------------------------------------------------------- lifecycle
    def initialise(self) -> None:
        """Create the database, the health table and apply pending migrations."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        conn = self._connect()
        try:
            conn.execute("PRAGMA journal_mode = WAL")
            conn.execute(
                "CREATE TABLE IF NOT EXISTS _health ("
                "id INTEGER PRIMARY KEY CHECK (id = 1), checked_at TEXT NOT NULL)"
            )
        finally:
            conn.close()
        self.migrate()

    def migrate(self) -> None:
        with self._tx() as conn:
            current = conn.execute("PRAGMA user_version").fetchone()[0]
            if current > SCHEMA_VERSION:
                raise RuntimeError(
                    f"registry schema version {current} is newer than this code "
                    f"({SCHEMA_VERSION}); refusing to start"
                )
            for version in range(current + 1, SCHEMA_VERSION + 1):
                for statement in MIGRATIONS[version - 1]:
                    conn.execute(statement)
                conn.execute(f"PRAGMA user_version = {version}")

    def schema_version(self) -> int:
        with self._read() as conn:
            return conn.execute("PRAGMA user_version").fetchone()[0]

    def check_writable(self) -> None:
        """Perform a real write. Raises ``sqlite3.Error`` if the database is unusable."""
        with self._tx() as conn:
            conn.execute(
                "INSERT INTO _health (id, checked_at) VALUES (1, datetime('now')) "
                "ON CONFLICT(id) DO UPDATE SET checked_at = excluded.checked_at"
            )

    # ---------------------------------------------------------------- queries
    def get(self, document_id: str) -> DocumentRecord | None:
        with self._read() as conn:
            r = conn.execute(
                f"SELECT {_COLUMNS} FROM documents WHERE id = ?", (document_id,)
            ).fetchone()
        return _row(r) if r else None

    def list_all(self) -> list[DocumentRecord]:
        with self._read() as conn:
            rows = conn.execute(
                f"SELECT {_COLUMNS} FROM documents ORDER BY created_at DESC, id"
            ).fetchall()
        return [_row(r) for r in rows]

    def ready_ids(self) -> set[str]:
        """The only documents that retrieval (Phase 2B) may ever use."""
        with self._read() as conn:
            rows = conn.execute("SELECT id FROM documents WHERE status = 'ready'").fetchall()
        return {r[0] for r in rows}

    def statuses(self, document_ids: Iterable[str]) -> dict[str, tuple[DocumentStatus, int | None]]:
        """``{id: (status, chunk_count)}`` for the ids that exist, in one read."""
        ids = sorted(set(document_ids))
        if not ids:
            return {}
        out: dict[str, tuple[DocumentStatus, int | None]] = {}
        with self._read() as conn:
            for start in range(0, len(ids), 500):
                batch = ids[start : start + 500]
                marks = ",".join("?" * len(batch))
                for doc_id, status, chunk_count in conn.execute(
                    f"SELECT id, status, chunk_count FROM documents WHERE id IN ({marks})", batch
                ):
                    out[doc_id] = (DocumentStatus(status), chunk_count)
        return out

    def ready_chunk_counts(self, document_ids: Iterable[str] | None = None) -> dict[str, int]:
        """``{id: chunk_count}`` for ready documents (all, or among ``document_ids``)."""
        if document_ids is None:
            with self._read() as conn:
                rows = conn.execute(
                    "SELECT id, chunk_count FROM documents WHERE status = 'ready'"
                ).fetchall()
            return {r[0]: int(r[1] or 0) for r in rows}
        return {
            doc_id: int(count or 0)
            for doc_id, (status, count) in self.statuses(document_ids).items()
            if status is DocumentStatus.READY
        }

    def ready_counts_by_model(self) -> dict[str, int]:
        """``{embedding_model: count}`` of ready documents. Read-only."""
        with self._read() as conn:
            rows = conn.execute(
                "SELECT embedding_model, COUNT(*) FROM documents "
                "WHERE status = 'ready' GROUP BY embedding_model"
            ).fetchall()
        return {r[0]: r[1] for r in rows}

    def flagged_for_cleanup(self, limit: int | None = None) -> list[DocumentRecord]:
        sql = (
            f"SELECT {_COLUMNS} FROM documents WHERE needs_vector_cleanup = 1 "
            "AND status IN ('failed', 'deleting') ORDER BY updated_at, id"
        )
        params: tuple = ()
        if limit is not None:
            sql += " LIMIT ?"
            params = (limit,)
        with self._read() as conn:
            return [_row(r) for r in conn.execute(sql, params).fetchall()]

    def pending_cleanup_count(self) -> int:
        with self._read() as conn:
            return conn.execute(
                "SELECT COUNT(*) FROM documents WHERE needs_vector_cleanup = 1"
            ).fetchone()[0]

    # ---------------------------------------------------------------- transitions
    def claim(
        self,
        document_id: str,
        *,
        filename: str,
        content_type: str,
        size_bytes: int,
        embedding_model: str,
    ) -> tuple[ClaimOutcome, DocumentRecord]:
        """Atomically create (or re-open a failed) document in ``processing``.

        The cleanup flag is set in the same transaction: from here on Chroma may hold
        vectors for this id until a verified ``ready`` transition or verified cleanup.
        """
        now = _now()
        with self._tx() as conn:
            r = conn.execute("SELECT status FROM documents WHERE id = ?", (document_id,)).fetchone()
            if r is None:
                conn.execute(
                    "INSERT INTO documents (id, filename, content_type, size_bytes, status, "
                    "embedding_model, attempts, needs_vector_cleanup, created_at, updated_at) "
                    "VALUES (?, ?, ?, ?, 'processing', ?, 1, 1, ?, ?)",
                    (document_id, filename, content_type, size_bytes, embedding_model, now, now),
                )
                outcome = ClaimOutcome.CLAIMED
            else:
                status = DocumentStatus(r[0])
                if status is DocumentStatus.FAILED:
                    conn.execute(
                        "UPDATE documents SET status = 'processing', attempts = attempts + 1, "
                        "needs_vector_cleanup = 1, error_code = NULL, error_message = NULL, "
                        "page_count = NULL, chunk_count = NULL, embedding_model = ?, "
                        "updated_at = ? WHERE id = ? AND status = 'failed'",
                        (embedding_model, now, document_id),
                    )
                    outcome = ClaimOutcome.CLAIMED
                elif status is DocumentStatus.READY:
                    outcome = ClaimOutcome.ALREADY_READY
                elif status is DocumentStatus.PROCESSING:
                    outcome = ClaimOutcome.IN_PROGRESS
                else:
                    outcome = ClaimOutcome.DELETING
            rec = conn.execute(
                f"SELECT {_COLUMNS} FROM documents WHERE id = ?", (document_id,)
            ).fetchone()
        return outcome, _row(rec)

    def _cas(self, sql: str, params: tuple) -> None:
        with self._tx() as conn:
            if conn.execute(sql, params).rowcount != 1:
                raise TransitionConflict(sql.split("WHERE", 1)[-1].strip())

    def mark_vectors_pending(self, document_id: str) -> None:
        """Set the cleanup flag immediately before a vector write (processing only)."""
        self._cas(
            "UPDATE documents SET needs_vector_cleanup = 1, updated_at = ? "
            "WHERE id = ? AND status = 'processing'",
            (_now(), document_id),
        )

    def mark_ready(self, document_id: str, *, page_count: int | None, chunk_count: int) -> None:
        """processing -> ready, clearing the cleanup flag atomically.

        Callers must only invoke this after exact vector id-set verification.
        """
        self._cas(
            "UPDATE documents SET status = 'ready', needs_vector_cleanup = 0, page_count = ?, "
            "chunk_count = ?, error_code = NULL, error_message = NULL, updated_at = ? "
            "WHERE id = ? AND status = 'processing'",
            (page_count, chunk_count, _now(), document_id),
        )

    def mark_failed(
        self, document_id: str, *, error_code: str, error_message: str, vectors_clean: bool
    ) -> None:
        """processing -> failed. ``vectors_clean`` only if a verified cleanup just succeeded."""
        self._cas(
            "UPDATE documents SET status = 'failed', error_code = ?, error_message = ?, "
            "needs_vector_cleanup = ?, updated_at = ? WHERE id = ? AND status = 'processing'",
            (error_code, error_message, 0 if vectors_clean else 1, _now(), document_id),
        )

    def clear_cleanup_flag(self, document_id: str) -> None:
        """For a ``failed`` row, after a verified vector delete."""
        self._cas(
            "UPDATE documents SET needs_vector_cleanup = 0, updated_at = ? "
            "WHERE id = ? AND status = 'failed' AND needs_vector_cleanup = 1",
            (_now(), document_id),
        )

    def begin_delete(self, document_id: str) -> DocumentRecord:
        """ready | failed | deleting -> deleting (flag set). Raises on processing/missing."""
        now = _now()
        with self._tx() as conn:
            r = conn.execute("SELECT status FROM documents WHERE id = ?", (document_id,)).fetchone()
            if r is None:
                raise KeyError(document_id)
            if r[0] == DocumentStatus.PROCESSING:
                raise TransitionConflict("processing")
            conn.execute(
                "UPDATE documents SET status = 'deleting', needs_vector_cleanup = 1, "
                "updated_at = ? WHERE id = ?",
                (now, document_id),
            )
            rec = conn.execute(
                f"SELECT {_COLUMNS} FROM documents WHERE id = ?", (document_id,)
            ).fetchone()
        return _row(rec)

    def remove_deleted(self, document_id: str) -> None:
        """Remove a ``deleting`` row. Call only after a verified vector delete."""
        self._cas("DELETE FROM documents WHERE id = ? AND status = 'deleting'", (document_id,))

    def interrupt_processing(self) -> list[str]:
        """Startup: every ``processing`` row -> failed(interrupted), flag set. One transaction."""
        with self._tx() as conn:
            ids = [
                r[0]
                for r in conn.execute(
                    "SELECT id FROM documents WHERE status = 'processing'"
                ).fetchall()
            ]
            conn.execute(
                "UPDATE documents SET status = 'failed', error_code = 'interrupted', "
                "error_message = 'Processing was interrupted; upload the file again to retry', "
                "needs_vector_cleanup = 1, updated_at = ? WHERE status = 'processing'",
                (_now(),),
            )
        return ids
