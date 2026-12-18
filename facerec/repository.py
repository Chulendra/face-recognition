"""Persistent store for encrypted embeddings (PostgreSQL), plus an in-memory stand-in for dev/tests."""

from __future__ import annotations

import logging
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Protocol

from facerec.crypto import EncryptedEmbedding

log = logging.getLogger(__name__)
SCHEMA_PATH = Path(__file__).resolve().parent.parent / "sql" / "schema.sql"


@dataclass(frozen=True)
class FaceRecord:
    person_id: str
    enc: EncryptedEmbedding
    quality_score: float | None
    model_version: str


class FaceRepository(Protocol):
    def upsert(self, record: FaceRecord) -> None: ...
    def delete(self, person_id: str) -> bool: ...
    def get(self, person_id: str) -> FaceRecord | None: ...
    def iter_all(self) -> Iterator[FaceRecord]: ...
    def close(self) -> None: ...


class InMemoryRepository:
    """Non-persistent; for tests and local experiments only."""

    def __init__(self) -> None:
        self._rows: dict[str, FaceRecord] = {}
        self._lock = threading.Lock()

    def upsert(self, record: FaceRecord) -> None:
        with self._lock:
            self._rows[record.person_id] = record

    def delete(self, person_id: str) -> bool:
        with self._lock:
            return self._rows.pop(person_id, None) is not None

    def get(self, person_id: str) -> FaceRecord | None:
        return self._rows.get(person_id)

    def iter_all(self) -> Iterator[FaceRecord]:
        with self._lock:
            rows = list(self._rows.values())
        yield from rows

    def close(self) -> None:
        pass


_COLUMNS = "person_id, embedding_enc, nonce, key_version, quality_score, model_version"


def _row_to_record(row) -> FaceRecord:
    pid, ct, nonce, kv, q, mv = row
    return FaceRecord(pid, EncryptedEmbedding(bytes(ct), bytes(nonce), int(kv)), q, mv)


class PostgresRepository:
    def __init__(self, dsn: str, min_size: int = 1, max_size: int = 5):
        from psycopg_pool import ConnectionPool

        self._pool = ConnectionPool(dsn, min_size=min_size, max_size=max_size, open=True,
                                    kwargs={"application_name": "facerec"})

    def init_schema(self) -> None:
        with self._pool.connection() as conn:
            conn.execute(SCHEMA_PATH.read_text(encoding="utf-8"))

    def upsert(self, record: FaceRecord) -> None:
        with self._pool.connection() as conn:
            conn.execute(
                f"""INSERT INTO face_encodings ({_COLUMNS}) VALUES (%s, %s, %s, %s, %s, %s)
                    ON CONFLICT (person_id) DO UPDATE SET
                        embedding_enc = EXCLUDED.embedding_enc, nonce = EXCLUDED.nonce,
                        key_version = EXCLUDED.key_version, quality_score = EXCLUDED.quality_score,
                        model_version = EXCLUDED.model_version, updated_at = now()""",
                (record.person_id, record.enc.ciphertext, record.enc.nonce, record.enc.key_version,
                 record.quality_score, record.model_version),
            )

    def delete(self, person_id: str) -> bool:
        with self._pool.connection() as conn:
            return conn.execute("DELETE FROM face_encodings WHERE person_id = %s", (person_id,)).rowcount > 0

    def get(self, person_id: str) -> FaceRecord | None:
        with self._pool.connection() as conn:
            row = conn.execute(f"SELECT {_COLUMNS} FROM face_encodings WHERE person_id = %s",
                               (person_id,)).fetchone()
        return _row_to_record(row) if row else None

    def iter_all(self) -> Iterator[FaceRecord]:
        with self._pool.connection() as conn:
            rows = conn.execute(f"SELECT {_COLUMNS} FROM face_encodings ORDER BY person_id").fetchall()
        for row in rows:
            yield _row_to_record(row)

    def close(self) -> None:
        self._pool.close()
