"""In-RAM embedding matrix with exact cosine search and copy-on-write updates.

Readers take one immutable snapshot reference (no lock on the hot path); writers build a new
snapshot under a lock and swap it in with a single attribute assignment.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass, field

import numpy as np

from facerec.crypto import EMBEDDING_DIM


@dataclass(frozen=True)
class _Snapshot:
    matrix: np.ndarray                 # (N, 512) float32, rows L2-normalised, C-contiguous
    person_ids: tuple[str, ...]
    index: dict[str, int] = field(repr=False)


@dataclass(frozen=True)
class Match:
    person_id: str
    similarity: float


def l2_normalize(x: np.ndarray, axis: int = -1) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    norm = np.linalg.norm(x, axis=axis, keepdims=True)
    return x / np.maximum(norm, 1e-12)


def _empty() -> _Snapshot:
    return _Snapshot(np.zeros((0, EMBEDDING_DIM), np.float32), (), {})


class EmbeddingCache:
    def __init__(self) -> None:
        self._snap = _empty()
        self._write_lock = threading.Lock()

    def __len__(self) -> int:
        return len(self._snap.person_ids)

    def __contains__(self, person_id: str) -> bool:
        return person_id in self._snap.index

    # ---- writes ---------------------------------------------------------------------
    def replace_all(self, person_ids: list[str], embeddings: np.ndarray | list[np.ndarray]) -> None:
        if len(person_ids) == 0:
            with self._write_lock:
                self._snap = _empty()
            return
        mat = np.ascontiguousarray(l2_normalize(np.vstack(embeddings)))
        if mat.shape != (len(person_ids), EMBEDDING_DIM):
            raise ValueError(f"matrix shape {mat.shape} does not match {len(person_ids)} ids")
        if len(set(person_ids)) != len(person_ids):
            raise ValueError("duplicate person_id in full load")
        snap = _Snapshot(mat, tuple(person_ids), {pid: i for i, pid in enumerate(person_ids)})
        with self._write_lock:
            self._snap = snap

    def upsert(self, person_id: str, embedding: np.ndarray) -> None:
        vec = l2_normalize(np.asarray(embedding, np.float32).reshape(1, EMBEDDING_DIM))
        with self._write_lock:
            old = self._snap
            if person_id in old.index:
                mat = old.matrix.copy()
                mat[old.index[person_id]] = vec[0]
                self._snap = _Snapshot(mat, old.person_ids, old.index)
            else:
                mat = np.ascontiguousarray(np.vstack([old.matrix, vec]))
                ids = old.person_ids + (person_id,)
                self._snap = _Snapshot(mat, ids, {**old.index, person_id: len(ids) - 1})

    def delete(self, person_id: str) -> bool:
        with self._write_lock:
            old = self._snap
            row = old.index.get(person_id)
            if row is None:
                return False
            mat = np.ascontiguousarray(np.delete(old.matrix, row, axis=0))
            ids = old.person_ids[:row] + old.person_ids[row + 1:]
            self._snap = _Snapshot(mat, ids, {pid: i for i, pid in enumerate(ids)})
            return True

    # ---- reads ----------------------------------------------------------------------
    def search(self, queries: np.ndarray, threshold: float) -> list[Match | None]:
        """Top-1 exact cosine match per query row. ``queries`` must already be L2-normalised."""
        snap = self._snap
        q = np.asarray(queries, np.float32).reshape(-1, EMBEDDING_DIM)
        if len(snap.person_ids) == 0 or q.shape[0] == 0:
            return [None] * q.shape[0]
        # (N, k) = M @ q.T, not q @ M.T: same maths, but OpenBLAS parallelises the short-and-wide
        # q @ M.T badly on many-core CPUs (measured 10 ms vs 0.55 ms for k=5, N=10k).
        scores = snap.matrix @ q.T
        best = np.argmax(scores, axis=0)
        out: list[Match | None] = []
        for row, col in enumerate(best):
            sim = float(scores[col, row])
            out.append(Match(snap.person_ids[col], sim) if sim >= threshold else None)
        return out
