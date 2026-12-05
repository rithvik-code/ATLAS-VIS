"""Visual retrieval index.

Uses FAISS when importable, otherwise a NumPy matrix product. The index is
rebuilt lazily from SQLite when the observation count changes, so the database
remains the source of truth and the index is a pure accelerator.
"""

from __future__ import annotations

import logging
import threading

import numpy as np

from atlas.db import Database
from atlas.memory import store

logger = logging.getLogger(__name__)


class VisualIndex:
    def __init__(self, db: Database) -> None:
        self.db = db
        self._lock = threading.RLock()
        self._ids: list[int] = []
        self._matrix: np.ndarray = np.zeros((0, 0), dtype=np.float32)
        self._count = -1
        self._faiss_index = None
        self._backend = self._detect_backend()

    @staticmethod
    def _detect_backend() -> str:
        try:
            import faiss  # noqa: F401

            return "faiss"
        except Exception:
            return "numpy"

    @property
    def backend(self) -> str:
        return self._backend

    def _ensure_fresh(self) -> None:
        count = int(self.db.scalar("SELECT COUNT(*) FROM observations WHERE embedding IS NOT NULL", default=0))
        if count == self._count:
            return
        ids, matrix = store.session_embeddings(self.db)
        with self._lock:
            self._ids = ids
            self._matrix = matrix
            self._count = count
            self._faiss_index = None
            if self._backend == "faiss" and matrix.size:
                try:
                    import faiss

                    index = faiss.IndexFlatIP(matrix.shape[1])
                    faiss.normalize_L2(matrix)
                    index.add(matrix)
                    self._faiss_index = index
                except Exception as exc:  # pragma: no cover
                    logger.warning("FAISS index build failed (%s); using numpy", exc)
                    self._faiss_index = None
            logger.info("Visual index rebuilt: %d vectors, dim=%s, backend=%s",
                        len(ids), matrix.shape[1] if matrix.size else 0,
                        "faiss" if self._faiss_index is not None else "numpy")

    def search(
        self, query: np.ndarray, k: int = 10, exclude_observation_ids: set[int] | None = None
    ) -> list[tuple[int, float]]:
        self._ensure_fresh()
        if not self._ids or query is None:
            return []
        query = np.asarray(query, dtype=np.float32).reshape(1, -1)
        if self._matrix.size == 0 or query.shape[1] != self._matrix.shape[1]:
            return []
        norm = np.linalg.norm(query)
        if norm <= 1e-8:
            return []
        query = query / norm
        exclude = exclude_observation_ids or set()
        with self._lock:
            if self._faiss_index is not None:
                import faiss

                faiss.normalize_L2(query)
                scores, indices = self._faiss_index.search(query, min(len(self._ids), k * 3 + len(exclude)))
                pairs = [
                    (self._ids[int(i)], float(s))
                    for s, i in zip(scores[0], indices[0])
                    if i >= 0 and self._ids[int(i)] not in exclude
                ]
            else:
                sims = self._matrix @ query.reshape(-1)
                order = np.argsort(-sims)[: k * 3 + len(exclude)]
                pairs = [
                    (self._ids[int(i)], float(sims[int(i)]))
                    for i in order
                    if self._ids[int(i)] not in exclude
                ]
        return pairs[:k]

    def search_objects(self, query: np.ndarray, k: int = 5) -> list[tuple[int, float]]:
        """Aggregate observation hits per object (max similarity)."""
        hits = self.search(query, k=max(k * 8, 40))
        best: dict[int, float] = {}
        for obs_id, score in hits:
            row = self.db.query_one("SELECT object_id FROM observations WHERE id = ?", (obs_id,))
            if row is None or row["object_id"] is None:
                continue
            object_id = int(row["object_id"])
            best[object_id] = max(best.get(object_id, 0.0), score)
        return sorted(best.items(), key=lambda kv: -kv[1])[:k]
