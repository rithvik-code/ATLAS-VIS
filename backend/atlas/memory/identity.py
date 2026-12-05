"""Persistent object identity.

Three outcomes are possible when an object is observed by a fresh track:

* ``confirmed``   — high appearance similarity to an existing object;
* ``hypothesis``  — ambiguous similarity: a *new* object is created and the
  candidate matches are recorded as open hypotheses. Nothing is merged;
* ``tentative``   — no meaningful similarity: a new object is created.

Merging only ever happens explicitly (or after repeated strong evidence), and
always writes an audit record, so earlier memories are never silently lost.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np

from atlas.db import Database, utc_now
from atlas.memory import store
from atlas.train.runtime import active_metric, enrolled_bank, match_enrolled
from atlas.track.tracker import cosine

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class IdentityDecision:
    object_id: int
    state: str  # confirmed | hypothesis | tentative | new
    confidence: float
    matched_object_id: int | None = None
    matched_label: str | None = None
    candidate_scores: list[tuple[int, float]] | None = None


class IdentityResolver:
    def __init__(self, db: Database, high: float = 0.90, low: float = 0.74) -> None:
        self.db = db
        self.high = high
        self.low = low

    # -- learned parameters ----------------------------------------------
    def _metric(self):
        """The active trained metric, or ``None`` when running on defaults."""
        try:
            return active_metric(self.db)
        except Exception:  # pragma: no cover - training is optional at runtime
            logger.exception("could not load the trained identity model")
            return None

    # -- candidate retrieval ---------------------------------------------
    def _candidates(self, label: str, embedding: np.ndarray, k: int = 5) -> list[tuple[int, float]]:
        # A generic "object" detection cannot be trusted to match on a label, so
        # its candidates are drawn from every remembered object. Specific labels
        # stay scoped to their own class, which keeps cross-class matches rare.
        if label == "object":
            rows = self.db.query(
                "SELECT id, prototype, embedding_dim, observation_count FROM objects"
                " WHERE prototype IS NOT NULL AND status = 'active'",
            )
        else:
            rows = self.db.query(
                "SELECT id, prototype, embedding_dim, observation_count FROM objects"
                " WHERE label = ? AND prototype IS NOT NULL AND status = 'active'",
                (label,),
            )
        metric = self._metric()
        query = metric.transform(embedding) if metric is not None else embedding
        scored: list[tuple[int, float]] = []
        for row in rows:
            proto = store.blob_to_embedding(row["prototype"], row["embedding_dim"])
            if proto is None or proto.shape != embedding.shape:
                continue
            if metric is not None:
                candidate = metric.transform(proto)
                scored.append((int(row["id"]), float(np.dot(candidate, query))))
            else:
                scored.append((int(row["id"]), cosine(proto, embedding)))
        scored.sort(key=lambda kv: -kv[1])
        return scored[:k]

    # -- decision ---------------------------------------------------------
    def resolve(
        self,
        *,
        label: str,
        embedding: np.ndarray,
        timestamp: str | None = None,
        observation_id: int | None = None,
    ) -> IdentityDecision:
        timestamp = timestamp or utc_now()
        metric = self._metric()
        high = float(metric.high) if metric is not None else self.high
        low = float(metric.low) if metric is not None else self.low

        # Taught objects win: an enrolled name is stronger evidence than a
        # generic detector class, and it is allowed to cross labels ("cup"
        # detection resolving to the user's "mug").
        try:
            hit = match_enrolled(enrolled_bank(self.db), embedding, metric)
        except Exception:  # pragma: no cover - enrollment must never break ingest
            logger.exception("enrolled matching failed")
            hit = None
        if hit is not None:
            entry, score = hit
            return IdentityDecision(
                object_id=int(entry["object_id"]),
                state="confirmed",
                confidence=score,
                matched_object_id=int(entry["object_id"]),
                matched_label=entry["label"],
                candidate_scores=[(int(entry["object_id"]), score)],
            )

        candidates = self._candidates(label, embedding)
        if candidates:
            object_id, score = candidates[0]
            if score >= high:
                matched_label = None
                if label == "object":
                    row = store.get_object(self.db, object_id)
                    matched_label = row["label"] if row else None
                return IdentityDecision(
                    object_id=object_id,
                    state="confirmed",
                    confidence=score,
                    matched_object_id=object_id,
                    matched_label=matched_label,
                    candidate_scores=candidates,
                )

        canonical = store.next_canonical_name(self.db, label)
        object_id = store.create_object(
            self.db,
            label=label,
            canonical_name=canonical,
            timestamp=timestamp,
            prototype=embedding,
            confidence=0.55 if candidates else 0.45,
            meta={"created_by": "identity_resolver"},
        )
        if candidates:
            best_id, best_score = candidates[0]
            if best_score >= low:
                if observation_id is not None:
                    store.add_hypothesis(
                        self.db,
                        observation_id=observation_id,
                        candidate_object_id=best_id,
                        score=best_score,
                        reason=(
                            f"Appearance similarity {best_score:.3f} is between the hypothesis "
                            f"floor ({low:.3f}) and the merge threshold ({high:.3f}); "
                            "kept separate pending more evidence."
                        ),
                    )
                self.db.audit(
                    "object",
                    object_id,
                    "identity_hypothesis_created",
                    after={"candidate": best_id, "score": round(best_score, 4)},
                    reason="ambiguous appearance match",
                )
                return IdentityDecision(
                    object_id=object_id,
                    state="hypothesis",
                    confidence=best_score,
                    matched_object_id=best_id,
                    candidate_scores=candidates,
                )
        return IdentityDecision(
            object_id=object_id,
            state="tentative",
            confidence=0.45,
            candidate_scores=candidates,
        )

    # -- conflict resolution ---------------------------------------------
    def merge(self, winner_id: int, loser_id: int, reason: str) -> dict:
        """Merge two objects, preserving all observations and evidence."""
        if winner_id == loser_id:
            raise ValueError("cannot merge an object with itself")
        winner = store.get_object(self.db, winner_id)
        loser = store.get_object(self.db, loser_id)
        if winner is None or loser is None:
            raise ValueError("object not found")
        moved = self.db.query(
            "SELECT id FROM observations WHERE object_id = ?", (loser_id,)
        )
        self.db.execute(
            "UPDATE observations SET object_id = ?, identity_state = 'confirmed',"
            " identity_confidence = MAX(identity_confidence, 0.9) WHERE object_id = ?",
            (winner_id, loser_id),
        )
        self.db.execute(
            "UPDATE identity_hypotheses SET state = 'accepted', resolved_at = ?, resolution = ?"
            " WHERE (observation_id IN (SELECT id FROM observations WHERE object_id = ?)"
            " OR candidate_object_id = ?) AND state = 'open'",
            (utc_now(), reason, winner_id, loser_id),
        )
        self.db.execute(
            "UPDATE events SET object_id = ? WHERE object_id = ?", (winner_id, loser_id)
        )
        self.db.execute(
            "UPDATE relations SET subject_object_id = ? WHERE subject_object_id = ?",
            (winner_id, loser_id),
        )
        self.db.execute(
            "UPDATE relations SET target_object_id = ? WHERE target_object_id = ?",
            (winner_id, loser_id),
        )
        # Blend prototypes (weighted by observation counts).
        count_w = max(1, winner["observation_count"])
        count_l = max(1, loser["observation_count"])
        proto_w = store.blob_to_embedding(winner["prototype"], winner["embedding_dim"])
        proto_l = store.blob_to_embedding(loser["prototype"], loser["embedding_dim"])
        if proto_w is not None and proto_l is not None and proto_w.shape == proto_l.shape:
            merged = (proto_w * count_w + proto_l * count_l) / (count_w + count_l)
            norm = np.linalg.norm(merged)
            merged = merged / norm if norm > 0 else merged
            self.db.execute(
                "UPDATE objects SET prototype = ?, embedding_dim = ?, identity_confidence = ?"
                " WHERE id = ?",
                (store.embedding_to_blob(merged), int(merged.shape[0]),
                 max(float(winner["identity_confidence"]), 0.9), winner_id),
            )
        self.db.execute(
            "UPDATE objects SET status = 'merged', meta_json = ? WHERE id = ?",
            ('{"merged_into": %d}' % winner_id, loser_id),
        )
        store.refresh_object_stats(self.db, winner_id)
        self.db.audit(
            "object",
            winner_id,
            "identity_merge",
            before={"winner": winner["canonical_name"], "loser": loser["canonical_name"]},
            after={"moved_observations": len(moved), "reason": reason},
            reason=reason,
        )
        store.add_event(
            self.db,
            session_id=None,
            object_id=winner_id,
            observation_id=None,
            kind="identity_merge",
            description=(
                f"{loser['canonical_name']} merged into {winner['canonical_name']} "
                f"({len(moved)} observations re-attributed)."
            ),
            confidence=0.9,
            occurred_at=utc_now(),
            meta={"merged_object_id": loser_id, "reason": reason},
        )
        return {"object_id": winner_id, "merged_object_id": loser_id,
                "moved_observations": len(moved)}

    def open_hypotheses(self, limit: int = 100) -> list[dict]:
        return store.list_hypotheses(self.db, state="open", limit=limit)
