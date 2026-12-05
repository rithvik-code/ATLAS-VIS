"""Evidence-backed question answering.

Every answer is assembled from rows in the memory database. Each claim carries
the observation or event that supports it, and questions the system cannot
ground return ``grounded: False`` with an explicit "not in memory" answer
instead of a guess.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime, timezone

from atlas.db import Database
from atlas.memory import store
from atlas.reasoning import query as query_mod
from atlas.reasoning.query import ParsedQuery
from atlas.reasoning.vlm import VisionLanguageAdapter


@dataclass(slots=True)
class Answer:
    question: str
    intent: str
    answer: str
    grounded: bool
    confidence: float = 0.0
    evidence: list[dict] = field(default_factory=list)
    objects: list[dict] = field(default_factory=list)
    caveats: list[str] = field(default_factory=list)
    experimental: bool = False

    def as_dict(self) -> dict:
        return {
            "question": self.question,
            "intent": self.intent,
            "answer": self.answer,
            "grounded": self.grounded,
            "confidence": round(float(self.confidence), 3),
            "evidence": self.evidence,
            "objects": self.objects,
            "caveats": self.caveats,
            "experimental": self.experimental,
        }


def _human(iso: str | None) -> str:
    if not iso:
        return "an unknown time"
    try:
        moment = datetime.fromisoformat(iso.replace("Z", "+00:00"))
    except ValueError:
        return iso
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=timezone.utc)
    return moment.astimezone(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def _evidence_from_observation(row: dict) -> dict:
    return {
        "kind": "observation",
        "observation_id": row.get("id"),
        "object_id": row.get("object_id"),
        "label": row.get("label"),
        "observed_at": row.get("observed_at"),
        "session_id": row.get("session_id"),
        "session": row.get("session_name"),
        "confidence": round(float(row.get("confidence") or 0), 3),
        "identity_confidence": round(float(row.get("identity_confidence") or 0), 3),
        "identity_state": row.get("identity_state"),
        "zone": row.get("zone"),
        "box": [row.get("x1"), row.get("y1"), row.get("x2"), row.get("y2")],
        "image": row.get("evidence_path") or row.get("thumbnail_path"),
    }


def _evidence_from_event(row: dict) -> dict:
    return {
        "kind": "event",
        "event_id": row.get("id"),
        "object_id": row.get("object_id"),
        "object": row.get("object_name"),
        "event_kind": row.get("kind"),
        "description": row.get("description"),
        "occurred_at": row.get("occurred_at"),
        "session_id": row.get("session_id"),
        "session": row.get("session_name"),
        "confidence": round(float(row.get("confidence") or 0), 3),
        "image": row.get("evidence_path"),
    }


def _object_summary(obj: dict) -> dict:
    return {
        "id": obj.get("id"),
        "label": obj.get("label"),
        "name": obj.get("canonical_name"),
        "first_seen": obj.get("first_seen"),
        "last_seen": obj.get("last_seen"),
        "observations": obj.get("obs_count", obj.get("observation_count")),
        "sessions": obj.get("session_count"),
        "identity_confidence": round(float(obj.get("identity_confidence") or 0), 3),
        "thumbnail": obj.get("thumbnail_path"),
    }


class AnswerEngine:
    def __init__(self, db: Database, vlm: VisionLanguageAdapter | None = None) -> None:
        self.db = db
        self.vlm = vlm

    # ------------------------------------------------------------------
    def answer(self, question: str) -> dict:
        question = (question or "").strip()
        if not question:
            return Answer(
                question=question,
                intent="unknown",
                answer="Ask me about an object I have observed, a place, or what changed.",
                grounded=False,
            ).as_dict()
        parsed = query_mod.parse(self.db, question)
        handler = {
            "last_seen": self._last_seen,
            "first_seen": self._first_seen,
            "count": self._count,
            "where": self._where,
            "relations": self._relations,
            "changes": self._changes,
            "history": self._history,
            "find": self._find,
            "summary": self._summary,
        }.get(parsed.intent)
        if handler is None:
            return self._unknown(parsed)
        result = handler(parsed)
        if result is None:
            return self._not_in_memory(parsed)
        return result.as_dict()

    # ------------------------------------------------------------------
    def _last_seen(self, parsed: ParsedQuery) -> Answer | None:
        obj = parsed.matched_object
        if obj is None:
            return None
        observations = store.list_object_observations(self.db, obj["id"], limit=1)
        if not observations:
            return None
        latest = observations[0]
        answer = (
            f"I last saw {obj['canonical_name']} at {_human(latest['observed_at'])} "
            f"in “{latest.get('session_name') or 'an unnamed session'}”, "
            f"in the {latest.get('zone') or 'unknown'} region of the frame."
        )
        return Answer(
            question=parsed.raw,
            intent=parsed.intent,
            answer=answer,
            grounded=True,
            confidence=float(latest.get("identity_confidence") or latest.get("confidence") or 0.5),
            evidence=[_evidence_from_observation(latest)],
            objects=[_object_summary(obj)],
            caveats=self._object_caveats(obj),
        )

    def _first_seen(self, parsed: ParsedQuery) -> Answer | None:
        obj = parsed.matched_object
        if obj is None:
            return None
        observations = store.list_object_observations(self.db, obj["id"], limit=500)
        if not observations:
            return None
        earliest = observations[-1]
        answer = (
            f"{obj['canonical_name']} first appears in my memory at "
            f"{_human(earliest['observed_at'])} in "
            f"“{earliest.get('session_name') or 'an unnamed session'}”."
        )
        return Answer(
            question=parsed.raw,
            intent=parsed.intent,
            answer=answer,
            grounded=True,
            confidence=float(earliest.get("identity_confidence") or 0.5),
            evidence=[_evidence_from_observation(earliest)],
            objects=[_object_summary(obj)],
            caveats=self._object_caveats(obj),
        )

    def _count(self, parsed: ParsedQuery) -> Answer | None:
        objects = store.list_objects(self.db, limit=500)
        if parsed.label:
            objects = [o for o in objects if o["label"] == parsed.label]
        if not objects:
            return None
        names = ", ".join(o["canonical_name"] for o in objects[:8])
        noun = (parsed.label or "object") + ("s" if len(objects) != 1 else "")
        answer = f"I hold {len(objects)} {noun} in memory: {names}."
        if len(objects) > 8:
            answer += f" …and {len(objects) - 8} more."
        evidence = []
        for obj in objects[:5]:
            rows = store.list_object_observations(self.db, obj["id"], limit=1)
            if rows:
                evidence.append(_evidence_from_observation(rows[0]))
        return Answer(
            question=parsed.raw,
            intent=parsed.intent,
            answer=answer,
            grounded=True,
            confidence=0.9 if len(objects) == 1 else 0.75,
            evidence=evidence,
            objects=[_object_summary(o) for o in objects[:12]],
            caveats=[
                "Counts are of distinct remembered identities. Ambiguous matches are "
                "kept separate on purpose, so a count can overstate the true number "
                "of physical items."
            ],
        )

    def _where(self, parsed: ParsedQuery) -> Answer | None:
        obj = parsed.matched_object
        if obj is None:
            return None
        observations = store.list_object_observations(self.db, obj["id"], limit=1)
        if not observations:
            return None
        latest = observations[0]
        relations = [
            r for r in store.list_relations(self.db, limit=200)
            if r["subject_object_id"] == obj["id"]
        ][:3]
        parts = [
            f"{obj['canonical_name']} was last observed at {_human(latest['observed_at'])} "
            f"in the {latest.get('zone') or 'unknown'} region."
        ]
        evidence = [_evidence_from_observation(latest)]
        caveats = self._object_caveats(obj)
        for rel in relations:
            target = rel.get("target_name") or rel.get("target_label") or "another object"
            parts.append(
                f"It was {rel['predicate']} {target} "
                f"({rel['state']}, confidence {rel['confidence']:.2f})."
            )
            if rel["state"] == "estimated":
                caveats.append(
                    "Some spatial relations are estimated from a single low-confidence "
                    "detection; they are labelled as estimated."
                )
        return Answer(
            question=parsed.raw,
            intent=parsed.intent,
            answer=" ".join(parts),
            grounded=True,
            confidence=float(latest.get("identity_confidence") or 0.5),
            evidence=evidence,
            objects=[_object_summary(obj)],
            caveats=list(dict.fromkeys(caveats)),
        )

    def _relations(self, parsed: ParsedQuery) -> Answer | None:
        obj = parsed.matched_object
        relations = store.list_relations(self.db, limit=300)
        if obj is not None:
            relations = [
                r for r in relations
                if r["subject_object_id"] == obj["id"] or r["target_object_id"] == obj["id"]
            ]
        if not relations:
            return None
        relations = relations[:6]
        lines = []
        for rel in relations:
            subject = rel.get("subject_name") or rel.get("subject_label")
            target = rel.get("target_name") or rel.get("target_label")
            lines.append(
                f"{subject} {rel['predicate']} {target} "
                f"({rel['state']}, confidence {rel['confidence']:.2f}, "
                f"seen {rel['occurrences']}×)"
            )
        evidence = []
        for rel in relations[:4]:
            rows = store.list_object_observations(self.db, rel["subject_object_id"], limit=1)
            if rows:
                evidence.append(_evidence_from_observation(rows[0]))
        prefix = (
            f"Relations involving {obj['canonical_name']}: " if obj else "These spatial relations hold: "
        )
        return Answer(
            question=parsed.raw,
            intent=parsed.intent,
            answer=prefix + "; ".join(lines) + ".",
            grounded=True,
            confidence=0.8,
            evidence=evidence,
            objects=[_object_summary(obj)] if obj else [],
            caveats=[
                "Relations marked estimated come from lower-confidence detections; "
                "verified relations had both objects detected confidently in the same frame."
            ],
        )

    def _changes(self, parsed: ParsedQuery) -> Answer | None:
        events = store.list_events(self.db, limit=24)
        # Camera-motion notes describe the *view*, not an object change. Listing
        # them here would bury real appearances/disappearances and read as if
        # nothing had changed.
        events = [e for e in events if e.get("kind") not in {"scene_change"}]
        if not events:
            return None
        lines = []
        for event in events[:8]:
            name = event.get("object_name") or event.get("object_label") or "something"
            lines.append(f"{_human(event['occurred_at'])}: {name} — {event['description']}")
        return Answer(
            question=parsed.raw,
            intent=parsed.intent,
            answer="Recorded changes (newest first): " + " | ".join(lines),
            grounded=True,
            confidence=0.8,
            evidence=[_evidence_from_event(e) for e in events[:8]],
            caveats=[
                "Change detection works at object level and compensates for camera "
                "motion, but a detector miss can appear as a disappearance."
            ],
        )

    def _history(self, parsed: ParsedQuery) -> Answer | None:
        obj = parsed.matched_object
        if obj is None:
            return None
        observations = store.list_object_observations(self.db, obj["id"], limit=200)
        if not observations:
            return None
        sessions = sorted({o.get("session_name") or f"session {o['session_id']}" for o in observations})
        zones = [o.get("zone") for o in observations if o.get("zone")]
        common_zone = max(set(zones), key=zones.count) if zones else "unknown"
        answer = (
            f"{obj['canonical_name']} appears in {len(sessions)} session(s) "
            f"({', '.join(sessions)}), with {len(observations)} retained observations "
            f"between {_human(observations[-1]['observed_at'])} and "
            f"{_human(observations[0]['observed_at'])}. It is most often in the "
            f"{common_zone} region."
        )
        return Answer(
            question=parsed.raw,
            intent=parsed.intent,
            answer=answer,
            grounded=True,
            confidence=float(obj.get("identity_confidence") or 0.5),
            evidence=[_evidence_from_observation(o) for o in observations[:5]],
            objects=[_object_summary(obj)],
            caveats=self._object_caveats(obj) + [
                "Adaptive compression keeps the most informative observations; "
                "older redundant frames are pruned and the remaining count is not "
                "the number of times the object was actually seen."
            ],
        )

    def _find(self, parsed: ParsedQuery) -> Answer | None:
        objects = store.list_objects(self.db, limit=500)
        if parsed.label:
            objects = [o for o in objects if o["label"] == parsed.label]
        if parsed.colour:
            keep = []
            for obj in objects:
                rows = store.list_object_observations(self.db, obj["id"], limit=3)
                if any(
                    query_mod.colour_hue_match(
                        json.loads(row["meta_json"]) if row.get("meta_json") else None,
                        parsed.colour,
                    )
                    for row in rows
                ):
                    keep.append(obj)
            objects = keep
        if not objects:
            return None
        names = ", ".join(o["canonical_name"] for o in objects[:8])
        evidence = []
        for obj in objects[:5]:
            rows = store.list_object_observations(self.db, obj["id"], limit=1)
            if rows:
                evidence.append(_evidence_from_observation(rows[0]))
        qualifier = " ".join(x for x in (parsed.colour, parsed.label) if x)
        return Answer(
            question=parsed.raw,
            intent=parsed.intent,
            answer=f"I found {len(objects)} remembered object(s) matching “{qualifier}”: {names}.",
            grounded=True,
            confidence=0.7,
            evidence=evidence,
            objects=[_object_summary(o) for o in objects[:12]],
            caveats=self._retrieval_caveat(),
        )

    def _summary(self, parsed: ParsedQuery) -> Answer | None:
        stats = store.overview_stats(self.db)
        if not stats["objects"]:
            return None
        sessions = store.list_sessions(self.db, limit=5)
        answer = (
            f"My memory holds {stats['sessions']} session(s), {stats['objects']} object "
            f"identities, {stats['observations']} evidence-backed observations, "
            f"{stats['events']} change events and {stats['relations']} spatial relations, "
            f"spanning {_human(stats['first_observation'])} to "
            f"{_human(stats['last_observation'])}."
        )
        if sessions:
            answer += " Most recent session: “" + sessions[0]["name"] + "”."
        return Answer(
            question=parsed.raw,
            intent=parsed.intent,
            answer=answer,
            grounded=True,
            confidence=0.95,
            evidence=[],
            caveats=[
                f"{stats['open_hypotheses']} identity hypotheses are still open and "
                "have not been merged."
            ],
        )

    # ------------------------------------------------------------------
    def _unknown(self, parsed: ParsedQuery) -> dict:
        return Answer(
            question=parsed.raw,
            intent="unknown",
            answer=(
                "I can only answer from what I have actually observed, and this "
                "question does not map to anything I stored. Ask me when I last saw an "
                "object, where it was, what is near it, what changed, how many of "
                "something I remember, or for a summary of memory."
            ),
            grounded=False,
            confidence=0.0,
            caveats=["No model generated this answer: ATLAS refuses instead of guessing."],
        ).as_dict()

    def _not_in_memory(self, parsed: ParsedQuery) -> dict:
        target = parsed.canonical_name or parsed.label or "that"
        return Answer(
            question=parsed.raw,
            intent=parsed.intent,
            answer=f"I have no memory of {target}.",
            grounded=False,
            confidence=0.0,
            caveats=[
                "This is a real absence in stored evidence, not a failed lookup: "
                "nothing matching was observed in the ingested sessions."
            ],
        ).as_dict()

    @staticmethod
    def _object_caveats(obj: dict) -> list[str]:
        caveats = []
        confidence = float(obj.get("identity_confidence") or 0.0)
        if confidence < 0.75:
            caveats.append(
                f"Identity confidence for {obj.get('canonical_name')} is "
                f"{confidence:.2f}; it may be a fragment of another object."
            )
        return caveats

    @staticmethod
    def _retrieval_caveat() -> str:
        return (
            "Text search matches stored labels and measured colour attributes "
            "(no CLIP text encoder is active), so it is not open-vocabulary."
        )


__all__ = ["AnswerEngine", "Answer"]
