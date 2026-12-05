"""Spatial intelligence: relations between remembered objects.

Relations are computed from bounding boxes in *normalised* coordinates, so a
relation is independent of capture resolution. Every relation carries a
confidence and an epistemic state:

* ``verified``  — both objects were detected confidently in the same frame;
* ``estimated`` — at least one detection is weaker than the verification floor.

Camera motion is compensated upstream (see ``changes.estimate_global_shift``)
before the pipeline stores observations, so relations reflect scene layout.
"""

from __future__ import annotations

from dataclasses import dataclass

from atlas.schemas import box_area, center


@dataclass(slots=True)
class RelationCandidate:
    subject_object_id: int
    predicate: str
    target_object_id: int
    target_label: str
    confidence: float
    state: str


NEAR_THRESHOLD = 0.28
AXIS_THRESHOLD = 0.16
VERIFY_CONFIDENCE = 0.60


def _overlap_1d(a1: float, a2: float, b1: float, b2: float) -> float:
    inter = max(0.0, min(a2, b2) - max(a1, b1))
    denom = min(a2 - a1, b2 - b1)
    return inter / denom if denom > 0 else 0.0


def derive_relations(
    items: list[dict],
) -> list[RelationCandidate]:
    """``items``: dicts with object_id, label, box (normalised), confidence."""
    relations: list[RelationCandidate] = []
    for i, a in enumerate(items):
        for b in items[i + 1 :]:
            if a["object_id"] is None or b["object_id"] is None:
                continue
            if a["object_id"] == b["object_id"]:
                continue
            ax1, ay1, ax2, ay2 = a["box"]
            bx1, by1, bx2, by2 = b["box"]
            acx, acy = center(a["box"])
            bcx, bcy = center(b["box"])
            dx, dy = bcx - acx, bcy - acy
            shared_conf = min(a["confidence"], b["confidence"])
            state = "verified" if shared_conf >= VERIFY_CONFIDENCE else "estimated"

            pairs: list[tuple[str, float]] = []
            if dx > AXIS_THRESHOLD:
                pairs.append(("left of", min(0.95, 0.55 + dx)))
            elif dx < -AXIS_THRESHOLD:
                pairs.append(("right of", min(0.95, 0.55 + abs(dx))))
            if dy > AXIS_THRESHOLD:
                pairs.append(("above", min(0.95, 0.55 + dy)))
            elif dy < -AXIS_THRESHOLD:
                pairs.append(("below", min(0.95, 0.55 + abs(dy))))

            distance = ((dx ** 2) + (dy ** 2)) ** 0.5
            if distance < NEAR_THRESHOLD:
                pairs.append(("near", 1.0 - distance / NEAR_THRESHOLD))

            # support / containment: subject sits on a larger surface
            if box_area(a["box"]) < box_area(b["box"]):
                small, big = a, b
                overlap_x = _overlap_1d(small["box"][0], small["box"][2], big["box"][0], big["box"][2])
                bottom_gap = abs(small["box"][3] - big["box"][1])
                if overlap_x > 0.35 and bottom_gap < 0.12:
                    pairs.append(("on", 0.6 + 0.3 * overlap_x))
            if box_area(b["box"]) < box_area(a["box"]):
                small, big = b, a
                overlap_x = _overlap_1d(small["box"][0], small["box"][2], big["box"][0], big["box"][2])
                bottom_gap = abs(small["box"][3] - big["box"][1])
                if overlap_x > 0.35 and bottom_gap < 0.12:
                    pairs.append(("under", 0.55 + 0.3 * overlap_x))

            for predicate, strength in pairs:
                if predicate in {"on", "under"}:
                    subject, target = (a, b) if predicate == "on" else (b, a)
                else:
                    subject, target = a, b
                confidence = float(min(0.97, max(0.2, 0.45 + 0.45 * strength)))
                relations.append(
                    RelationCandidate(
                        subject_object_id=int(subject["object_id"]),
                        predicate=predicate,
                        target_object_id=int(target["object_id"]),
                        target_label=target["label"],
                        confidence=confidence,
                        state=state,
                    )
                )
    return relations


def describe(canonical_subject: str, predicate: str, canonical_target: str) -> str:
    return f"{canonical_subject} {predicate} {canonical_target}"
