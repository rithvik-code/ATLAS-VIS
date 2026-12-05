"""Evaluation metrics.

All metrics operate on plain dictionaries so the same code scores ATLAS and the
baselines:

    record = {frame_index, t_sec, label, box (pixels), identity, confidence}
    event  = {kind, label, t_sec}

Detection follows the standard greedy IoU matching used by COCO-style mAP at a
single operating threshold. Identity reports recall-style purity and the number
of identity switches, which is closer to what matters for persistent memory than
a single IDF1 number.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field

from atlas.schemas import iou


@dataclass(slots=True)
class DetectionScore:
    true_positives: int = 0
    false_positives: int = 0
    false_negatives: int = 0
    iou_sum: float = 0.0
    matches: list[tuple[dict, dict]] = field(default_factory=list)

    @property
    def precision(self) -> float:
        denom = self.true_positives + self.false_positives
        return self.true_positives / denom if denom else 0.0

    @property
    def recall(self) -> float:
        denom = self.true_positives + self.false_negatives
        return self.true_positives / denom if denom else 0.0

    @property
    def f1(self) -> float:
        p, r = self.precision, self.recall
        return 2 * p * r / (p + r) if (p + r) else 0.0

    @property
    def mean_iou(self) -> float:
        return self.iou_sum / self.true_positives if self.true_positives else 0.0

    def merge(self, other: "DetectionScore") -> None:
        self.true_positives += other.true_positives
        self.false_positives += other.false_positives
        self.false_negatives += other.false_negatives
        self.iou_sum += other.iou_sum
        self.matches.extend(other.matches)

    def as_dict(self) -> dict:
        return {
            "precision": round(self.precision, 4),
            "recall": round(self.recall, 4),
            "f1": round(self.f1, 4),
            "mean_iou": round(self.mean_iou, 4),
            "tp": self.true_positives,
            "fp": self.false_positives,
            "fn": self.false_negatives,
        }


def _group(records: list[dict]) -> dict[int, list[dict]]:
    grouped: dict[int, list[dict]] = defaultdict(list)
    for record in records:
        grouped[int(record["frame_index"])].append(record)
    return grouped


def score_detections(
    records: list[dict],
    ground_truth: dict[int, list[dict]],
    *,
    iou_threshold: float = 0.5,
) -> DetectionScore:
    score = DetectionScore()
    for frame_index, frame_records in _group(records).items():
        gts = ground_truth.get(frame_index, [])
        used_gt: set[int] = set()
        for record in sorted(frame_records, key=lambda r: -float(r.get("confidence") or 0)):
            best_index, best_iou = -1, 0.0
            for index, gt in enumerate(gts):
                if index in used_gt:
                    continue
                overlap = iou(tuple(record["box"]), tuple(gt["box"]))
                if overlap > best_iou:
                    best_index, best_iou = index, overlap
            if best_index >= 0 and best_iou >= iou_threshold:
                used_gt.add(best_index)
                score.true_positives += 1
                score.iou_sum += best_iou
                score.matches.append((record, gts[best_index]))
            else:
                score.false_positives += 1
        score.false_negatives += max(0, len(gts) - len(used_gt))
    return score


def score_identity(score: DetectionScore) -> dict:
    """Purity, per-class coverage and identity switches from matched records."""
    if not score.matches:
        return {"purity": 0.0, "id_switches": 0, "identities": 0,
                "ground_truth_objects": 0, "coverage": 0.0}
    mapping: dict[str, Counter] = defaultdict(Counter)
    per_gt: dict[str, list[tuple[float, str]]] = defaultdict(list)
    for record, gt in score.matches:
        identity = str(record.get("identity"))
        key = str(gt["key"])
        mapping[identity][key] += 1
        per_gt[key].append((float(record["t_sec"]), identity))

    assigned = sum(counter.most_common(1)[0][1] for counter in mapping.values())
    total = sum(sum(counter.values()) for counter in mapping.values())
    purity = assigned / total if total else 0.0

    switches = 0
    for key, timeline in per_gt.items():
        timeline.sort(key=lambda item: item[0])
        previous = None
        for _, identity in timeline:
            if previous is not None and identity != previous:
                switches += 1
            previous = identity

    covered = len({counter.most_common(1)[0][0] for counter in mapping.values()})
    return {
        "purity": round(purity, 4),
        "id_switches": switches,
        "identities": len(mapping),
        "ground_truth_objects": len(per_gt),
        "coverage": round(covered / max(1, len(per_gt)), 4),
    }


def match_events(predicted: list[dict], expected: list[dict], tolerance: float = 5.0) -> dict:
    used: set[int] = set()
    matched = 0
    for pred in predicted:
        best_index, best_dt = -1, tolerance + 1e-6
        for index, gt in enumerate(expected):
            if index in used:
                continue
            if pred["kind"] != gt["kind"] or pred["label"] != gt["label"]:
                continue
            dt = abs(float(pred["t_sec"]) - float(gt["t_sec"]))
            if dt <= best_dt:
                best_index, best_dt = index, dt
        if best_index >= 0:
            used.add(best_index)
            matched += 1
    precision = matched / len(predicted) if predicted else 0.0
    recall = matched / len(expected) if expected else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return {
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "predicted": len(predicted),
        "expected": len(expected),
        "matched": matched,
    }


def recall_at_k(hits: list[list[bool]], k: int) -> float:
    if not hits:
        return 0.0
    return sum(1 for row in hits if any(row[:k])) / len(hits)


def percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, int(round(pct / 100.0 * (len(ordered) - 1)))))
    return float(ordered[index])
