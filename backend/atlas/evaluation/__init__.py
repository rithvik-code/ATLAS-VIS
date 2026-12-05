"""Reproducible evaluation harness and metrics."""

from atlas.evaluation.harness import run_evaluation
from atlas.evaluation.metrics import DetectionScore, match_events, score_detections, score_identity

__all__ = [
    "run_evaluation",
    "DetectionScore",
    "score_detections",
    "score_identity",
    "match_events",
]
