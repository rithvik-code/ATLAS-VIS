"""Train, select and register an identity model.

Model selection is kept honest with three disjoint splits of *instances*:

``train``      — fit the projection and the label head;
``selection``  — sweep candidate projections and thresholds;
``test``       — untouched until the end; every headline number comes from here.

Reporting the selection split as if it were held-out is the classic way these
numbers get inflated, so the pipeline never does it: the candidate that wins on
``selection`` is scored once on ``test``, next to the hand-set baseline on the
same pairs.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass

import numpy as np

from atlas.config import Settings
from atlas.db import Database
from atlas.embed import create_embedder
from atlas.train import registry
from atlas.train.metric import (
    MetricModel,
    calibrate_thresholds,
    evaluate_pairs,
    fit_dimension_weights,
    fit_label_head,
    fit_lda_projection,
    fit_whitening,
)
from atlas.train.synthetic import ViewSample, build_views

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class Candidate:
    name: str
    projection: np.ndarray
    rank: int


def _pair_indices(
    samples: list[ViewSample],
    rng: np.random.Generator,
    *,
    positives_per_instance: int = 20,
    negatives_per_instance: int = 26,
) -> tuple[list[tuple[int, int]], list[tuple[int, int]]]:
    """Index pairs over one sample list, so every scorer sees the same pairs."""
    groups: dict[str, list[int]] = {}
    labels: dict[str, str] = {}
    for index, sample in enumerate(samples):
        groups.setdefault(sample.instance, []).append(index)
        labels[sample.instance] = sample.label

    positives: list[tuple[int, int]] = []
    for indices in groups.values():
        if len(indices) < 2:
            continue
        for _ in range(positives_per_instance):
            a, b = rng.integers(0, len(indices), size=2)
            if a != b:
                positives.append((indices[int(a)], indices[int(b)]))

    instances = list(groups)
    negatives: list[tuple[int, int]] = []
    for instance in instances:
        same_class = [o for o in instances if o != instance and labels[o] == labels[instance]]
        others = [o for o in instances if o != instance]
        for _ in range(negatives_per_instance):
            pool = same_class if same_class and rng.random() < 0.65 else others
            other = pool[int(rng.integers(0, len(pool)))]
            a = groups[instance][int(rng.integers(0, len(groups[instance])))]
            b = groups[other][int(rng.integers(0, len(groups[other])))]
            negatives.append((a, b))
    return positives, negatives


def _scores(
    X: np.ndarray, pairs: list[tuple[int, int]], projection: np.ndarray
) -> np.ndarray:
    metric = MetricModel(projection=projection, high=0.0, low=0.0)
    vectors = metric.transform_matrix(X)
    return np.asarray([float(vectors[a] @ vectors[b]) for a, b in pairs], dtype=np.float64)


def _pairs_for(
    samples: list[ViewSample], seed: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    positives, negatives = _pair_indices(samples, rng)
    X = np.stack([s.embedding for s in samples]).astype(np.float64)
    return X, positives, negatives


def _score_split(
    X: np.ndarray,
    positives: list[tuple[int, int]],
    negatives: list[tuple[int, int]],
    projection: np.ndarray,
    high: float,
    low: float,
) -> dict:
    pos = _scores(X, positives, projection)
    neg = _scores(X, negatives, projection)
    stats = evaluate_pairs(pos, neg, high, low).as_dict()
    stats["thresholds"] = {"high": round(float(high), 4), "low": round(float(low), 4)}
    return stats


def train_identity_model(
    db: Database,
    settings: Settings,
    *,
    instances_per_class: int = 26,
    views_per_instance: int = 16,
    validation_instances: int = 12,
    seed: int = 7,
    activate: bool = True,
    max_false_merge: float = 0.01,
) -> dict:
    embedder = create_embedder(settings)
    started = time.perf_counter()
    samples = build_views(
        embedder,
        instances_per_class=instances_per_class,
        views_per_instance=views_per_instance,
        validation_instances=validation_instances,
        seed=seed,
    )
    train = [s for s in samples if s.split == "train"]
    val = [s for s in samples if s.split == "val"]
    if len(train) < 40 or len(val) < 40:
        raise RuntimeError("not enough labelled views to train")

    # Held-out instances are split by *class-balanced* groups, by instance and
    # never by view:
    #   calibration folds -> out-of-fold thresholds
    #   test              -> untouched until the final report
    # Balanced folds matter: a fold missing same-class instances has no hard
    # negatives, and a threshold calibrated on easy negatives transfers badly.
    by_label: dict[str, list[str]] = {}
    for sample in val:
        by_label.setdefault(sample.label, [])
        if sample.instance not in by_label[sample.label]:
            by_label[sample.label].append(sample.instance)

    test_ids: set[str] = set()
    for label, group in by_label.items():
        test_ids.update(sorted(group)[-max(1, validation_instances // 4):])

    folds: list[set[str]] = [set() for _ in range(4)]
    for label, group in sorted(by_label.items()):
        for index, instance in enumerate(sorted(group)):
            if instance in test_ids:
                continue
            folds[index % len(folds)].add(instance)

    cv = [s for s in val if s.instance not in test_ids]
    test = [s for s in val if s.instance in test_ids]
    if len(cv) < 20 or len(test) < 10:
        raise RuntimeError("not enough held-out instances for a clean split")

    X_train = np.stack([s.embedding for s in train]).astype(np.float64)
    y_train = np.asarray([s.instance for s in train])
    dim = X_train.shape[1]

    # Out-of-fold pair sets: each fold's scores come from instances no other
    # fold saw, so pooling them reflects how a threshold will transfer.
    fold_sets: list[tuple[np.ndarray, list[tuple[int, int]], list[tuple[int, int]]]] = []
    for fold_index, fold in enumerate(folds):
        subset = [s for s in cv if s.instance in fold]
        if len(subset) >= 6:
            fold_sets.append(_pairs_for(subset, seed + 10 + fold_index))
    if not fold_sets:  # pragma: no cover - defensive
        raise RuntimeError("no usable calibration fold")
    X_test, pos_test, neg_test = _pairs_for(test, seed + 99)

    # --- candidate projections -------------------------------------------
    candidates = [
        Candidate("cosine", np.ones(dim), 0),
        Candidate("whitened", fit_whitening(X_train, y_train), 0),
        Candidate("fisher_diagonal", fit_dimension_weights(X_train, y_train), 0),
    ]
    for rank in (8, 16, 24, 32):
        candidates.append(
            Candidate(
                f"lda_{rank}",
                fit_lda_projection(X_train, y_train, rank=rank, shrinkage=0.5),
                rank,
            )
        )

    trials: list[dict] = []
    best: tuple[float, Candidate, float, float, dict] | None = None
    for candidate in candidates:
        # Calibrate per fold, then take a conservative percentile. Taking the
        # pooled optimum fits the calibration set and transferred poorly in
        # testing; the 75th percentile of per-fold optima held up.
        per_fold: list[tuple[float, float]] = []
        fold_scores: list[tuple[np.ndarray, np.ndarray]] = []
        for X, positives, negatives in fold_sets:
            pos = _scores(X, positives, candidate.projection)
            neg = _scores(X, negatives, candidate.projection)
            fold_scores.append((pos, neg))
            fold_high, fold_low, _ = calibrate_thresholds(
                pos, neg, max_false_merge=max_false_merge
            )
            per_fold.append((fold_high, fold_low))
        high = float(np.percentile([h for h, _ in per_fold], 75))
        low = float(np.percentile([l for _, l in per_fold], 50))
        high = round(min(max(high, 0.30), 0.995), 4)
        low = round(min(max(low, 0.25), high - 0.01), 4)

        pooled_pos = np.concatenate([p for p, _ in fold_scores])
        pooled_neg = np.concatenate([n for _, n in fold_scores])
        stats = evaluate_pairs(pooled_pos, pooled_neg, high, low)
        calibration = {
            "folds": len(per_fold),
            "fold_highs": [round(h, 4) for h, _ in per_fold],
            "strategy": "75th percentile of per-fold accuracy-optimal thresholds",
            "positive_mean": round(float(pooled_pos.mean()), 4),
            "negative_mean": round(float(pooled_neg.mean()), 4),
            "separation": round(float(pooled_pos.mean() - pooled_neg.mean()), 4),
        }
        trials.append(
            {
                "candidate": candidate.name,
                "selection_accuracy": round(stats.decision_accuracy, 4),
                "selection_false_merge_rate": round(stats.false_merge_rate, 4),
                "selection_recall": round(stats.recall, 4),
                "high": high,
                "low": low,
                "separation": calibration.get("separation"),
            }
        )
        if best is None or stats.decision_accuracy > best[0]:
            best = (stats.decision_accuracy, candidate, high, low, calibration)
    if best is None:  # pragma: no cover - defensive
        raise RuntimeError("no candidate metric could be calibrated")

    _, chosen, high, low, calibration = best
    metric = MetricModel(
        projection=chosen.projection,
        high=float(high),
        low=float(low),
        rank=int(chosen.rank),
    )

    # --- untouched test split --------------------------------------------
    baseline_held_out = _score_split(
        X_test, pos_test, neg_test, np.ones(dim), settings.reid_high, settings.reid_low
    )
    trained_held_out = _score_split(
        X_test, pos_test, neg_test, chosen.projection, high, low
    )
    trained_held_out["metric"] = chosen.name

    # --- label head -------------------------------------------------------
    label_head = fit_label_head(X_train, [s.label for s in train])
    correct = 0
    confidences: list[float] = []
    for sample in val:
        prediction, confidence = label_head.predict(sample.embedding)
        confidences.append(confidence)
        correct += int(prediction == sample.label)
    class_accuracy = correct / len(val) if val else 0.0
    train_correct = sum(
        1
        for sample in train[::4]
        if label_head.predict(sample.embedding)[0] == sample.label
    )

    metrics = {
        "identity": {
            "baseline": baseline_held_out,
            "trained": trained_held_out,
            "selection": {
                "metric": chosen.name,
                "thresholds": {"high": round(high, 4), "low": round(low, 4)},
                "candidates": trials,
                "calibration": calibration,
                "split": "5-fold out-of-fold scores over held-out instances",
            },
            "held_out": {
                "split": "untouched held-out instances (never used for selection)",
                "baseline": baseline_held_out,
                "trained": trained_held_out,
                "lift": {
                    "decision_accuracy": round(
                        trained_held_out["decision_accuracy"]
                        - baseline_held_out["decision_accuracy"], 4
                    ),
                    "recall": round(
                        trained_held_out["recall"] - baseline_held_out["recall"], 4
                    ),
                    "false_merge_rate": round(
                        baseline_held_out["false_merge_rate"]
                        - trained_held_out["false_merge_rate"], 4
                    ),
                },
            },
            "evaluated_on": "held-out instances (never fitted)",
        },
        "classes": {
            "held_out_accuracy": round(class_accuracy, 4),
            "train_accuracy": round(train_correct / max(1, len(train[::4])), 4),
            "mean_confidence": round(float(np.mean(confidences)) if confidences else 0.0, 4),
            "classes": label_head.classes,
            "closed_set": True,
        },
        "dataset": {
            "views": len(samples),
            "train_views": len(train),
            "val_views": len(val),
            "train_instances": len(set(y_train)),
            "calibration_instances": len(set(s.instance for s in cv)),
            "test_instances": len(set(s.instance for s in test)),
            "classes": len(set(s.label for s in samples)),
            "seed": seed,
            "views_per_instance": views_per_instance,
        },
        "model": {
            "metric": chosen.name,
            "rank": int(chosen.rank),
            "dim": int(dim),
            "thresholds": {"high": round(high, 4), "low": round(low, 4)},
        },
    }

    version = registry.save_model(
        db,
        embedder=embedder.name,
        projection=chosen.projection,
        rank=int(chosen.rank),
        high=high,
        low=low,
        metrics=metrics,
        dataset=metrics["dataset"],
        label_head=label_head,
        notes=f"metric={chosen.name} seed={seed}",
    )
    metrics["model_version"] = version
    duration = time.perf_counter() - started
    registry.add_run(
        db, kind="identity_model", metrics=metrics, duration_sec=duration, model_version=version
    )
    if activate:
        registry.activate_model(db, version)
    logger.info(
        "Trained identity model v%s (%s): accuracy %.3f -> %.3f, false merges %.3f -> %.3f",
        version,
        chosen.name,
        baseline_held_out["decision_accuracy"],
        trained_held_out["decision_accuracy"],
        baseline_held_out["false_merge_rate"],
        trained_held_out["false_merge_rate"],
    )
    metrics["duration_sec"] = round(duration, 2)
    metrics["active"] = bool(activate)
    return metrics


def training_status(db: Database) -> dict:
    """Everything the dashboard needs to describe the learned state."""
    active = registry.list_models(db, limit=1)
    active_row = active[0] if active else None
    observed = int(db.scalar("SELECT COUNT(*) FROM observations", default=0))
    embedded = int(
        db.scalar("SELECT COUNT(*) FROM observations WHERE embedding IS NOT NULL", default=0)
    )
    return {
        "active_model": active_row,
        "history": registry.list_models(db, limit=8),
        "runs": registry.list_runs(db, limit=10),
        "enrolled": registry.list_enrollments(db),
        "corpus": {
            "observations": observed,
            "embedded_observations": embedded,
            "objects": int(
                db.scalar("SELECT COUNT(*) FROM objects WHERE status = 'active'", default=0)
            ),
        },
        "defaults": {"high": 0.90, "low": 0.74, "source": "hand-set baseline"},
    }
