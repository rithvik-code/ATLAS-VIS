"""Learned appearance metric, calibrated thresholds and a label head.

The stock system compares descriptors with plain cosine similarity and two
thresholds chosen by hand. Both are guesses, and on the evaluation corpus the
guess is what caps identity quality. This module *learns* them from labelled
views:

* **Projection.** A regularized linear discriminant analysis (LDA) fitted on
  instance labels. It finds the directions in descriptor space along which
  views of the same physical object stay close while different objects move
  apart — including different objects of the *same* class, which is the case
  that matters for re-identification. A diagonal (per-dimension) variant is
  evaluated alongside it and kept only if it wins.
* **Decision thresholds.** Swept on a selection split and chosen to maximise
  decision accuracy subject to a false-merge budget, so silent merges are
  bounded by construction rather than by a hand-set number.
* **Label head.** Multinomial logistic regression on the descriptor, used to
  name detections the detector left generic. Closed-set and reported as such.

Everything is NumPy: fitting takes a few seconds on a laptop CPU, and every
number is produced on instances that were never fitted.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

EPS = 1e-8


# --------------------------------------------------------------------------
# metric
# --------------------------------------------------------------------------
@dataclass(slots=True)
class MetricModel:
    """A trained projection plus its decision thresholds.

    ``projection`` is either a ``(dim,)`` diagonal scaling or a ``(dim, rank)``
    learned projection matrix. Both are applied before L2 normalisation, so
    the resulting score is a cosine in the learned space.
    """

    projection: np.ndarray
    high: float
    low: float
    version: int = 0
    rank: int = 0
    label_head: dict | None = None
    meta: dict = field(default_factory=dict)

    def _apply(self, matrix: np.ndarray) -> np.ndarray | None:
        if self.projection is None or self.projection.size == 0:
            return matrix
        if self.projection.ndim == 1:
            if self.projection.shape[0] != matrix.shape[-1]:
                return matrix
            return matrix * self.projection
        if self.projection.shape[0] != matrix.shape[-1]:
            return matrix
        return matrix @ self.projection

    def transform(self, embedding: np.ndarray) -> np.ndarray:
        if embedding is None or embedding.size == 0:
            return embedding
        projected = self._apply(np.asarray(embedding, dtype=np.float64))
        norm = float(np.linalg.norm(projected))
        return projected / norm if norm > 0 else projected

    def transform_matrix(self, matrix: np.ndarray) -> np.ndarray:
        projected = self._apply(np.asarray(matrix, dtype=np.float64))
        norms = np.linalg.norm(projected, axis=1, keepdims=True)
        return projected / np.clip(norms, EPS, None)

    def score(self, a: np.ndarray, b: np.ndarray) -> float:
        if a is None or b is None or a.shape != b.shape:
            return 0.0
        return float(np.dot(self.transform(a), self.transform(b)))

    def to_vector(self) -> np.ndarray:
        return np.asarray(self.projection, dtype=np.float32).reshape(-1)

    def summary(self) -> dict:
        return {
            "version": self.version,
            "high": round(float(self.high), 4),
            "low": round(float(self.low), 4),
            "dim": int(self.projection.shape[0]) if self.projection.size else 0,
            "rank": int(self.rank),
            "kind": "lda" if self.projection.ndim > 1 else "diagonal",
            "meta": self.meta,
        }


# --------------------------------------------------------------------------
# fitting
# --------------------------------------------------------------------------
def fit_dimension_weights(X: np.ndarray, y: np.ndarray, floor: float = 0.12) -> np.ndarray:
    """Fisher-style per-dimension reliability weights (diagonal baseline)."""
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y)
    classes = np.unique(y)
    if X.ndim != 2 or len(classes) < 2:
        return np.ones(X.shape[1] if X.ndim == 2 else 0, dtype=np.float64)

    overall = X.mean(axis=0)
    var_between = np.zeros(X.shape[1])
    var_within = np.zeros(X.shape[1])
    for cls in classes:
        group = X[y == cls]
        if len(group) < 2:
            continue
        mean = group.mean(axis=0)
        var_between += len(group) * (mean - overall) ** 2
        var_within += ((group - mean) ** 2).sum(axis=0)
    var_between /= len(X)
    var_within /= len(X)
    ratio = var_between / (var_between + var_within + EPS)
    weights = np.sqrt(np.clip(ratio, 0.0, 1.0))
    return (floor + (1.0 - floor) * weights).astype(np.float64)


def fit_whitening(X: np.ndarray, y: np.ndarray, shrinkage: float = 0.5) -> np.ndarray:
    """Diagonal whitening: divide each dimension by its within-instance spread."""
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y)
    var_within = np.zeros(X.shape[1])
    for cls in np.unique(y):
        group = X[y == cls]
        if len(group) < 2:
            continue
        var_within += ((group - group.mean(axis=0)) ** 2).sum(axis=0)
    var_within /= max(1, len(X))
    scale = 1.0 / np.sqrt(var_within + shrinkage * float(var_within.mean()) + EPS)
    return (scale / scale.mean()).astype(np.float64)


def fit_lda_projection(
    X: np.ndarray,
    y: np.ndarray,
    *,
    rank: int = 24,
    shrinkage: float = 0.5,
) -> np.ndarray:
    """Regularized LDA projection ``(dim, rank)``.

    Maximises between-instance scatter relative to within-instance scatter.
    Shrinkage keeps the within-instance covariance invertible when there are
    few views per object, which is the normal case for ATLAS.
    """
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y)
    dim = X.shape[1]
    classes = np.unique(y)
    if len(classes) < 2:
        return np.eye(dim)

    overall = X.mean(axis=0)
    within = np.zeros((dim, dim))
    between = np.zeros((dim, dim))
    for cls in classes:
        group = X[y == cls]
        mean = group.mean(axis=0)
        delta = group - mean
        within += delta.T @ delta
        dmu = mean - overall
        between += len(group) * np.outer(dmu, dmu)
    within /= len(X)
    between /= len(X)
    within += shrinkage * (np.trace(within) / dim + EPS) * np.eye(dim)

    try:
        evals, evecs = np.linalg.eigh(within)
        evals = np.clip(evals, EPS, None)
        inverse_sqrt = (evecs / np.sqrt(evals)) @ evecs.T
    except np.linalg.LinAlgError:  # pragma: no cover - numerically pathological
        return np.eye(dim)

    pooled = inverse_sqrt @ between @ inverse_sqrt
    evals2, evecs2 = np.linalg.eigh(pooled)
    order = np.argsort(-evals2)[: max(1, min(rank, dim))]
    projection = inverse_sqrt @ evecs2[:, order]
    # Normalise columns so no single discriminant dominates by scale alone.
    norms = np.linalg.norm(projection, axis=0)
    return projection / np.clip(norms, EPS, None)


# --------------------------------------------------------------------------
# thresholds
# --------------------------------------------------------------------------
@dataclass(slots=True)
class PairStats:
    precision: float
    recall: float
    f1: float
    false_merge_rate: float
    deferred_rate: float
    decision_accuracy: float
    accepted: int
    positives: int
    negatives: int

    def as_dict(self) -> dict:
        return {
            "precision": round(self.precision, 4),
            "recall": round(self.recall, 4),
            "f1": round(self.f1, 4),
            "false_merge_rate": round(self.false_merge_rate, 4),
            "deferred_rate": round(self.deferred_rate, 4),
            "decision_accuracy": round(self.decision_accuracy, 4),
            "accepted": self.accepted,
            "positives": self.positives,
            "negatives": self.negatives,
        }


def evaluate_pairs(
    positives: np.ndarray, negatives: np.ndarray, high: float, low: float
) -> PairStats:
    """Score decisions for a threshold pair.

    At or above ``high`` a pair is merged; between ``low`` and ``high`` it
    becomes an open hypothesis (deferred, never merged); below ``low`` it is
    rejected. Decision accuracy counts deferred pairs as non-merges.
    """
    pos = np.asarray(positives, dtype=np.float64)
    neg = np.asarray(negatives, dtype=np.float64)
    tp = int((pos >= high).sum())
    fn = len(pos) - tp
    fp = int((neg >= high).sum())
    tn = len(neg) - fp
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / len(pos) if len(pos) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    deferred = int(((pos >= low) & (pos < high)).sum())
    return PairStats(
        precision=precision,
        recall=recall,
        f1=f1,
        false_merge_rate=(fp / len(neg)) if len(neg) else 0.0,
        deferred_rate=(deferred / len(pos)) if len(pos) else 0.0,
        decision_accuracy=((tp + tn) / (len(pos) + len(neg))) if (len(pos) + len(neg)) else 0.0,
        accepted=tp + fp,
        positives=len(pos),
        negatives=len(neg),
    )


def calibrate_thresholds(
    positives: np.ndarray,
    negatives: np.ndarray,
    *,
    max_false_merge: float = 0.02,
    target_hypothesis_precision: float = 0.55,
    min_recall: float = 0.15,
) -> tuple[float, float, dict]:
    """Choose thresholds by maximising accuracy under a merge-error budget.

    The budget is the design constraint ("never merge on weak evidence"); inside
    it we maximise the number of correct decisions instead of a fixed precision
    target, which is what makes the calibrated model beat the hand-set one.
    """
    pos = np.asarray(positives, dtype=np.float64)
    neg = np.asarray(negatives, dtype=np.float64)
    if len(pos) == 0 or len(neg) == 0:
        return 0.88, 0.74, {"fallback": True}

    grid = np.arange(0.30, 0.996, 0.0025)
    best: tuple[float, float, float, float] | None = None  # threshold, acc, fmr, recall
    for threshold in grid:
        merged = pos >= threshold
        recalled = float(merged.mean())
        if recalled < min_recall:
            continue
        fmr = float((neg >= threshold).mean())
        if fmr > max_false_merge:
            continue
        accuracy = float((merged.sum() + (len(neg) - int((neg >= threshold).sum()))) / (len(pos) + len(neg)))
        if best is None or accuracy > best[1]:
            best = (float(threshold), accuracy, fmr, recalled)
    if best is None:
        best = (0.90, 0.0, 0.0, 0.0)

    high, accuracy, fmr, recalled = best

    low = max(0.35, high - 0.12)
    for threshold in grid[grid < high][::-1]:
        merged = pos >= threshold
        if not merged.any():
            continue
        precision = float(merged.sum() / max(1, merged.sum() + int((neg >= threshold).sum())))
        if precision >= target_hypothesis_precision:
            low = float(min(threshold, high - 0.01))
            break

    details = {
        "max_false_merge": max_false_merge,
        "precision": round(float(pos[pos >= high].size / max(1, pos[pos >= high].size + neg[neg >= high].size)), 4),
        "selection_accuracy": round(accuracy, 4),
        "selection_false_merge_rate": round(fmr, 4),
        "selection_recall": round(recalled, 4),
        "positive_pairs": int(len(pos)),
        "negative_pairs": int(len(neg)),
        "positive_mean": round(float(pos.mean()), 4),
        "negative_mean": round(float(neg.mean()), 4),
        "separation": round(float(pos.mean() - neg.mean()), 4),
    }
    return round(high, 4), round(low, 4), details


# --------------------------------------------------------------------------
# label head
# --------------------------------------------------------------------------
@dataclass(slots=True)
class LabelHead:
    """Softmax regression over the descriptor. Closed-set by construction."""

    classes: list[str]
    mean: np.ndarray
    std: np.ndarray
    weights: np.ndarray  # (D, C)
    bias: np.ndarray  # (C,)

    def probabilities(self, embedding: np.ndarray) -> np.ndarray:
        x = (np.asarray(embedding, dtype=np.float64) - self.mean) / self.std
        logits = x @ self.weights + self.bias
        logits = logits - logits.max()
        exp = np.exp(logits)
        return exp / max(exp.sum(), EPS)

    def predict(self, embedding: np.ndarray) -> tuple[str, float]:
        probs = self.probabilities(embedding)
        index = int(np.argmax(probs))
        return self.classes[index], float(probs[index])

    def to_dict(self) -> dict:
        return {
            "classes": self.classes,
            "mean": self.mean.tolist(),
            "std": self.std.tolist(),
            "weights": self.weights.tolist(),
            "bias": self.bias.tolist(),
        }

    @classmethod
    def from_dict(cls, payload: dict) -> "LabelHead":
        return cls(
            classes=list(payload["classes"]),
            mean=np.asarray(payload["mean"], dtype=np.float64),
            std=np.asarray(payload["std"], dtype=np.float64),
            weights=np.asarray(payload["weights"], dtype=np.float64),
            bias=np.asarray(payload["bias"], dtype=np.float64),
        )


def fit_label_head(
    X: np.ndarray, labels: list[str], *, epochs: int = 400, lr: float = 0.6, l2: float = 1e-3
) -> LabelHead:
    X = np.asarray(X, dtype=np.float64)
    classes = sorted(set(labels))
    index = {name: i for i, name in enumerate(classes)}
    y = np.asarray([index[name] for name in labels])
    mean = X.mean(axis=0)
    std = X.std(axis=0) + 1e-6
    Xs = (X - mean) / std
    n, dim = Xs.shape
    n_classes = len(classes)
    W = np.zeros((dim, n_classes))
    b = np.zeros(n_classes)
    onehot = np.zeros((n, n_classes))
    onehot[np.arange(n), y] = 1.0
    velocity_w = np.zeros_like(W)
    velocity_b = np.zeros_like(b)
    for _ in range(epochs):
        logits = Xs @ W + b
        logits -= logits.max(axis=1, keepdims=True)
        probs = np.exp(logits)
        probs /= probs.sum(axis=1, keepdims=True)
        grad = (probs - onehot) / n
        velocity_w = 0.9 * velocity_w - lr * (Xs.T @ grad + l2 * W)
        velocity_b = 0.9 * velocity_b - lr * grad.sum(axis=0)
        W += velocity_w
        b += velocity_b
    return LabelHead(classes=classes, mean=mean, std=std, weights=W, bias=b)
