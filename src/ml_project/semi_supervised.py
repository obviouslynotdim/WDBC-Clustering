"""Semi-supervised learning: cluster all samples, then use a few labels to name the clusters.

The setting is simulated: all WDBC samples have a diagnosis, but only a small,
stratified ``labeled`` subset is shown to the methods. The rest is treated as
unlabeled, and its hidden diagnoses are used only to score predictions.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, recall_score
from sklearn.semi_supervised import LabelSpreading, SelfTrainingClassifier

from .classes import MALIGNANT, as_binary

UNLABELED = -1
"""Marker used by scikit-learn for a sample whose label is hidden."""


def labeled_mask(y: Any, labeled_fraction: float, seed: int) -> NDArray[np.bool_]:
    """Choose a stratified subset to keep labeled; at least one sample per class."""
    y = np.asarray(y)
    if not 0 < labeled_fraction < 1:
        raise ValueError("labeled_fraction must be between 0 and 1")
    rng = np.random.default_rng(seed)
    mask = np.zeros(len(y), dtype=bool)
    for cls in np.unique(y):
        members = np.flatnonzero(y == cls)
        n = max(1, int(round(labeled_fraction * len(members))))
        mask[rng.choice(members, size=n, replace=False)] = True
    return mask


def hide_labels(y: Any, mask: Any) -> NDArray[np.int64]:
    """Copy of y with every unlabeled entry replaced by ``UNLABELED``."""
    y = np.asarray(y, dtype=np.int64).copy()
    mask = np.asarray(mask, dtype=bool)
    if mask.shape != y.shape:
        raise ValueError("mask must match y")
    y[~mask] = UNLABELED
    return y


@dataclass(frozen=True)
class ClusterThenLabel:
    """K-Means on every sample, then a majority vote of labeled members per cluster."""

    clusters: NDArray[np.int64]
    cluster_to_class: dict[int, int]
    predictions: NDArray[np.int64]
    unvoted_clusters: tuple[int, ...]


def cluster_then_label(x: Any, y_partial: Any, *, n_clusters: int = 2, seed: int = 42) -> ClusterThenLabel:
    """Cluster without labels, then name clusters with the labeled samples.

    ``y_partial`` uses ``UNLABELED`` for hidden labels. A cluster with no labeled
    member takes the class of the nearest cluster centre that has a vote.
    """
    x = np.asarray(x, dtype=np.float64)
    y_partial = np.asarray(y_partial, dtype=np.int64)
    if x.ndim != 2 or len(x) != len(y_partial):
        raise ValueError("X must be (n, d) with one entry of y_partial per row")
    known = y_partial != UNLABELED
    if len(np.unique(as_binary(y_partial[known], "known labels"))) < 2:
        raise ValueError("both classes need at least one labeled sample")
    model = KMeans(n_clusters=n_clusters, n_init=10, random_state=seed).fit(x)
    clusters = model.labels_.astype(np.int64)
    mapping: dict[int, int] = {}
    for c in range(n_clusters):
        votes = y_partial[(clusters == c) & known]
        if len(votes):
            mapping[c] = int(np.bincount(votes, minlength=2).argmax())
    unvoted = tuple(c for c in range(n_clusters) if c not in mapping)
    voted = sorted(mapping)
    for c in unvoted:
        distances = np.linalg.norm(model.cluster_centers_[voted] - model.cluster_centers_[c], axis=1)
        mapping[c] = mapping[voted[int(distances.argmin())]]
    predictions = np.array([mapping[int(c)] for c in clusters], dtype=np.int64)
    return ClusterThenLabel(clusters, dict(sorted(mapping.items())), predictions, unvoted)


def label_spreading(x: Any, y_partial: Any, *, n_neighbors: int = 7, alpha: float = 0.2) -> NDArray[np.int64]:
    """Spread the known labels along a k-nearest-neighbour graph of all samples."""
    model = LabelSpreading(kernel="knn", n_neighbors=n_neighbors, alpha=alpha, max_iter=1000)
    model.fit(np.asarray(x, dtype=np.float64), np.asarray(y_partial, dtype=np.int64))
    return model.transduction_.astype(np.int64)


def self_training(x: Any, y_partial: Any, *, threshold: float = 0.9) -> NDArray[np.int64]:
    """Logistic regression that repeatedly adds its own confident predictions as labels.

    Samples never confident enough to be pseudo-labeled are predicted by the final model.
    """
    x = np.asarray(x, dtype=np.float64)
    model = SelfTrainingClassifier(LogisticRegression(max_iter=1000), threshold=threshold)
    model.fit(x, np.asarray(y_partial, dtype=np.int64))
    result = model.transduction_.astype(np.int64)
    still_hidden = result == UNLABELED
    if still_hidden.any():
        result[still_hidden] = model.predict(x[still_hidden])
    return result


def labeled_only_baseline(x: Any, y_partial: Any) -> NDArray[np.int64]:
    """Supervised reference: logistic regression trained on the labeled subset only."""
    x = np.asarray(x, dtype=np.float64)
    y_partial = np.asarray(y_partial, dtype=np.int64)
    known = y_partial != UNLABELED
    model = LogisticRegression(max_iter=1000).fit(x[known], y_partial[known])
    return model.predict(x).astype(np.int64)


def score_unlabeled(y_true: Any, predictions: Any, mask: Any) -> dict[str, float]:
    """Score predictions on the samples whose labels were hidden."""
    y_true, predictions = np.asarray(y_true), np.asarray(predictions)
    hidden = ~np.asarray(mask, dtype=bool)
    if not hidden.any():
        raise ValueError("no unlabeled samples to score")
    if as_binary(predictions, "predictions").shape != y_true.shape:
        raise ValueError("predictions must have one class per sample")
    t, p = y_true[hidden], predictions[hidden]
    return {"n_scored": int(hidden.sum()), "accuracy": float(accuracy_score(t, p)),
            "malignant_recall": float(recall_score(t, p, pos_label=MALIGNANT, zero_division=0)),
            "malignant_f1": float(f1_score(t, p, pos_label=MALIGNANT, zero_division=0))}
