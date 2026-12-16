"""Compare labeled and unlabeled data, and score clusters against the diagnoses.

External metrics (ARI, NMI, purity, ...) compare a partition with the
diagnoses. Internal metrics (Silhouette, Davies-Bouldin, Calinski-Harabasz)
use only the features. Shift statistics check whether a labeled subset looks
like the unlabeled rest.
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import linear_sum_assignment
from scipy.stats import ks_2samp
from sklearn import metrics


def _labels(values: Any, name: str) -> NDArray[np.int64]:
    array = np.asarray(values)
    if array.ndim != 1 or not len(array) or array.dtype.kind not in "iu":
        raise ValueError(f"{name} must be a nonempty 1-D integer array")
    return array.astype(np.int64)


def contingency(y_true: Any, clusters: Any) -> NDArray[np.int64]:
    """Counts with rows = classes (sorted) and columns = clusters (sorted)."""
    return metrics.cluster.contingency_matrix(_labels(y_true, "y_true"), _labels(clusters, "clusters"))


def best_match_accuracy(y_true: Any, clusters: Any) -> float:
    """Accuracy after the one-to-one cluster-to-class matching that maximizes agreement.

    With more clusters than classes, unmatched clusters count as errors.
    """
    table = contingency(y_true, clusters)
    rows, cols = linear_sum_assignment(-table)
    return float(table[rows, cols].sum() / table.sum())


def purity(y_true: Any, clusters: Any) -> float:
    """Share of samples that belong to their cluster's majority class."""
    table = contingency(y_true, clusters)
    return float(table.max(axis=0).sum() / table.sum())


def external_metrics(y_true: Any, clusters: Any) -> dict[str, float]:
    """Agreement between a partition and the reference classes; cluster numbers are arbitrary."""
    y_true, clusters = _labels(y_true, "y_true"), _labels(clusters, "clusters")
    if len(y_true) != len(clusters):
        raise ValueError("y_true and clusters must have the same length")
    h, c, v = metrics.homogeneity_completeness_v_measure(y_true, clusters)
    return {"ari": float(metrics.adjusted_rand_score(y_true, clusters)),
            "nmi": float(metrics.normalized_mutual_info_score(y_true, clusters)),
            "homogeneity": float(h), "completeness": float(c), "v_measure": float(v),
            "purity": purity(y_true, clusters), "matched_accuracy": best_match_accuracy(y_true, clusters)}


def internal_metrics(x: Any, clusters: Any) -> dict[str, float | None]:
    """Label-free quality; ``None`` when fewer than two clusters or a cluster per sample."""
    x = np.asarray(x, dtype=np.float64)
    clusters = _labels(clusters, "clusters")
    if x.ndim != 2 or len(x) != len(clusters):
        raise ValueError("X must be (n, d) with one cluster per row")
    k = len(np.unique(clusters))
    if not 2 <= k < len(clusters):
        return {"silhouette": None, "davies_bouldin": None, "calinski_harabasz": None}
    return {"silhouette": float(metrics.silhouette_score(x, clusters)),
            "davies_bouldin": float(metrics.davies_bouldin_score(x, clusters)),
            "calinski_harabasz": float(metrics.calinski_harabasz_score(x, clusters))}


def subset_shift(x_a: Any, x_b: Any, feature_names: Sequence[str]) -> list[dict[str, Any]]:
    """Per-feature difference between two groups of samples.

    ``smd`` is the standardized mean difference (mean_a - mean_b) / pooled SD;
    |smd| < 0.1 is a common rule of thumb for "no meaningful shift". ``ks`` and
    ``ks_p`` are the two-sample Kolmogorov-Smirnov statistic and p-value.
    """
    a, b = np.asarray(x_a, dtype=np.float64), np.asarray(x_b, dtype=np.float64)
    names = list(feature_names)
    if a.ndim != 2 or b.ndim != 2 or a.shape[1] != b.shape[1] or a.shape[1] != len(names):
        raise ValueError("both groups need the same feature columns as feature_names")
    if len(a) < 2 or len(b) < 2:
        raise ValueError("each group needs at least two samples")
    pooled = np.sqrt((a.var(axis=0, ddof=1) + b.var(axis=0, ddof=1)) / 2)
    diff = a.mean(axis=0) - b.mean(axis=0)
    smd = np.divide(diff, pooled, out=np.zeros_like(diff), where=pooled > 0)
    rows = []
    for j, name in enumerate(names):
        test = ks_2samp(a[:, j], b[:, j])
        rows.append({"feature": name, "smd": float(smd[j]), "ks": float(test.statistic), "ks_p": float(test.pvalue)})
    return rows


def compare_labeled_unlabeled(y_true: Any, clusters: Any, mask: Any) -> dict[str, dict[str, float]]:
    """External metrics of one partition, scored separately on labeled and unlabeled samples."""
    y_true, clusters = _labels(y_true, "y_true"), _labels(clusters, "clusters")
    mask = np.asarray(mask, dtype=bool)
    if mask.shape != y_true.shape or clusters.shape != y_true.shape:
        raise ValueError("mask, y_true and clusters must have the same length")
    if mask.all() or not mask.any():
        raise ValueError("need both labeled and unlabeled samples")
    return {"labeled": external_metrics(y_true[mask], clusters[mask]),
            "unlabeled": external_metrics(y_true[~mask], clusters[~mask]),
            "all": external_metrics(y_true, clusters)}


def nearest_centroid_partition(x: Any, centroids: Any) -> NDArray[np.int64]:
    """Assign each row to its nearest centroid (Euclidean)."""
    x, c = np.asarray(x, dtype=np.float64), np.asarray(centroids, dtype=np.float64)
    if x.ndim != 2 or c.ndim != 2 or x.shape[1] != c.shape[1]:
        raise ValueError("X and centroids must share feature columns")
    return np.linalg.norm(x[:, None, :] - c[None, :, :], axis=2).argmin(axis=1).astype(np.int64)
