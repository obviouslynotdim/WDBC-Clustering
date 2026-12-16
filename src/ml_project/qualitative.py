"""Qualitative analysis: how clusters and classes look, and which features separate them.

Numeric helpers return NumPy arrays; plotting helpers draw on a given Matplotlib
axis (Matplotlib is imported only when a plot is drawn).
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
from numpy.typing import NDArray

from .classes import CLASS_NAMES, as_binary

CLASS_COLORS = ("#4C78A8", "#E45756")


def _xy(x: Any, labels: Any) -> tuple[NDArray[np.float64], NDArray[np.int64]]:
    x, labels = np.asarray(x, dtype=np.float64), np.asarray(labels)
    if x.ndim != 2 or labels.ndim != 1 or len(x) != len(labels) or labels.dtype.kind not in "iu":
        raise ValueError("X must be (n, d) with one integer label per row")
    return x, labels.astype(np.int64)


def cohens_d(x: Any, y: Any) -> NDArray[np.float64]:
    """Per-feature effect size (mean of class 1 - mean of class 0) / pooled SD.

    |d| of about 0.2 is small, 0.5 medium, and 0.8 or more large. Zero-variance features get 0.
    """
    x, y = _xy(x, as_binary(y))
    a, b = x[y == 1], x[y == 0]
    if len(a) < 2 or len(b) < 2:
        raise ValueError("each class needs at least two samples")
    pooled = np.sqrt(((len(a) - 1) * a.var(0, ddof=1) + (len(b) - 1) * b.var(0, ddof=1)) / (len(a) + len(b) - 2))
    diff = a.mean(0) - b.mean(0)
    return np.divide(diff, pooled, out=np.zeros_like(diff), where=pooled > 0)


def group_means(x: Any, groups: Any) -> tuple[NDArray[np.int64], NDArray[np.float64]]:
    """Sorted group ids and the (n_groups, d) matrix of their feature means."""
    x, groups = _xy(x, groups)
    ids = np.unique(groups)
    return ids, np.vstack([x[groups == g].mean(0) for g in ids])


def majority_mapping(y: Any, clusters: Any) -> dict[int, int]:
    """Map each cluster to the class most of its members have (ties go to the lower class)."""
    y, clusters = np.asarray(y, dtype=np.int64), np.asarray(clusters, dtype=np.int64)
    if y.shape != clusters.shape:
        raise ValueError("y and clusters must have the same length")
    return {int(c): int(np.bincount(y[clusters == c]).argmax()) for c in np.unique(clusters)}


def disagreements(y: Any, clusters: Any) -> NDArray[np.int64]:
    """Per sample: 0 = cluster and class agree, 1 = malignant sample in a benign cluster (missed),
    2 = benign sample in a malignant cluster (false alarm)."""
    y, clusters = np.asarray(y, dtype=np.int64), np.asarray(clusters, dtype=np.int64)
    mapping = majority_mapping(y, clusters)
    predicted = np.array([mapping[int(c)] for c in clusters])
    out = np.zeros(len(y), dtype=np.int64)
    out[(y == 1) & (predicted == 0)] = 1
    out[(y == 0) & (predicted == 1)] = 2
    return out


def plot_groups(ax: Any, z: Any, labels: Any, *, names: Sequence[str] | None = None, title: str = "",
                highlight: Any = None) -> None:
    """2-D scatter coloured by label; ``highlight`` (bool mask) draws black rings."""
    z, labels = _xy(z, labels)
    ids = np.unique(labels)
    palette = CLASS_COLORS if len(ids) <= 2 else [None] * len(ids)
    for i, g in enumerate(ids):
        m = labels == g
        ax.scatter(z[m, 0], z[m, 1], s=12, alpha=.65, color=palette[i],
                   label=names[i] if names is not None else f"cluster {g}")
    if highlight is not None:
        h = np.asarray(highlight, dtype=bool)
        ax.scatter(z[h, 0], z[h, 1], s=50, facecolors="none", edgecolors="black", linewidths=.9,
                   label=f"disagrees ({h.sum()})")
    ax.set(title=title)
    ax.legend(fontsize=8)


def plot_profile_heatmap(ax: Any, profiles: Any, row_labels: Sequence[str], feature_names: Sequence[str],
                         *, limit: float = 1.5) -> Any:
    """Heatmap of group mean z-scores (rows = groups, columns = features)."""
    profiles = np.asarray(profiles, dtype=np.float64)
    image = ax.imshow(profiles, aspect="auto", cmap="RdBu_r", vmin=-limit, vmax=limit)
    ax.set_yticks(range(len(row_labels)), row_labels)
    ax.set_xticks(range(len(feature_names)), feature_names, rotation=90, fontsize=7)
    for i in range(profiles.shape[0]):
        for j in range(profiles.shape[1]):
            ax.text(j, i, f"{profiles[i, j]:.1f}", ha="center", va="center", fontsize=5.5,
                    color="white" if abs(profiles[i, j]) > limit * .6 else "black")
    return image


def plot_effect_sizes(ax: Any, d: Any, feature_names: Sequence[str]) -> NDArray[np.int64]:
    """Horizontal bars of Cohen's d, largest at the top; returns the display order."""
    d = np.asarray(d, dtype=np.float64)
    order = np.argsort(np.abs(d))
    ax.barh(range(len(d)), d[order], color=[CLASS_COLORS[int(v > 0)] for v in d[order]])
    ax.set_yticks(range(len(d)), [feature_names[i] for i in order], fontsize=7)
    for x in (-.8, .8):
        ax.axvline(x, ls="--", c="grey", lw=.8)
    ax.set(xlabel=f"Cohen's d ({CLASS_NAMES[1]} − {CLASS_NAMES[0]})")
    return order[::-1]
