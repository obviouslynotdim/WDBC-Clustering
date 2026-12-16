"""Uncertainty and significance tests for comparing classifiers on a small dataset.

* ``repeated_cv`` scores several models on the same repeated stratified folds, so
  their fold scores are paired.
* ``corrected_t_test`` / ``corrected_ci`` use the Nadeau-Bengio correction: folds
  of repeated cross-validation share training rows, so their scores are positively
  correlated and the plain t-test is overconfident. The variance is inflated by
  ``1/k + n_test/n_train`` (Nadeau & Bengio, 2003; Bouckaert & Frank, 2004).
* ``mcnemar_test`` compares two models on one test set with an exact binomial test
  on the samples they disagree on.
* ``bootstrap_ci`` gives a percentile interval for a test-set metric.
* ``holm`` adjusts a family of p-values for multiple comparisons.
"""

from __future__ import annotations

from typing import Any, Callable, Mapping

import numpy as np
from numpy.typing import NDArray
from scipy import stats
from sklearn.base import clone
from sklearn.model_selection import RepeatedStratifiedKFold

from .classes import as_binary
from .classification import binary_metrics


def repeated_cv(models: Mapping[str, Any], x: Any, y: Any, *, n_splits: int = 5, n_repeats: int = 10,
                seed: int = 0) -> list[dict[str, Any]]:
    """One row per (model, fold) with ``binary_metrics`` at threshold 0.5; folds are shared by all models."""
    x, y = np.asarray(x, dtype=np.float64), as_binary(y)
    splitter = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=seed)
    rows = []
    for fold, (tr, va) in enumerate(splitter.split(x, y)):
        for name, model in models.items():
            score = clone(model).fit(x[tr], y[tr]).predict_proba(x[va])[:, 1]
            rows.append({"model": name, "fold": fold, "n_train": len(tr), "n_test": len(va),
                         **binary_metrics(y[va], (score >= 0.5).astype(int), score)})
    return rows


def _corrected_se(values: NDArray[np.float64], test_train_ratio: float) -> float:
    k = len(values)
    if k < 2:
        raise ValueError("need at least two fold scores")
    if test_train_ratio <= 0:
        raise ValueError("test_train_ratio must be positive")
    return float(np.sqrt((1 / k + test_train_ratio) * values.var(ddof=1)))


def corrected_ci(values: Any, test_train_ratio: float, confidence: float = 0.95, *,
                 bounds: tuple[float, float] | None = None) -> tuple[float, float, float]:
    """Mean and corrected confidence interval of repeated-CV fold scores.

    ``bounds`` clips the interval to the metric's possible range, e.g. ``(0, 1)``.
    """
    values = np.asarray(values, dtype=np.float64)
    se = _corrected_se(values, test_train_ratio)
    half = stats.t.ppf((1 + confidence) / 2, len(values) - 1) * se
    mean = float(values.mean())
    low, high = mean - half, mean + half
    if bounds is not None:
        low, high = max(low, bounds[0]), min(high, bounds[1])
    return mean, low, high


def corrected_t_test(a: Any, b: Any, test_train_ratio: float) -> dict[str, float]:
    """Two-sided corrected resampled t-test on paired fold scores ``a - b``."""
    diff = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    if diff.ndim != 1:
        raise ValueError("a and b must be 1-D fold scores of the same length")
    se = _corrected_se(diff, test_train_ratio)
    mean = float(diff.mean())
    if se == 0:
        return {"mean_diff": mean, "t": 0.0 if mean == 0 else float(np.sign(mean) * np.inf),
                "p": 1.0 if mean == 0 else 0.0}
    t = mean / se
    return {"mean_diff": mean, "t": float(t), "p": float(2 * stats.t.sf(abs(t), len(diff) - 1))}


def mcnemar_test(y_true: Any, pred_a: Any, pred_b: Any) -> dict[str, float | int]:
    """Exact McNemar test: are A and B wrong on different numbers of samples?

    ``only_a_wrong``/``only_b_wrong`` count the discordant samples; with none, p = 1.
    """
    y_true, pred_a, pred_b = as_binary(y_true), as_binary(pred_a, "pred_a"), as_binary(pred_b, "pred_b")
    if not y_true.shape == pred_a.shape == pred_b.shape:
        raise ValueError("y_true, pred_a and pred_b must have the same length")
    a_ok, b_ok = pred_a == y_true, pred_b == y_true
    only_a_wrong, only_b_wrong = int((~a_ok & b_ok).sum()), int((a_ok & ~b_ok).sum())
    n = only_a_wrong + only_b_wrong
    p = 1.0 if n == 0 else float(stats.binomtest(only_a_wrong, n, 0.5).pvalue)
    return {"only_a_wrong": only_a_wrong, "only_b_wrong": only_b_wrong, "p": p}


def holm(p_values: Any) -> NDArray[np.float64]:
    """Holm step-down adjusted p-values (controls the family-wise error rate), in input order."""
    p = np.asarray(p_values, dtype=np.float64)
    if p.ndim != 1 or not len(p) or ((p < 0) | (p > 1)).any():
        raise ValueError("p_values must be a nonempty 1-D array in [0, 1]")
    order = np.argsort(p)
    adjusted = np.maximum.accumulate((len(p) - np.arange(len(p))) * p[order])
    out = np.empty_like(p)
    out[order] = np.minimum(adjusted, 1.0)
    return out


def bootstrap_ci(y_true: Any, y_pred: Any, metric: Callable[[NDArray, NDArray], float], *,
                 n_boot: int = 2000, confidence: float = 0.95, seed: int = 0) -> tuple[float, float, float]:
    """Metric on the full test set and its percentile bootstrap interval (resampling test rows)."""
    y_true, y_pred = as_binary(y_true), as_binary(y_pred, "y_pred")
    if y_true.shape != y_pred.shape:
        raise ValueError("y_true and y_pred must have the same length")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(y_true), size=(n_boot, len(y_true)))
    boots = np.array([metric(y_true[i], y_pred[i]) for i in idx])
    alpha = (1 - confidence) / 2
    low, high = np.quantile(boots, [alpha, 1 - alpha])
    return float(metric(y_true, y_pred)), float(low), float(high)
