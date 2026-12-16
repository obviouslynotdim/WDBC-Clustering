"""The two diagnostic classes: benign (0, negative) and malignant (1, positive)."""

from __future__ import annotations

from typing import Any, Iterable

import numpy as np
from numpy.typing import NDArray

from .data import EvaluationLabels

BENIGN = 0
MALIGNANT = 1
CLASS_NAMES: tuple[str, str] = ("benign", "malignant")
"""Index i is the name of class i, so ``CLASS_NAMES[MALIGNANT] == "malignant"``."""
DIAGNOSIS_CODES: dict[str, int] = {"B": BENIGN, "M": MALIGNANT}
POSITIVE_CLASS = MALIGNANT
"""Malignant is the positive class for precision, recall and ROC curves."""


def encode_diagnosis(diagnosis: Iterable[str]) -> NDArray[np.int64]:
    """Map ``B``/``M`` diagnosis codes to 0/1; reject anything else."""
    if isinstance(diagnosis, (str, bytes)):
        raise ValueError("diagnosis must be a sequence of codes, not one string")
    codes = list(diagnosis)
    if not codes:
        raise ValueError("diagnosis must not be empty")
    try:
        return np.array([DIAGNOSIS_CODES[code] for code in codes], dtype=np.int64)
    except (KeyError, TypeError) as exc:
        raise ValueError(f"unknown diagnosis code: {exc.args[0]!r}") from exc


def encode_labels(labels: EvaluationLabels, sample_ids: tuple[str, ...] | None = None) -> NDArray[np.int64]:
    """Encode reference labels as 0/1, optionally reordered to ``sample_ids``."""
    if not isinstance(labels, EvaluationLabels):
        raise ValueError("labels must be EvaluationLabels")
    if sample_ids is not None:
        labels = labels.for_ids(tuple(sample_ids))
    return encode_diagnosis(labels.diagnosis)


def as_binary(y: Any, name: str = "y") -> NDArray[np.int64]:
    """Check that ``y`` is a nonempty 1-D array of 0/1 class indices and return it as int64."""
    y = np.asarray(y)
    if y.ndim != 1 or not len(y) or y.dtype.kind not in "iub" or not np.isin(y, (BENIGN, MALIGNANT)).all():
        raise ValueError(f"{name} must be a nonempty 1-D array of 0 (benign) / 1 (malignant)")
    return y.astype(np.int64)


def class_names(y: Iterable[int]) -> tuple[str, ...]:
    """Map 0/1 class indices to their names."""
    return tuple(CLASS_NAMES[v] for v in as_binary(list(y)))


def class_distribution(y: Iterable[int]) -> dict[str, Any]:
    """Count and share of each class, always listing both classes."""
    counts = np.bincount(as_binary(list(y)), minlength=2)
    total = int(counts.sum())
    result: dict[str, Any] = {name: {"count": int(n), "share": float(n / total)} for name, n in zip(CLASS_NAMES, counts)}
    result["total"] = total
    return result
