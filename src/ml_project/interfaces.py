"""Shared containers and validation; no graph or clustering algorithm."""

from __future__ import annotations

from dataclasses import dataclass, field
from hashlib import sha256
from numbers import Integral, Real
from typing import Any, Literal, Protocol
import json

import numpy as np
from numpy.typing import NDArray

from .data import FeatureData
from .preprocessing import _validate


def _names(values: tuple[str, ...], name: str) -> tuple[str, ...]:
    if isinstance(values, (str, bytes)):
        raise ValueError(f"{name} must be a sequence, not a string")
    result = tuple(values)
    if not result or any(not isinstance(v, str) or not v for v in result) or len(set(result)) != len(result):
        raise ValueError(f"{name} must contain unique nonempty strings")
    return result


def _count(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 0:
        raise ValueError(f"{name} must be a nonnegative integer")
    return int(value)


def _finite(value: float, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real) or not np.isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    return float(value)


def _json_copy(value: dict[str, Any]) -> dict[str, Any]:
    def check_keys(item: Any) -> None:
        if isinstance(item, dict):
            if any(not isinstance(key, str) for key in item):
                raise ValueError("metadata keys must be strings")
            for child in item.values():
                check_keys(child)
        elif isinstance(item, (list, tuple)):
            for child in item:
                check_keys(child)

    if not isinstance(value, dict):
        raise ValueError("metadata must be a JSON object")
    check_keys(value)
    try:
        return json.loads(json.dumps(value, allow_nan=False))
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("metadata must contain finite JSON-compatible values") from exc


def validate_representation(
    data: FeatureData, *, expected_ids: tuple[str, ...] | None = None,
) -> FeatureData:
    """Validate existing FeatureData and return an independent numeric copy."""
    if not isinstance(data, FeatureData):
        raise ValueError("representation must be FeatureData, without evaluation labels")
    x = _validate(data)
    if expected_ids is not None and tuple(data.sample_ids) != tuple(expected_ids):
        raise ValueError("representation sample IDs or row order changed")
    return FeatureData(tuple(data.sample_ids), tuple(data.feature_names), x)


def feature_identity(data: FeatureData) -> dict[str, Any]:
    """Hash ordered IDs, ordered columns, shape, and canonical little-endian values."""
    checked = validate_representation(data)
    description = {"sample_ids": list(checked.sample_ids), "feature_names": list(checked.feature_names),
                   "shape": list(checked.X.shape), "dtype": "float64-little-endian"}
    digest = sha256(json.dumps(description, sort_keys=True, separators=(",", ":")).encode("utf-8"))
    digest.update(b"\0")
    digest.update(np.asarray(checked.X, dtype="<f8").tobytes(order="C"))
    return {**description, "input_sha256": digest.hexdigest()}


@dataclass(frozen=True)
class WeightedGraph:
    """Undirected similarity graph; row/column i refers to sample_ids[i]."""

    sample_ids: tuple[str, ...]
    weights: NDArray[np.float64]
    construction: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        ids = _names(self.sample_ids, "sample_ids")
        w = np.asarray(self.weights)
        if len(ids) < 2 or w.shape != (len(ids), len(ids)) or w.dtype.kind not in "iuf":
            raise ValueError("weights must be a numeric (n, n) matrix for n >= 2 IDs")
        w = w.astype(np.float64, copy=True)
        if not np.isfinite(w).all() or np.any(w < 0):
            raise ValueError("similarity weights must be finite and nonnegative")
        if not np.array_equal(w, w.T) or np.any(np.diag(w) != 0):
            raise ValueError("weights must be symmetric with a zero diagonal")
        w.flags.writeable = False
        object.__setattr__(self, "sample_ids", ids)
        object.__setattr__(self, "weights", w)
        object.__setattr__(self, "construction", _json_copy(self.construction))


@dataclass(frozen=True)
class SolverResult:
    sample_ids: tuple[str, ...]
    labels: tuple[int, ...] | None
    status: Literal["completed", "failed"]
    n_clusters: int = 2
    reason: str | None = None
    objective_value: float | None = None

    def __post_init__(self) -> None:
        ids = _names(self.sample_ids, "sample_ids")
        k = _count(self.n_clusters, "n_clusters")
        if not 2 <= k <= len(ids):
            raise ValueError("n_clusters must be between two and the sample count")
        if self.status not in ("completed", "failed"):
            raise ValueError("unknown solver status")
        if self.reason is not None and (not isinstance(self.reason, str) or not self.reason):
            raise ValueError("solver reason must be a nonempty string or None")
        if self.labels is not None:
            labels = tuple(_count(v, "cluster label") for v in self.labels)
            if len(labels) != len(ids):
                raise ValueError("one label per sample ID is required")
            object.__setattr__(self, "labels", labels)
        if self.objective_value is not None:
            object.__setattr__(self, "objective_value", _finite(self.objective_value, "objective_value"))
        object.__setattr__(self, "sample_ids", ids)
        object.__setattr__(self, "n_clusters", k)
        if not self.valid and (not isinstance(self.reason, str) or not self.reason):
            raise ValueError("invalid or failed solver output needs an explicit reason")

    @property
    def valid(self) -> bool:
        return (self.status == "completed" and self.labels is not None
                and len(set(self.labels)) == self.n_clusters)

    def to_dict(self) -> dict[str, Any]:
        return {"sample_ids": list(self.sample_ids),
                "labels": None if self.labels is None else list(self.labels),
                "status": self.status, "n_clusters": self.n_clusters, "valid": self.valid,
                "reason": self.reason, "objective_value": self.objective_value}


def validate_solver_output(
    result: SolverResult, expected_ids: tuple[str, ...], *, n_clusters: int = 2,
) -> SolverResult:
    if not isinstance(result, SolverResult):
        raise ValueError("solver must return SolverResult")
    if result.sample_ids != tuple(expected_ids):
        raise ValueError("solver sample IDs or row order differ from the input")
    if result.n_clusters != n_clusters:
        raise ValueError("solver cluster-count contract differs from the requested task")
    return result


class GraphBuilder(Protocol):
    def __call__(self, representation: FeatureData) -> WeightedGraph: ...


def validate_graph_output(graph: WeightedGraph, expected_ids: tuple[str, ...]) -> WeightedGraph:
    if not isinstance(graph, WeightedGraph) or graph.sample_ids != tuple(expected_ids):
        raise ValueError("graph sample IDs or vertex order differ from the representation")
    return graph


class Solver(Protocol):
    def __call__(self, graph: WeightedGraph) -> SolverResult: ...


class FeatureSolver(Protocol):
    """Feature-based baselines share result semantics without requiring a graph."""

    def __call__(self, representation: FeatureData) -> SolverResult: ...
