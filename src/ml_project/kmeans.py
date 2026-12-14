"""Reproducible direct K-Means on feature coordinates, with auditable results."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from numbers import Integral, Real
from time import perf_counter
from typing import Any
import warnings

import numpy as np
from numpy.typing import NDArray
import sklearn
from sklearn.cluster import KMeans
from threadpoolctl import threadpool_limits

from .data import FeatureData
from .interfaces import SolverResult, validate_representation


@dataclass(frozen=True)
class KMeansConfig:
    n_clusters: int = 2
    init: str = "k-means++"
    n_init: int = 10
    random_state: int = 42
    max_iter: int = 300
    tol: float = 1e-4
    algorithm: str = "lloyd"
    n_threads: int = 1

    def __post_init__(self) -> None:
        for name in ("n_clusters", "n_init", "random_state", "max_iter", "n_threads"):
            value = getattr(self, name)
            minimum = 2 if name == "n_clusters" else 0 if name == "random_state" else 1
            if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
                raise ValueError(f"{name} must be an integer >= {minimum}")
            object.__setattr__(self, name, int(value))
        if self.random_state > 2**32 - 1:
            raise ValueError("random_state must fit an unsigned 32-bit seed")
        if self.init != "k-means++" or self.algorithm != "lloyd":
            raise ValueError("this baseline uses explicit k-means++ initialization and Lloyd updates")
        if isinstance(self.tol, bool) or not isinstance(self.tol, Real) or not np.isfinite(self.tol) or self.tol < 0:
            raise ValueError("tol must be finite and nonnegative")
        object.__setattr__(self, "tol", float(self.tol))

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class KMeansFit:
    solver_result: SolverResult
    config: KMeansConfig
    cluster_centers: NDArray[np.float64] | None
    cluster_sizes: tuple[int, ...] | None
    n_distinct_samples: int
    n_iter_best_init: int | None
    fit_seconds: float
    total_seconds: float
    termination_reason: str
    warning_messages: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {"method": "direct_kmeans", "backend": "scikit-learn", "backend_version": sklearn.__version__,
                "configuration": self.config.to_dict(), "initialization_variant": "sklearn_greedy_kmeans++",
                "solver": self.solver_result.to_dict(),
                "cluster_centers": None if self.cluster_centers is None else self.cluster_centers.tolist(),
                "cluster_sizes": None if self.cluster_sizes is None else list(self.cluster_sizes),
                "n_observed_clusters": None if self.cluster_sizes is None else sum(size > 0 for size in self.cluster_sizes),
                "n_distinct_samples": self.n_distinct_samples, "n_iter_best_init": self.n_iter_best_init,
                "iteration_scope": "selected_initialization_only", "internal_sse_evaluations": None,
                "cost_name": "within_cluster_squared_euclidean_distance", "cost_direction": "minimize",
                "cost_space": "input_feature_coordinates", "fit_seconds": self.fit_seconds,
                "total_seconds": self.total_seconds, "termination_reason": self.termination_reason,
                "warnings": list(self.warning_messages)}


def fit_kmeans(data: FeatureData, *, config: KMeansConfig | None = None) -> KMeansFit:
    """Fit label-free coordinates; precondition errors raise, fitting failures are results.

    Repeated rows with distinct IDs are retained. Insufficient distinct rows yield
    an explained invalid output without silently reducing the requested group count.
    """
    begin = perf_counter()
    config = KMeansConfig() if config is None else config
    if not isinstance(config, KMeansConfig):
        raise ValueError("config must be KMeansConfig")
    checked = validate_representation(data)
    x = checked.X
    n_samples, n_features = x.shape
    if config.n_clusters > n_samples:
        raise ValueError("n_clusters cannot exceed the sample count")
    distinct = int(len(np.unique(x, axis=0)))
    if distinct < config.n_clusters:
        solver = SolverResult(checked.sample_ids, None, "completed", config.n_clusters,
                              reason="insufficient_distinct_samples")
        return KMeansFit(solver, config, None, None, distinct, None, 0., perf_counter() - begin,
                         "not_fitted_insufficient_distinct_samples", ())

    options = config.to_dict()
    options.pop("n_threads")
    model = KMeans(**options, copy_x=True)
    notices = []
    fit_seconds = 0.
    try:
        with threadpool_limits(limits=config.n_threads), warnings.catch_warnings(record=True) as notices:
            warnings.simplefilter("always")
            start = perf_counter()
            try:
                model.fit(x)
            finally:
                fit_seconds = perf_counter() - start
        labels = np.asarray(model.labels_)
        centers = np.asarray(model.cluster_centers_, dtype=np.float64)
        if (labels.shape != (n_samples,) or labels.dtype.kind not in "iu" or
                np.any(labels < 0) or np.any(labels >= config.n_clusters)):
            raise ValueError("backend returned malformed cluster labels")
        if centers.shape != (config.n_clusters, n_features) or not np.isfinite(centers).all():
            raise ValueError("backend returned nonfinite or malformed centers")
        with np.errstate(over="ignore", invalid="ignore"):
            difference = x - centers[labels]
            cost = float(np.sum(difference * difference))
        backend_cost = float(model.inertia_)
        if not np.isfinite(cost) or not np.isfinite(backend_cost) or backend_cost < 0:
            raise ValueError("nonfinite or negative within-cluster cost")
        if not np.isclose(cost, backend_cost, rtol=1e-8, atol=1e-10):
            raise ValueError("backend inertia disagrees with labels/centers squared-distance cost")
        sizes = tuple(int(value) for value in np.bincount(labels.astype(int), minlength=config.n_clusters))
        observed = sum(size > 0 for size in sizes)
        reason = None if observed == config.n_clusters else "fewer_clusters_than_requested"
        solver = SolverResult(checked.sample_ids, tuple(int(value) for value in labels), "completed",
                              config.n_clusters, reason=reason, objective_value=cost)
        iterations = int(model.n_iter_)
        termination = ("iteration_limit_reached_or_stopped_on_final_iteration" if iterations >= config.max_iter
                       else "stopped_before_iteration_limit")
        centers = centers.copy()
        centers.flags.writeable = False
        return KMeansFit(solver, config, centers, sizes, distinct, iterations, fit_seconds,
                         perf_counter() - begin, termination,
                         tuple(f"{notice.category.__name__}: {notice.message}" for notice in notices))
    except Exception as exc:
        solver = SolverResult(checked.sample_ids, None, "failed", config.n_clusters,
                              reason=f"{type(exc).__name__}: {exc}")
        return KMeansFit(solver, config, None, None, distinct, None, fit_seconds,
                         perf_counter() - begin, "fit_or_output_validation_failed",
                         tuple(f"{notice.category.__name__}: {notice.message}" for notice in notices))


def solve_kmeans(data: FeatureData, *, config: KMeansConfig | None = None) -> SolverResult:
    """FeatureSolver-compatible output; bind config with functools.partial if desired."""
    return fit_kmeans(data, config=config).solver_result
