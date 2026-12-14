"""Small synthetic examples for tests and notebooks, not benchmark results."""

from typing import Literal

import numpy as np

from .data import EvaluationLabels, FeatureData
from .interfaces import SolverResult, WeightedGraph, validate_representation

FIXTURE_IDS = ("fixture-a", "fixture-b", "fixture-c", "fixture-d")


def feature_fixture() -> FeatureData:
    """Four invented points; independent arrays on every call."""
    return FeatureData(FIXTURE_IDS, ("coordinate_x", "coordinate_y"),
                       np.array([[0., 0.], [0., 1.], [4., 4.], [4., 5.]]))


def label_fixture() -> EvaluationLabels:
    return EvaluationLabels(FIXTURE_IDS, ("B", "B", "M", "M"))


def graph_fixture(representation: FeatureData) -> WeightedGraph:
    """A fixed graph, not a distance-to-similarity implementation."""
    validate_representation(representation, expected_ids=FIXTURE_IDS)
    return WeightedGraph(FIXTURE_IDS, np.array([
        [0., 1., 0., 0.], [1., 0., 0., 0.],
        [0., 0., 0., 1.], [0., 0., 1., 0.],
    ]), {"method": "fixed_fixture_graph", "fixture_version": 1})


def solver_fixture(
    graph: WeightedGraph, *, outcome: Literal["valid", "invalid", "failed"] = "valid",
) -> SolverResult:
    """Predetermined partitions for interface tests; no graph search is performed."""
    if graph.sample_ids != FIXTURE_IDS:
        raise ValueError("solver fixture expects the four fixture IDs in order")
    if outcome == "valid":
        return SolverResult(graph.sample_ids, (0, 0, 1, 1), "completed")
    if outcome == "invalid":
        return SolverResult(graph.sample_ids, (0, 0, 0, 0), "completed",
                            reason="only_one_nonempty_group")
    if outcome == "failed":
        return SolverResult(graph.sample_ids, None, "failed", reason="fixture_solver_failure")
    raise ValueError("unknown fixture outcome")
