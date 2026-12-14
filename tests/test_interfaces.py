import unittest

import numpy as np

from ml_project.data import EvaluationLabels, FeatureData
from ml_project.fixtures import FIXTURE_IDS, feature_fixture, graph_fixture, label_fixture, solver_fixture
from ml_project.interfaces import (
    SolverResult, WeightedGraph, feature_identity,
    validate_graph_output, validate_representation, validate_solver_output,
)
from ml_project.pca import fit_pca
from ml_project.preprocessing import fit_scaler


class InterfaceTests(unittest.TestCase):
    def test_label_free_handoff_and_independent_fixture_arrays(self):
        features = feature_fixture()
        original = features.X.copy()
        representation = validate_representation(features, expected_ids=FIXTURE_IDS)
        graph = validate_graph_output(graph_fixture(representation), representation.sample_ids)
        partition = validate_solver_output(solver_fixture(graph), graph.sample_ids)
        self.assertTrue(partition.valid)
        self.assertEqual(label_fixture().for_ids(partition.sample_ids).sample_ids, partition.sample_ids)
        self.assertFalse(hasattr(representation, "diagnosis"))
        representation.X[0, 0] = 99
        np.testing.assert_array_equal(features.X, original)
        np.testing.assert_array_equal(feature_fixture().X, original)
        self.assertFalse(graph.weights.flags.writeable)

    def test_existing_scaler_and_pca_preserve_the_representation_contract(self):
        features = feature_fixture()
        scaled = fit_scaler(features).transform(features)
        scores = fit_pca(scaled, 1).transform(scaled)
        for data in (scaled, scores):
            checked = validate_representation(data, expected_ids=features.sample_ids)
            self.assertEqual(checked.X.shape[0], 4)
            self.assertEqual(graph_fixture(checked).sample_ids, features.sample_ids)
        self.assertEqual(scores.feature_names, ("PC1",))

    def test_reject_representation_or_graph_row_misalignment_and_labels(self):
        features = feature_fixture()
        swapped = FeatureData(tuple(reversed(features.sample_ids)), features.feature_names, features.X[::-1])
        with self.assertRaises(ValueError):
            validate_representation(swapped, expected_ids=features.sample_ids)
        with self.assertRaises(ValueError):
            validate_representation(EvaluationLabels(FIXTURE_IDS, ("B", "B", "M", "M")))
        graph = graph_fixture(features)
        reordered = WeightedGraph(tuple(reversed(FIXTURE_IDS)), graph.weights[::-1, ::-1])
        with self.assertRaises(ValueError):
            validate_graph_output(reordered, features.sample_ids)

    def test_feature_identity_tracks_values_and_row_order(self):
        features = feature_fixture()
        identity = feature_identity(features)
        self.assertEqual(identity, feature_identity(feature_fixture()))
        changed = features.X.copy(); changed[0, 0] = 1.
        reordered = FeatureData(features.sample_ids[::-1], features.feature_names, features.X[::-1])
        for other in (FeatureData(features.sample_ids, features.feature_names, changed), reordered):
            self.assertNotEqual(identity["input_sha256"], feature_identity(other)["input_sha256"])

    def test_graph_conventions_and_invalid_weights(self):
        good = graph_fixture(feature_fixture())
        self.assertEqual(float(np.triu(good.weights, k=1).sum()), 2.)
        self.assertEqual(float(good.weights.sum()), 4.)  # Each undirected edge is stored twice.
        zero = WeightedGraph(FIXTURE_IDS, np.zeros((4, 4)))
        self.assertEqual(zero.weights.sum(), 0.)  # Isolates are allowed, not silently repaired.
        bad = [np.ones((4, 4)), np.zeros((3, 3)), good.weights.astype(str)]
        for value in (-1., np.nan, np.inf):
            w = good.weights.copy(); w[0, 1] = w[1, 0] = value; bad.append(w)
        w = good.weights.copy(); w[0, 1] = .5; bad.append(w)
        for weights in bad:
            with self.subTest(weights=weights), self.assertRaises(ValueError):
                WeightedGraph(FIXTURE_IDS, weights)
        with self.assertRaises(ValueError):
            WeightedGraph(("same",) * 4, good.weights)
        with self.assertRaises(ValueError):
            WeightedGraph(FIXTURE_IDS, good.weights, {"bandwidth": np.nan})

    def test_task_validity_is_separate_from_metric_validity_and_label_names(self):
        graph = graph_fixture(feature_fixture())
        renamed = SolverResult(FIXTURE_IDS, (8, 8, 3, 3), "completed")
        self.assertTrue(validate_solver_output(renamed, graph.sample_ids).valid)
        invalid = solver_fixture(graph, outcome="invalid")
        self.assertFalse(invalid.valid)
        self.assertEqual(invalid.labels, (0, 0, 0, 0))
        failed = solver_fixture(graph, outcome="failed")
        self.assertFalse(failed.valid)
        self.assertIsNone(failed.labels)
        # Two nonempty groups are task-valid, even when Silhouette cannot be calculated.
        self.assertTrue(SolverResult(("a", "b"), (0, 1), "completed").valid)
        with self.assertRaises(ValueError):
            SolverResult(FIXTURE_IDS, (0, 0, 0, 0), "completed")
        with self.assertRaises(ValueError):
            SolverResult(FIXTURE_IDS, (0, 1), "completed")
        with self.assertRaises(ValueError):
            SolverResult(FIXTURE_IDS, None, "failed", reason=123)
        with self.assertRaises(ValueError):
            validate_solver_output(renamed, tuple(reversed(FIXTURE_IDS)))


if __name__ == "__main__":
    unittest.main()
