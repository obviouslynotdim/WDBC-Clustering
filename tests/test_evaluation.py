import unittest

import numpy as np

from ml_project.data import EvaluationLabels, FeatureData
from ml_project.evaluation import (
    MetricResult, align_features, align_reference_labels, evaluate_ari, evaluate_clustering,
    evaluate_silhouette, partition_diagnostics, prepare_evaluation_space,
)
from ml_project.fixtures import feature_fixture, label_fixture
from ml_project.interfaces import SolverResult
from ml_project.kmeans import fit_kmeans
from ml_project.pca import fit_pca


class EvaluationTests(unittest.TestCase):
    def setUp(self):
        self.features = feature_fixture()
        self.references = label_fixture()
        self.space = prepare_evaluation_space(self.features)
        self.result = SolverResult(self.features.sample_ids, (0, 0, 1, 1), "completed")

    def test_hand_computed_one_dimensional_silhouette(self):
        # Endpoint a=1, b=9.5 => 17/19; inner point a=1, b=8.5 => 15/17.
        data = FeatureData(self.features.sample_ids, ("x",), np.array([[0.], [1.], [9.], [10.]]))
        space = prepare_evaluation_space(data)
        score = evaluate_silhouette(space.features, self.result)
        self.assertEqual(score.status, "available")
        self.assertAlmostEqual(score.value, (17/19 + 15/17) / 2)

    def test_metric_results_keep_real_zero_and_negative_scores_distinct_from_unavailable(self):
        self.assertEqual(MetricResult(0.).status, "available")
        self.assertEqual(MetricResult(-.5).value, -.5)
        self.assertEqual(MetricResult(None, "missing_reference").status, "unavailable")
        for value in (float("nan"), float("inf"), True, 1j):
            with self.assertRaises(ValueError):
                MetricResult(value)

    def test_hand_verifiable_ari_and_arbitrary_group_names(self):
        self.assertEqual(evaluate_ari(self.result, self.references).value, 1.)
        renamed = SolverResult(self.features.sample_ids, (7, 7, 2, 2), "completed")
        crossed = SolverResult(self.features.sample_ids, (0, 1, 0, 1), "completed")
        self.assertEqual(evaluate_ari(renamed, self.references).value, 1.)
        self.assertEqual(evaluate_ari(crossed, self.references).value, -.5)
        self.assertAlmostEqual(evaluate_silhouette(self.space.features, self.result).value,
                               evaluate_silhouette(self.space.features, renamed).value)

    def test_reordered_feature_solver_and_reference_ids_preserve_scores(self):
        indices = [2, 0, 3, 1]
        ids = tuple(self.features.sample_ids[i] for i in indices)
        reordered_features = FeatureData(ids, self.space.features.feature_names, self.space.features.X[indices])
        reordered_references = EvaluationLabels(ids, tuple(self.references.diagnosis[i] for i in indices))
        reordered_solver = SolverResult(ids, tuple(self.result.labels[i] for i in indices), "completed")
        expected = evaluate_clustering(self.space, self.result, self.references)["metrics"]
        self.assertEqual(evaluate_ari(self.result, reordered_references).value, 1.)
        self.assertAlmostEqual(evaluate_silhouette(reordered_features, self.result).value, expected["silhouette"]["value"])
        self.assertAlmostEqual(evaluate_silhouette(self.space.features, reordered_solver).value, expected["silhouette"]["value"])
        np.testing.assert_array_equal(align_features(reordered_features, self.features.sample_ids).X, self.space.features.X)

    def test_alignment_rejects_missing_extra_duplicate_ids_and_bad_reference_coding(self):
        for references in (
            EvaluationLabels(("a", "a", "b", "c"), ("B", "B", "M", "M")),
            EvaluationLabels(self.features.sample_ids, ("B",)),
            EvaluationLabels(self.features.sample_ids, ("B", "", "M", "M")),
            EvaluationLabels(("a", "b", "c", "d"), ("B", "B", "M", "M")),
        ):
            with self.subTest(references=references):
                self.assertIsNone(evaluate_ari(self.result, references).value)
                with self.assertRaises(ValueError):
                    align_reference_labels(references, self.features.sample_ids)
        other = FeatureData(("a", "b", "c", "d"), self.features.feature_names, self.features.X)
        self.assertIn("ids_mismatch", evaluate_silhouette(other, self.result).reason)
        missing = FeatureData(self.features.sample_ids[:3], self.features.feature_names, self.features.X[:3])
        self.assertIsNone(evaluate_silhouette(missing, self.result).value)

    def test_reference_pool_can_include_other_samples(self):
        pool = EvaluationLabels((*self.references.sample_ids, "extra"), (*self.references.diagnosis, "B"))
        self.assertEqual(evaluate_ari(self.result, pool).value, 1.)

    def test_shared_space_is_label_free_and_preserves_fit_provenance(self):
        fit = FeatureData(("f1", "f2", "f3"), ("x", "constant"), np.array([[0., 7.], [2., 7.], [4., 7.]]))
        target = FeatureData(("t1", "t2"), fit.feature_names, np.array([[10., 7.], [12., 7.]]))
        space = prepare_evaluation_space(fit, evaluation_features=target)
        np.testing.assert_allclose(space.features.X[:, 0], (target.X[:, 0] - 2.) / np.std([0., 2., 4.]))
        self.assertEqual(space.to_dict()["scaler"]["fit_sample_ids"], list(fit.sample_ids))
        self.assertEqual(space.to_dict()["scaler"]["dropped_features"], ["constant"])
        self.assertEqual(space.features.feature_names, ("x",))
        self.assertFalse(space.features.X.flags.writeable)
        with self.assertRaises(TypeError):
            prepare_evaluation_space(fit, evaluation_labels=self.references)
        with self.assertRaises(ValueError):
            prepare_evaluation_space(FeatureData(fit.sample_ids, ("x",), np.ones((3, 1))))

    def test_invalid_partitions_have_reasons_instead_of_scores(self):
        cases = (
            SolverResult(self.features.sample_ids, (0, 0, 0, 0), "completed", reason="one_group"),
            SolverResult(self.features.sample_ids, (0, 1, 2, 3), "completed", n_clusters=4),
            SolverResult(self.features.sample_ids, None, "failed", reason="backend_failure"),
            SolverResult(self.features.sample_ids, None, "completed", reason="no_partition"),
        )
        for result in cases:
            with self.subTest(result=result):
                evaluation = evaluate_clustering(self.space, result, self.references)
                self.assertFalse(evaluation["partition"]["valid"])
                for score in evaluation["metrics"].values():
                    self.assertIsNone(score["value"])
                    self.assertTrue(score["reason"])
        self.assertTrue(cases[1].valid)  # Contract permits k=n; headline-quality policy excludes it.
        self.assertEqual(partition_diagnostics(cases[1])["singleton_count"], 4)

    def test_an_individual_singleton_is_flagged_but_not_automatically_invalid(self):
        result = SolverResult(self.features.sample_ids, (0, 1, 1, 1), "completed")
        self.assertTrue(partition_diagnostics(result)["valid"])
        self.assertEqual(partition_diagnostics(result)["cluster_sizes"], {"0": 1, "1": 3})
        self.assertEqual(partition_diagnostics(result)["singleton_count"], 1)
        self.assertIsNotNone(evaluate_silhouette(self.space.features, result).value)

    def test_two_samples_cannot_have_a_headline_silhouette(self):
        result = SolverResult(self.features.sample_ids[:2], (0, 1), "completed")
        features = FeatureData(result.sample_ids, ("x",), np.array([[0.], [1.]]))
        self.assertEqual(evaluate_silhouette(features, result).reason, "all_singleton_partition")

    def test_degenerate_reference_policy_is_explicit(self):
        for labels, reason in ((("B",) * 4, "single_class_reference_not_scored"),
                              (("a", "b", "c", "d"), "all_singleton_reference_not_scored")):
            references = EvaluationLabels(self.features.sample_ids, labels)
            score = evaluate_ari(self.result, references)
            self.assertIsNone(score.value)
            self.assertEqual(score.reason, reason)
        self.assertEqual(evaluate_ari(self.result, None).reason, "reference_labels_not_supplied")

    def test_kmeans_on_scaled_and_pca_coordinates_share_one_scoring_space(self):
        scaled = self.space.features
        reduced = fit_pca(scaled, 1).transform(scaled)
        scores = [evaluate_clustering(self.space, fit_kmeans(data).solver_result, self.references)["metrics"]
                  for data in (scaled, reduced)]
        self.assertEqual(scores[0], scores[1])
        self.assertEqual(scores[0]["ari"]["value"], 1.)


if __name__ == "__main__":
    unittest.main()
