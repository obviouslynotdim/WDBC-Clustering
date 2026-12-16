import unittest

import numpy as np

from ml_project.comparison import (
    best_match_accuracy, compare_labeled_unlabeled, contingency, external_metrics, internal_metrics,
    nearest_centroid_partition, purity, subset_shift,
)


class ComparisonTests(unittest.TestCase):
    def test_external_metrics_ignore_cluster_numbering(self):
        y = [0, 0, 1, 1]
        for clusters in ([0, 0, 1, 1], [5, 5, 2, 2]):
            m = external_metrics(y, clusters)
            self.assertAlmostEqual(m["ari"], 1.0)
            self.assertAlmostEqual(m["matched_accuracy"], 1.0)
            self.assertAlmostEqual(m["purity"], 1.0)

    def test_hand_computed_matching_and_purity(self):
        y = [0, 0, 0, 1, 1, 1]
        clusters = [1, 1, 0, 0, 0, 0]
        np.testing.assert_array_equal(contingency(y, clusters), [[1, 2], [3, 0]])
        self.assertAlmostEqual(best_match_accuracy(y, clusters), 5 / 6)
        self.assertAlmostEqual(purity(y, clusters), 5 / 6)
        # Three clusters, two classes: the third cluster cannot be matched.
        self.assertAlmostEqual(best_match_accuracy([0, 0, 1, 1], [0, 1, 2, 2]), 3 / 4)
        self.assertAlmostEqual(purity([0, 0, 1, 1], [0, 1, 2, 2]), 1.0)

    def test_internal_metrics(self):
        x = np.array([[0.], [1.], [9.], [10.]])
        m = internal_metrics(x, [0, 0, 1, 1])
        self.assertAlmostEqual(m["silhouette"], (17 / 19 + 15 / 17) / 2)
        self.assertIsNone(internal_metrics(x, [0, 0, 0, 0])["silhouette"])

    def test_subset_shift(self):
        rng = np.random.default_rng(0)
        same = subset_shift(rng.normal(size=(400, 2)), rng.normal(size=(400, 2)), ["a", "b"])
        self.assertTrue(all(abs(r["smd"]) < .2 for r in same))
        moved = subset_shift(rng.normal(size=(200, 1)) + 1, rng.normal(size=(200, 1)), ["a"])
        self.assertGreater(moved[0]["smd"], .7)
        self.assertLess(moved[0]["ks_p"], 1e-6)
        with self.assertRaises(ValueError):
            subset_shift(np.zeros((3, 2)), np.zeros((3, 2)), ["a"])

    def test_compare_labeled_unlabeled(self):
        y = np.array([0, 0, 1, 1, 0, 1])
        clusters = np.array([0, 0, 1, 1, 1, 0])
        mask = np.array([True, True, True, True, False, False])
        result = compare_labeled_unlabeled(y, clusters, mask)
        self.assertAlmostEqual(result["labeled"]["matched_accuracy"], 1.0)
        self.assertAlmostEqual(result["unlabeled"]["matched_accuracy"], 1.0)
        self.assertAlmostEqual(result["all"]["matched_accuracy"], 4 / 6)
        with self.assertRaises(ValueError):
            compare_labeled_unlabeled(y, clusters, np.ones(6, bool))

    def test_nearest_centroid(self):
        np.testing.assert_array_equal(
            nearest_centroid_partition([[0, 0], [9, 9], [1, 0]], [[0, 0], [10, 10]]), [0, 1, 0])


if __name__ == "__main__":
    unittest.main()
