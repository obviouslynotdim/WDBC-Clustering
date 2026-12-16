import unittest

import numpy as np
from sklearn.datasets import make_blobs

from ml_project.semi_supervised import (
    UNLABELED, cluster_then_label, hide_labels, label_spreading, labeled_mask,
    labeled_only_baseline, score_unlabeled, self_training,
)


class SemiSupervisedTests(unittest.TestCase):
    def setUp(self):
        self.x, self.y = make_blobs(n_samples=200, centers=[[0, 0], [6, 6]], cluster_std=1.0, random_state=0)
        self.mask = labeled_mask(self.y, 0.05, seed=1)
        self.partial = hide_labels(self.y, self.mask)

    def test_mask_is_stratified_and_reproducible(self):
        self.assertEqual(self.mask.sum(), 10)
        self.assertEqual(set(self.y[self.mask]), {0, 1})
        np.testing.assert_array_equal(self.mask, labeled_mask(self.y, 0.05, seed=1))
        mask = labeled_mask(np.array([0] * 50 + [1] * 2), 0.01, seed=0)
        self.assertEqual(set(np.array([0] * 50 + [1] * 2)[mask]), {0, 1})
        with self.assertRaises(ValueError):
            labeled_mask(self.y, 1.0, seed=0)

    def test_hide_labels(self):
        self.assertTrue((self.partial[~self.mask] == UNLABELED).all())
        np.testing.assert_array_equal(self.partial[self.mask], self.y[self.mask])

    def test_cluster_then_label_names_clusters_from_votes(self):
        result = cluster_then_label(self.x, self.partial, n_clusters=2)
        self.assertEqual(sorted(result.cluster_to_class.values()), [0, 1])
        self.assertEqual(score_unlabeled(self.y, result.predictions, self.mask)["accuracy"], 1.0)

    def test_cluster_without_votes_takes_nearest_voted_class(self):
        partial = np.full_like(self.y, UNLABELED)
        partial[[0, 1]] = self.y[[0, 1]]
        partial[np.flatnonzero(self.y != self.y[0])[0]] = 1 - self.y[0]
        result = cluster_then_label(self.x, partial, n_clusters=6)
        self.assertTrue(result.unvoted_clusters)
        self.assertGreater((result.predictions == self.y).mean(), 0.95)

    def test_needs_both_classes(self):
        partial = np.full_like(self.y, UNLABELED)
        partial[0] = 0
        with self.assertRaises(ValueError):
            cluster_then_label(self.x, partial)

    def test_other_methods_recover_separable_classes(self):
        for method in (label_spreading, self_training, labeled_only_baseline):
            scores = score_unlabeled(self.y, method(self.x, self.partial), self.mask)
            self.assertGreater(scores["accuracy"], 0.95, method.__name__)
            self.assertEqual(scores["n_scored"], 190)

    def test_self_training_labels_every_sample_even_with_strict_threshold(self):
        pred = self_training(self.x, self.partial, threshold=0.999999)
        self.assertTrue(np.isin(pred, (0, 1)).all())

    def test_score_rejects_unlabeled_marker(self):
        with self.assertRaises(ValueError):
            score_unlabeled(self.y, self.partial, self.mask)


if __name__ == "__main__":
    unittest.main()
