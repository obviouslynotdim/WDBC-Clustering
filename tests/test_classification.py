import unittest

import numpy as np
from sklearn.datasets import make_blobs

from ml_project.classification import (
    MODEL_NAMES, binary_metrics, cross_validate, make_model, out_of_fold_scores, stratified_split,
    threshold_for_recall,
)


class ClassificationTests(unittest.TestCase):
    def test_hand_computed_metrics(self):
        y = [1, 1, 1, 1, 0, 0, 0, 0, 0, 0]
        p = [1, 1, 1, 0, 1, 0, 0, 0, 0, 0]
        m = binary_metrics(y, p, [.9, .8, .7, .2, .6, .1, .1, .1, .1, .1])
        self.assertEqual((m["tp"], m["fn"], m["fp"], m["tn"]), (3, 1, 1, 5))
        self.assertAlmostEqual(m["accuracy"], .8)
        self.assertAlmostEqual(m["precision"], .75)
        self.assertAlmostEqual(m["recall"], .75)
        self.assertAlmostEqual(m["specificity"], 5 / 6)
        self.assertAlmostEqual(m["f1"], .75)
        self.assertAlmostEqual(m["balanced_accuracy"], (.75 + 5 / 6) / 2)
        # 4 positives x 6 negatives = 24 pairs; only (0.2 positive, 0.6 negative) is ranked wrongly.
        self.assertAlmostEqual(m["roc_auc"], 23 / 24)

    def test_degenerate_metrics(self):
        m = binary_metrics([0, 0], [0, 0], [.1, .2])
        self.assertEqual(m["recall"], 0.0)
        self.assertIsNone(m["roc_auc"])
        with self.assertRaises(ValueError):
            binary_metrics([0, 2], [0, 1])

    def test_split_is_stratified_and_disjoint(self):
        y = np.array([0] * 70 + [1] * 30)
        tr, te = stratified_split(y, .3, seed=0)
        self.assertEqual(len(set(tr) & set(te)), 0)
        self.assertEqual(len(te), 30)
        self.assertAlmostEqual(y[te].mean(), .3)

    def test_models_learn_separable_data(self):
        x, y = make_blobs(200, centers=[[0, 0], [5, 5]], random_state=0)
        for name in MODEL_NAMES:
            folds = cross_validate(make_model(name), x, y, n_splits=3)
            self.assertEqual(len(folds), 3)
            self.assertGreater(min(f["accuracy"] for f in folds), .95, name)
        with self.assertRaises(ValueError):
            make_model("nope")

    def test_threshold_for_recall(self):
        y = np.array([1, 1, 1, 1, 0, 0])
        s = np.array([.9, .7, .4, .2, .5, .1])
        self.assertEqual(threshold_for_recall(y, s, .5), .7)
        self.assertEqual(threshold_for_recall(y, s, .75), .4)
        self.assertEqual(threshold_for_recall(y, s, 1.0), .2)
        self.assertTrue(((s >= threshold_for_recall(y, s, .75))[y == 1]).mean() >= .75)

    def test_out_of_fold_scores(self):
        x, y = make_blobs(120, centers=[[0, 0], [5, 5]], random_state=1)
        s = out_of_fold_scores(make_model("logistic_regression"), x, y, n_splits=4)
        self.assertEqual(s.shape, (120,))
        self.assertGreater(((s >= .5) == y).mean(), .95)


if __name__ == "__main__":
    unittest.main()
