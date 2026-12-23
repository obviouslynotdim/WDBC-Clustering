import unittest

import numpy as np

from ml_project.app_experiment import evaluation_details
from ml_project.comparison import external_metrics


class EvaluationDetailsTests(unittest.TestCase):
    def test_cluster_matching_and_class_recalls(self):
        actual = np.array([0] * 357 + [1] * 212)
        clusters = np.array([0] * 20 + [1] * 337 + [0] * 164 + [1] * 48)
        run = {"settings": {"task": "Clustering"}, "y": actual}
        result = {"predictions": clusters, "metrics": external_metrics(actual, clusters)}

        evaluation = evaluation_details(run, result)

        self.assertEqual(evaluation["mapping"], {0: 1, 1: 0})
        self.assertEqual(evaluation["correct"], 501)
        self.assertEqual(evaluation["counts"][1]["incorrect"], 48)
        self.assertAlmostEqual(evaluation["metrics"]["benign_recall"], 337 / 357)
        self.assertAlmostEqual(evaluation["metrics"]["malignant_recall"], 164 / 212)
        self.assertAlmostEqual(evaluation["correct"] / evaluation["total"], result["metrics"]["matched_accuracy"])

    def test_semi_supervised_counts_only_hidden_samples(self):
        run = {"settings": {"task": "Semi-supervised learning"}, "y": np.array([0, 1, 0, 1, 1]),
               "mask": np.array([True, True, False, False, False])}
        result = {"predictions": np.array([1, 0, 0, 1, 0]), "metrics": {}}

        evaluation = evaluation_details(run, result)

        self.assertEqual(evaluation["total"], 3)
        self.assertEqual(evaluation["correct"], 2)
        self.assertEqual(evaluation["metrics"]["benign_recall"], 1.0)
        self.assertEqual(evaluation["metrics"]["malignant_recall"], 0.5)

    def test_classification_counts_only_test_samples(self):
        run = {"settings": {"task": "Binary classification"}, "y": np.array([0, 1, 0, 1, 0]),
               "test": np.array([1, 2, 4])}
        result = {"predictions": np.array([1, 0, 1]), "metrics": {}}

        evaluation = evaluation_details(run, result)

        self.assertEqual(evaluation["total"], 3)
        self.assertEqual(evaluation["correct"], 2)
        self.assertEqual(evaluation["metrics"]["benign_recall"], 0.5)
        self.assertEqual(evaluation["metrics"]["malignant_recall"], 1.0)


if __name__ == "__main__":
    unittest.main()
