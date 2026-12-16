import unittest

import numpy as np

from ml_project.classes import (
    BENIGN, CLASS_NAMES, MALIGNANT, POSITIVE_CLASS, class_distribution, class_names,
    encode_diagnosis, encode_labels,
)
from ml_project.data import EvaluationLabels


class ClassDefinitionTests(unittest.TestCase):
    def test_two_classes_with_malignant_positive(self):
        self.assertEqual(CLASS_NAMES, ("benign", "malignant"))
        self.assertEqual((BENIGN, MALIGNANT, POSITIVE_CLASS), (0, 1, 1))

    def test_encode_diagnosis(self):
        np.testing.assert_array_equal(encode_diagnosis(("B", "M", "M", "B")), [0, 1, 1, 0])
        for bad in ((), "BM", ("B", "x"), ("b",), (None,)):
            with self.assertRaises(ValueError):
                encode_diagnosis(bad)

    def test_encode_labels_reorders_by_id(self):
        labels = EvaluationLabels(("a", "b", "c"), ("B", "M", "B"))
        np.testing.assert_array_equal(encode_labels(labels), [0, 1, 0])
        np.testing.assert_array_equal(encode_labels(labels, ("b", "c", "a")), [1, 0, 0])
        with self.assertRaises(ValueError):
            encode_labels(labels, ("z",))

    def test_names_and_distribution(self):
        self.assertEqual(class_names([0, 1]), ("benign", "malignant"))
        with self.assertRaises(ValueError):
            class_names([2])
        dist = class_distribution([0, 0, 0, 1])
        self.assertEqual(dist["total"], 4)
        self.assertEqual(dist["benign"], {"count": 3, "share": .75})
        self.assertEqual(class_distribution([0])["malignant"]["count"], 0)


if __name__ == "__main__":
    unittest.main()
