import unittest

import numpy as np
from scipy import stats
from sklearn.datasets import make_blobs

from ml_project.classification import make_model
from ml_project.significance import (
    bootstrap_ci, corrected_ci, corrected_t_test, holm, mcnemar_test, repeated_cv,
)


class SignificanceTests(unittest.TestCase):
    def test_corrected_t_test_hand_computed(self):
        a = np.array([.9, .8, .85, .95])
        b = np.array([.8, .8, .80, .85])
        d = a - b  # mean 0.0625, sample variance 0.0022917
        se = np.sqrt((1 / 4 + .25) * d.var(ddof=1))
        result = corrected_t_test(a, b, test_train_ratio=.25)
        self.assertAlmostEqual(result["mean_diff"], .0625)
        self.assertAlmostEqual(result["t"], .0625 / se)
        self.assertAlmostEqual(result["p"], 2 * stats.t.sf(.0625 / se, 3))

    def test_correction_is_more_conservative_than_plain_t_test(self):
        rng = np.random.default_rng(0)
        a, b = rng.normal(.9, .02, 50), rng.normal(.895, .02, 50)
        plain_p = stats.ttest_rel(a, b).pvalue
        self.assertGreater(corrected_t_test(a, b, .25)["p"], plain_p)

    def test_identical_scores(self):
        self.assertEqual(corrected_t_test([.9, .9, .9], [.9, .9, .9], .25)["p"], 1.0)
        self.assertEqual(corrected_t_test([.9, .9, .9], [.8, .8, .8], .25)["p"], 0.0)

    def test_corrected_ci_contains_mean_and_widens_with_ratio(self):
        values = np.array([.9, .95, .92, .97, .93])
        mean, low, high = corrected_ci(values, .25)
        self.assertAlmostEqual(mean, values.mean())
        self.assertLess(low, mean)
        self.assertGreater(high, mean)
        self.assertGreater(corrected_ci(values, 1.0)[2], high)
        self.assertEqual(corrected_ci([.99, 1.0, 1.0, .98], .25, bounds=(0, 1))[2], 1.0)
        with self.assertRaises(ValueError):
            corrected_ci([.9], .25)

    def test_mcnemar_exact(self):
        y = np.zeros(20, int)
        a = np.zeros(20, int); a[:6] = 1     # A wrong on 6
        b = np.zeros(20, int); b[5:6] = 1    # B wrong on 1, shared with A
        result = mcnemar_test(y, a, b)
        self.assertEqual((result["only_a_wrong"], result["only_b_wrong"]), (5, 0))
        self.assertAlmostEqual(result["p"], 2 * .5 ** 5)
        self.assertEqual(mcnemar_test(y, y, y)["p"], 1.0)

    def test_holm_hand_computed(self):
        # Sorted p: .01, .02, .04 -> x3, x2, x1 = .03, .04, .04 (monotone); back in input order.
        np.testing.assert_allclose(holm([.04, .01, .02]), [.04, .03, .04])
        np.testing.assert_allclose(holm([.5, .9]), [1.0, 1.0])
        with self.assertRaises(ValueError):
            holm([1.5])

    def test_bootstrap_ci(self):
        y = np.array([0, 1] * 50)
        pred = y.copy(); pred[:10] = 1 - pred[:10]
        value, low, high = bootstrap_ci(y, pred, lambda t, p: float((t == p).mean()), n_boot=500)
        self.assertAlmostEqual(value, .9)
        self.assertTrue(low < .9 < high)
        self.assertEqual(bootstrap_ci(y, pred, lambda t, p: float((t == p).mean()), n_boot=200, seed=1),
                         bootstrap_ci(y, pred, lambda t, p: float((t == p).mean()), n_boot=200, seed=1))

    def test_repeated_cv_pairs_models_on_the_same_folds(self):
        x, y = make_blobs(90, centers=[[0, 0], [4, 4]], random_state=0)
        models = {"lr": make_model("logistic_regression"), "knn": make_model("knn")}
        rows = repeated_cv(models, x, y, n_splits=3, n_repeats=2)
        self.assertEqual(len(rows), 2 * 3 * 2)
        for name in models:
            self.assertEqual([r["fold"] for r in rows if r["model"] == name], list(range(6)))
        self.assertTrue(all(r["n_train"] + r["n_test"] == 90 for r in rows))


if __name__ == "__main__":
    unittest.main()
