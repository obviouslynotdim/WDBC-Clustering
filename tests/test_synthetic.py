import unittest

import numpy as np
from sklearn.linear_model import LogisticRegression

from ml_project.synthetic import Autoencoder, ClassGaussianGenerator, fit_extractor, make_controlled


class SyntheticTests(unittest.TestCase):
    def test_controlled_data_marks_informative_columns(self):
        x, y, informative = make_controlled(n_samples=300, n_features=10, n_informative=3, seed=0)
        self.assertEqual(x.shape, (300, 10))
        self.assertEqual(informative.sum(), 3)
        self.assertTrue(informative[:3].all())

    def test_mutual_info_recovers_informative_columns(self):
        x, y, informative = make_controlled(n_samples=600, n_features=12, n_informative=3, seed=1)
        extractor = fit_extractor("mutual_info", x, y, n_components=3)
        np.testing.assert_array_equal(extractor.selected, np.flatnonzero(informative))
        self.assertEqual(extractor.transform(x).shape, (600, 3))

    def test_generator_reproduces_class_statistics(self):
        rng = np.random.default_rng(0)
        x = np.vstack([rng.normal(0, 1, (300, 3)), rng.normal(4, 2, (200, 3))])
        y = np.array([0] * 300 + [1] * 200)
        gen = ClassGaussianGenerator.fit(x, y)
        self.assertEqual(gen.priors, (0.6, 0.4))
        xs, ys = gen.sample(5000, seed=1)
        self.assertEqual(len(xs), 5000)
        self.assertAlmostEqual(ys.mean(), 0.4, places=3)
        np.testing.assert_allclose(gen.means[1], x[y == 1].mean(axis=0))
        np.testing.assert_allclose(xs[ys == 1].mean(axis=0), x[y == 1].mean(axis=0), atol=.15)
        np.testing.assert_allclose(xs[ys == 1].std(axis=0), x[y == 1].std(axis=0), rtol=.1)
        _, yb = gen.sample(101, seed=1, balanced=True)
        self.assertEqual(sorted(np.bincount(yb)), [50, 51])
        np.testing.assert_array_equal(gen.sample(10, seed=3)[0], gen.sample(10, seed=3)[0])

    def test_generator_validates_input(self):
        with self.assertRaises(ValueError):
            ClassGaussianGenerator.fit(np.zeros((3, 2)), np.zeros(3, int))
        gen = ClassGaussianGenerator.fit(np.random.default_rng(0).normal(size=(10, 2)), np.array([0, 1] * 5))
        with self.assertRaises(ValueError):
            gen.sample(1, seed=0)

    def test_extractors_trained_on_synthetic_transfer_to_real_like_data(self):
        rng = np.random.default_rng(0)
        real_x = np.vstack([rng.normal(0, 1, (200, 5)), rng.normal(2.5, 1, (200, 5))])
        real_y = np.array([0] * 200 + [1] * 200)
        syn_x, syn_y = ClassGaussianGenerator.fit(real_x, real_y).sample(400, seed=2)
        for name in ("pca", "autoencoder", "lda", "mutual_info"):
            extractor = fit_extractor(name, syn_x, syn_y, n_components=2)
            clf = LogisticRegression().fit(extractor.transform(syn_x), syn_y)
            self.assertGreater(clf.score(extractor.transform(real_x), real_y), .9, name)

    def test_supervised_extractors_need_labels(self):
        with self.assertRaises(ValueError):
            fit_extractor("lda", np.zeros((4, 2)))
        with self.assertRaises(ValueError):
            fit_extractor("nope", np.zeros((4, 2)), np.array([0, 1, 0, 1]))

    def test_autoencoder_bottleneck(self):
        x = np.random.default_rng(0).normal(size=(200, 6))
        ae = Autoencoder(n_components=3, hidden=8, max_iter=300).fit(x)
        z = ae.transform(x)
        self.assertEqual(z.shape, (200, 3))
        self.assertTrue((np.abs(z) <= 1).all())
        self.assertLess(ae.reconstruction_error(x), np.mean(x ** 2))


if __name__ == "__main__":
    unittest.main()
