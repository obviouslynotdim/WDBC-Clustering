import unittest

import numpy as np
from sklearn.base import clone
from sklearn.datasets import make_blobs, make_moons
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from ml_project.classification import cross_validate
from ml_project.neural_network import BinaryMLP, bce_with_logits


class NeuralNetworkTests(unittest.TestCase):
    def test_stable_bce(self):
        logits = np.array([0., 1000., -1000.])
        y = np.array([1., 1., 0.])
        self.assertAlmostEqual(bce_with_logits(logits, y), np.log(2) / 3)
        self.assertTrue(np.isfinite(bce_with_logits(np.array([1000.]), np.array([0.]))))

    def test_gradients_match_finite_differences(self):
        rng = np.random.default_rng(0)
        x, y = rng.normal(size=(12, 4)), (rng.random(12) > .5).astype(float)
        for class_weight in (None, "balanced"):
            net = BinaryMLP(hidden_layers=(5, 3), l2=.01, class_weight=class_weight)
            net._init_params(4, rng)
            sw = net._sample_weights(y)
            _, gw, gb = net._loss_and_grads(x, y, sw)
            for params, grads in ((net.weights_, gw), (net.biases_, gb)):
                for p, g in zip(params, grads):
                    numeric = np.zeros_like(p)
                    for idx in np.ndindex(p.shape):
                        old = p[idx]
                        p[idx] = old + 1e-6
                        up = net._loss_and_grads(x, y, sw)[0]
                        p[idx] = old - 1e-6
                        down = net._loss_and_grads(x, y, sw)[0]
                        p[idx] = old
                        numeric[idx] = (up - down) / 2e-6
                    np.testing.assert_allclose(g, numeric, rtol=1e-4, atol=1e-7)

    def test_learns_nonlinear_boundary(self):
        x, y = make_moons(400, noise=.1, random_state=0)
        net = BinaryMLP(hidden_layers=(32, 16), learning_rate=5e-3, epochs=400, random_state=0).fit(x, y)
        self.assertGreater((net.predict(x) == y).mean(), .97)
        proba = net.predict_proba(x)
        np.testing.assert_allclose(proba.sum(1), 1)
        self.assertLessEqual(net.best_epoch_, net.n_epochs_)
        self.assertEqual(len(net.history_["val_loss"]), net.n_epochs_)

    def test_reproducible_and_sklearn_compatible(self):
        x, y = make_blobs(150, centers=[[0, 0], [4, 4]], random_state=0)
        a = BinaryMLP(epochs=50, random_state=3).fit(x, y).predict_proba(x)
        b = clone(BinaryMLP(epochs=50, random_state=3)).fit(x, y).predict_proba(x)
        np.testing.assert_array_equal(a, b)
        pipe = Pipeline([("scale", StandardScaler()), ("model", BinaryMLP(epochs=100))])
        folds = cross_validate(pipe, x, y, n_splits=3)
        self.assertGreater(min(f["accuracy"] for f in folds), .95)

    def test_no_validation_split(self):
        x, y = make_blobs(60, centers=[[0, 0], [4, 4]], random_state=0)
        net = BinaryMLP(epochs=20, validation_fraction=0).fit(x, y)
        self.assertEqual(net.n_epochs_, 20)
        self.assertEqual(net.history_["val_loss"], [])

    def test_rejects_bad_input(self):
        with self.assertRaises(ValueError):
            BinaryMLP().fit(np.zeros((4, 2)), np.array([0, 0, 0, 0]))
        with self.assertRaises(ValueError):
            BinaryMLP().fit(np.zeros((4, 2)), np.array([0, 1, 2, 1]))
        with self.assertRaises(ValueError):
            BinaryMLP(class_weight="weird").fit(np.random.default_rng(0).normal(size=(20, 2)), np.array([0, 1] * 10))


if __name__ == "__main__":
    unittest.main()
