import unittest

import numpy as np

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError:  # plotting is an optional notebook dependency
    plt = None

from ml_project.qualitative import (
    cohens_d, disagreements, group_means, majority_mapping, plot_effect_sizes, plot_groups,
    plot_profile_heatmap,
)


class QualitativeTests(unittest.TestCase):
    def test_cohens_d_hand_computed(self):
        x = np.array([[0., 5.], [2., 5.], [4., 5.], [6., 5.]])
        y = np.array([0, 0, 1, 1])
        # Means 1 and 5, each class SD sqrt(2): d = 4 / sqrt(2). Constant column gives 0.
        np.testing.assert_allclose(cohens_d(x, y), [4 / np.sqrt(2), 0.])
        with self.assertRaises(ValueError):
            cohens_d(x[:3], y[:3])

    def test_group_means(self):
        ids, means = group_means(np.array([[1.], [3.], [10.]]), np.array([4, 4, 2]))
        np.testing.assert_array_equal(ids, [2, 4])
        np.testing.assert_allclose(means, [[10.], [2.]])

    def test_mapping_and_disagreements(self):
        y = np.array([0, 0, 1, 1, 1, 0])
        clusters = np.array([7, 7, 3, 3, 7, 3])
        self.assertEqual(majority_mapping(y, clusters), {3: 1, 7: 0})
        np.testing.assert_array_equal(disagreements(y, clusters), [0, 0, 0, 0, 1, 2])

    @unittest.skipIf(plt is None, "matplotlib not installed")
    def test_plots_draw(self):
        fig, axes = plt.subplots(1, 3)
        z = np.random.default_rng(0).normal(size=(10, 2))
        labels = np.array([0, 1] * 5)
        plot_groups(axes[0], z, labels, names=("benign", "malignant"), highlight=labels == 1)
        plot_profile_heatmap(axes[1], np.zeros((2, 3)), ["a", "b"], ["f1", "f2", "f3"])
        order = plot_effect_sizes(axes[2], np.array([.1, -2., 1.]), ["a", "b", "c"])
        np.testing.assert_array_equal(order, [1, 2, 0])
        plt.close(fig)


if __name__ == "__main__":
    unittest.main()
