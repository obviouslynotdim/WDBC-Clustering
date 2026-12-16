"""Generate synthetic data, learn feature extractors on it, and apply them to real data.

Two kinds of synthetic data:

* ``make_controlled`` - toy data whose informative features are known, used to
  check that an extractor finds the right signal.
* ``ClassGaussianGenerator`` - WDBC-like data: one multivariate Gaussian per
  class with Ledoit-Wolf shrinkage, fitted either to the features themselves
  or, with ``log_space=True``, to their logarithms. The log-space version
  reproduces the right skew of the WDBC measurements and keeps them positive.

Extractors (``fit_extractor``) are fitted on synthetic samples only, then
applied unchanged to real samples ("train on synthetic, test on real").
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal
import warnings

import numpy as np
from numpy.typing import NDArray
from sklearn.covariance import LedoitWolf
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_selection import mutual_info_classif
from sklearn.neural_network import MLPRegressor

ExtractorName = Literal["pca", "autoencoder", "lda", "mutual_info"]


def _xy(x: Any, y: Any) -> tuple[NDArray[np.float64], NDArray[np.int64]]:
    x, y = np.asarray(x, dtype=np.float64), np.asarray(y)
    if x.ndim != 2 or y.ndim != 1 or len(x) != len(y) or not len(y) or y.dtype.kind not in "iu":
        raise ValueError("X must be (n, d) and y must have n integer classes")
    if not np.isfinite(x).all():
        raise ValueError("X must be finite")
    return x, y.astype(np.int64)


def make_controlled(n_samples: int = 600, n_features: int = 30, n_informative: int = 4, *,
                    shift: float = 1.5, seed: int = 0
                    ) -> tuple[NDArray[np.float64], NDArray[np.int64], NDArray[np.bool_]]:
    """Balanced binary toy data; the third value marks the columns that carry the class signal.

    Every column is standard normal noise. In the first ``n_informative`` columns
    class 1 is shifted by ``shift``, so each of those columns separates the classes
    on its own; the remaining columns carry no class information.
    """
    if not 0 < n_informative <= n_features or n_samples < 2:
        raise ValueError("need 0 < n_informative <= n_features and n_samples >= 2")
    rng = np.random.default_rng(seed)
    y = np.arange(n_samples) % 2
    rng.shuffle(y)
    x = rng.normal(size=(n_samples, n_features))
    x[:, :n_informative] += shift * y[:, None]
    informative = np.zeros(n_features, dtype=bool)
    informative[:n_informative] = True
    return x, y.astype(np.int64), informative


@dataclass(frozen=True)
class ClassGaussianGenerator:
    """One Gaussian per class; ``priors`` are the class shares of the fit data.

    ``means`` and ``covariances`` describe the modelled space: the features, or
    ``log(x + log_offset)`` when ``log_offset`` is set.
    """

    classes: tuple[int, ...]
    priors: tuple[float, ...]
    means: NDArray[np.float64]
    covariances: NDArray[np.float64]
    log_offset: NDArray[np.float64] | None = None

    @classmethod
    def fit(cls, x: Any, y: Any, *, log_space: bool = False,
            log_offset_fraction: float = 0.1) -> "ClassGaussianGenerator":
        """Fit per-class Gaussians.

        Columns are standardized before Ledoit-Wolf shrinkage, so the fit does not
        depend on the units of each feature. With ``log_space`` the features must be
        nonnegative; each column is shifted by ``log_offset_fraction`` times its median
        before the log. A much smaller shift pushes exact zeros (11 WDBC rows have zero
        concavity) far into the left tail, inflates the fitted variance and produces
        extreme samples after ``exp``. The default 0.1 was chosen on WDBC training data
        in notebook 11.
        """
        x, y = _xy(x, y)
        classes = tuple(int(c) for c in np.unique(y))
        if len(classes) < 2 or any((y == c).sum() < 2 for c in classes):
            raise ValueError("need at least two samples of at least two classes")
        offset = None
        if log_space:
            median = np.median(x, axis=0)
            if log_offset_fraction <= 0 or (x < 0).any() or (median <= 0).any():
                raise ValueError("log_space needs a positive offset fraction and nonnegative features "
                                 "with a positive median in every column")
            offset = log_offset_fraction * median
            x = np.log(x + offset)
        center, scale = x.mean(axis=0), x.std(axis=0)
        scale[scale == 0] = 1.0
        means, covs = [], []
        for c in classes:
            estimator = LedoitWolf().fit((x[y == c] - center) / scale)
            means.append(center + scale * estimator.location_)
            covs.append(estimator.covariance_ * np.outer(scale, scale))
        priors = tuple(float((y == c).mean()) for c in classes)
        return cls(classes, priors, np.array(means), np.array(covs), offset)

    def sample(self, n_samples: int, seed: int, *, balanced: bool = False) -> tuple[NDArray[np.float64], NDArray[np.int64]]:
        """Draw ``n_samples`` rows; class counts follow the priors unless ``balanced``."""
        if isinstance(n_samples, bool) or not isinstance(n_samples, int) or n_samples < len(self.classes):
            raise ValueError("n_samples must be an integer >= the number of classes")
        rng = np.random.default_rng(seed)
        shares = np.full(len(self.classes), 1 / len(self.classes)) if balanced else np.array(self.priors)
        counts = np.floor(shares * n_samples).astype(int)
        counts[: n_samples - counts.sum()] += 1
        xs, ys = [], []
        for c, mean, cov, n in zip(self.classes, self.means, self.covariances, counts):
            xs.append(rng.multivariate_normal(mean, cov, size=int(n), method="cholesky"))
            ys.append(np.full(int(n), c, dtype=np.int64))
        order = rng.permutation(n_samples)
        x = np.vstack(xs)[order]
        if self.log_offset is not None:
            x = np.exp(x) - self.log_offset
        return x, np.concatenate(ys)[order]


class Autoencoder:
    """Symmetric MLP autoencoder (tanh); ``transform`` returns the bottleneck activations."""

    def __init__(self, n_components: int = 2, hidden: int = 16, *, alpha: float = 1e-3,
                 max_iter: int = 2000, seed: int = 0) -> None:
        self.model = MLPRegressor(hidden_layer_sizes=(hidden, n_components, hidden), activation="tanh",
                                  alpha=alpha, max_iter=max_iter, random_state=seed, tol=1e-6)

    def fit(self, x: Any) -> "Autoencoder":
        x = np.asarray(x, dtype=np.float64)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            self.model.fit(x, x)
        return self

    def transform(self, x: Any) -> NDArray[np.float64]:
        h = np.asarray(x, dtype=np.float64)
        for weights, bias in zip(self.model.coefs_[:2], self.model.intercepts_[:2]):
            h = np.tanh(h @ weights + bias)
        return h

    def reconstruction_error(self, x: Any) -> float:
        x = np.asarray(x, dtype=np.float64)
        return float(np.mean((self.model.predict(x) - x) ** 2))


@dataclass
class FeatureExtractor:
    """A fitted extractor. ``selected`` lists kept columns for ``mutual_info``."""

    name: str
    model: Any
    selected: NDArray[np.int64] | None = None
    scores: NDArray[np.float64] | None = None

    def transform(self, x: Any) -> NDArray[np.float64]:
        x = np.asarray(x, dtype=np.float64)
        if self.name == "mutual_info":
            return x[:, self.selected]
        return np.asarray(self.model.transform(x), dtype=np.float64)


def fit_extractor(name: ExtractorName, x: Any, y: Any | None = None, *, n_components: int = 2,
                  seed: int = 0) -> FeatureExtractor:
    """Fit an extractor. ``pca`` and ``autoencoder`` ignore labels; ``lda`` and ``mutual_info`` need them."""
    x = np.asarray(x, dtype=np.float64)
    if name == "pca":
        return FeatureExtractor(name, PCA(n_components, random_state=seed).fit(x))
    if name == "autoencoder":
        return FeatureExtractor(name, Autoencoder(n_components, seed=seed).fit(x))
    if y is None:
        raise ValueError(f"{name} is supervised and needs y")
    x, y = _xy(x, y)
    if name == "lda":
        k = min(n_components, len(np.unique(y)) - 1)
        return FeatureExtractor(name, LinearDiscriminantAnalysis(n_components=k).fit(x, y))
    if name == "mutual_info":
        scores = mutual_info_classif(x, y, random_state=seed)
        selected = np.sort(np.argsort(scores)[::-1][:n_components]).astype(np.int64)
        return FeatureExtractor(name, None, selected, scores)
    raise ValueError(f"unknown extractor: {name}")
