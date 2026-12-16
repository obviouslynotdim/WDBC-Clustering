"""A feed-forward neural network for benign/malignant classification, written in NumPy.

Architecture: input -> [Dense -> ReLU] x len(hidden_layers) -> Dense(1) -> sigmoid.
Loss: binary cross-entropy (optionally class-weighted) + L2 weight penalty.
Training: mini-batch Adam with early stopping on a stratified validation split.

``BinaryMLP`` follows the scikit-learn estimator API, so it can be used inside
a ``Pipeline`` and with ``clone``/cross-validation.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.model_selection import train_test_split

from .classes import as_binary


def _sigmoid(z: NDArray[np.float64]) -> NDArray[np.float64]:
    out = np.empty_like(z)
    pos = z >= 0
    out[pos] = 1 / (1 + np.exp(-z[pos]))
    ez = np.exp(z[~pos])
    out[~pos] = ez / (1 + ez)
    return out


def bce_with_logits(logits: NDArray[np.float64], y: NDArray[np.float64],
                    weights: NDArray[np.float64] | None = None) -> float:
    """Numerically stable mean binary cross-entropy computed from logits."""
    losses = np.maximum(logits, 0) - logits * y + np.log1p(np.exp(-np.abs(logits)))
    if weights is None:
        return float(losses.mean())
    return float((losses * weights).sum() / weights.sum())


class BinaryMLP(ClassifierMixin, BaseEstimator):
    """Multi-layer perceptron for 0/1 targets.

    Parameters
    ----------
    hidden_layers : sizes of the ReLU hidden layers, e.g. ``(16, 8)``.
    learning_rate : Adam step size.
    epochs : maximum passes over the training data.
    batch_size : mini-batch size.
    l2 : L2 penalty on weights (not biases), added to the loss as ``l2/2 * sum(W**2)``.
    class_weight : ``None`` or ``"balanced"`` (weights inversely proportional to class frequency).
    validation_fraction : share held out (stratified) for early stopping; 0 disables it.
    patience : epochs without validation-loss improvement before stopping; best weights are restored.
    random_state : seed for initialization, shuffling and the validation split.
    """

    def __init__(self, hidden_layers: tuple[int, ...] = (16, 8), learning_rate: float = 1e-3,
                 epochs: int = 500, batch_size: int = 32, l2: float = 1e-4, class_weight: str | None = None,
                 validation_fraction: float = 0.15, patience: int = 30, random_state: int = 0) -> None:
        self.hidden_layers = hidden_layers
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.batch_size = batch_size
        self.l2 = l2
        self.class_weight = class_weight
        self.validation_fraction = validation_fraction
        self.patience = patience
        self.random_state = random_state

    def _init_params(self, n_in: int, rng: np.random.Generator) -> None:
        sizes = [n_in, *self.hidden_layers, 1]
        # He initialization suits ReLU layers.
        self.weights_ = [rng.normal(0, np.sqrt(2 / a), (a, b)) for a, b in zip(sizes[:-1], sizes[1:])]
        self.biases_ = [np.zeros(b) for b in sizes[1:]]

    def _forward(self, x: NDArray[np.float64]) -> tuple[NDArray[np.float64], list[NDArray[np.float64]]]:
        """Return output logits and the activations of every layer (input first)."""
        activations = [x]
        h = x
        for w, b in zip(self.weights_[:-1], self.biases_[:-1]):
            h = np.maximum(h @ w + b, 0)
            activations.append(h)
        logits = (h @ self.weights_[-1] + self.biases_[-1]).ravel()
        return logits, activations

    def _loss_and_grads(self, x: NDArray[np.float64], y: NDArray[np.float64],
                        sw: NDArray[np.float64]) -> tuple[float, list[NDArray[np.float64]], list[NDArray[np.float64]]]:
        logits, acts = self._forward(x)
        loss = bce_with_logits(logits, y, sw) + self.l2 / 2 * sum(float((w ** 2).sum()) for w in self.weights_)
        # d(weighted mean BCE)/d(logit) = w_i * (sigmoid - y) / sum(w)
        delta = (sw * (_sigmoid(logits) - y) / sw.sum())[:, None]
        grad_w: list[NDArray[np.float64]] = [np.empty(0)] * len(self.weights_)
        grad_b: list[NDArray[np.float64]] = [np.empty(0)] * len(self.biases_)
        for layer in range(len(self.weights_) - 1, -1, -1):
            grad_w[layer] = acts[layer].T @ delta + self.l2 * self.weights_[layer]
            grad_b[layer] = delta.sum(axis=0)
            if layer:
                delta = (delta @ self.weights_[layer].T) * (acts[layer] > 0)
        return loss, grad_w, grad_b

    def _sample_weights(self, y: NDArray[np.float64]) -> NDArray[np.float64]:
        if self.class_weight is None:
            return np.ones_like(y)
        if self.class_weight != "balanced":
            raise ValueError("class_weight must be None or 'balanced'")
        n_pos = y.sum()
        n_neg = len(y) - n_pos
        return np.where(y == 1, len(y) / (2 * n_pos), len(y) / (2 * n_neg))

    def fit(self, x: Any, y: Any) -> "BinaryMLP":
        x = np.asarray(x, dtype=np.float64)
        y = as_binary(y)
        if x.ndim != 2 or len(x) != len(y):
            raise ValueError("X must be (n, d) with one label per row")
        if len(np.unique(y)) < 2:
            raise ValueError("both classes are needed to train")
        if any(int(h) < 1 for h in self.hidden_layers):
            raise ValueError("hidden layer sizes must be positive")
        self.classes_ = np.array([0, 1])
        self.n_features_in_ = x.shape[1]
        y = y.astype(np.float64)
        rng = np.random.default_rng(self.random_state)

        if self.validation_fraction > 0:
            x_tr, x_va, y_tr, y_va = train_test_split(x, y, test_size=self.validation_fraction, stratify=y,
                                                      random_state=self.random_state)
        else:
            x_tr, y_tr, x_va, y_va = x, y, None, None
        sw_tr = self._sample_weights(y_tr)
        sw_va = None if y_va is None else self._sample_weights(y_va)

        self._init_params(x.shape[1], rng)
        params = self.weights_ + self.biases_
        m = [np.zeros_like(p) for p in params]
        v = [np.zeros_like(p) for p in params]
        beta1, beta2, eps, step = 0.9, 0.999, 1e-8, 0

        self.history_: dict[str, list[float]] = {"train_loss": [], "val_loss": [], "val_accuracy": []}
        best_loss, best_params, best_epoch, waited = np.inf, None, 0, 0
        for epoch in range(self.epochs):
            order = rng.permutation(len(x_tr))
            for start in range(0, len(order), self.batch_size):
                batch = order[start:start + self.batch_size]
                _, gw, gb = self._loss_and_grads(x_tr[batch], y_tr[batch], sw_tr[batch])
                step += 1
                for i, (p, g) in enumerate(zip(params, gw + gb)):
                    m[i] = beta1 * m[i] + (1 - beta1) * g
                    v[i] = beta2 * v[i] + (1 - beta2) * g * g
                    p -= self.learning_rate * (m[i] / (1 - beta1 ** step)) / (np.sqrt(v[i] / (1 - beta2 ** step)) + eps)
            self.history_["train_loss"].append(bce_with_logits(self._forward(x_tr)[0], y_tr, sw_tr))
            if x_va is None:
                continue
            val_logits = self._forward(x_va)[0]
            val_loss = bce_with_logits(val_logits, y_va, sw_va)
            self.history_["val_loss"].append(val_loss)
            self.history_["val_accuracy"].append(float(((val_logits >= 0) == y_va).mean()))
            if val_loss < best_loss - 1e-6:
                best_loss, best_params, best_epoch, waited = val_loss, [p.copy() for p in params], epoch, 0
            else:
                waited += 1
                if waited >= self.patience:
                    break
        self.n_epochs_ = len(self.history_["train_loss"])
        if best_params is None:  # no validation split: keep the final weights
            best_epoch = self.n_epochs_ - 1
        else:
            for p, saved in zip(params, best_params):
                p[...] = saved
        self.best_epoch_ = best_epoch
        return self

    def decision_function(self, x: Any) -> NDArray[np.float64]:
        return self._forward(np.asarray(x, dtype=np.float64))[0]

    def predict_proba(self, x: Any) -> NDArray[np.float64]:
        p = _sigmoid(self.decision_function(x))
        return np.column_stack([1 - p, p])

    def predict(self, x: Any) -> NDArray[np.int64]:
        return (self.decision_function(x) >= 0).astype(np.int64)
