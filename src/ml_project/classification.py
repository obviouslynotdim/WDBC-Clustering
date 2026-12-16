"""Binary classification of benign (0) vs malignant (1) with leakage-safe pipelines.

Every model is a scikit-learn ``Pipeline`` that starts with a ``StandardScaler``,
so scaling statistics are learned from the training rows only, including
inside each cross-validation fold.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from .classes import BENIGN, MALIGNANT, as_binary

MODEL_NAMES = ("logistic_regression", "svm_rbf", "random_forest", "knn")


def stratified_split(y: Any, test_size: float, seed: int) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
    """Train and test row indices with the class shares preserved in both."""
    y = as_binary(y)
    train, test = train_test_split(np.arange(len(y)), test_size=test_size, stratify=y, random_state=seed)
    return np.sort(train), np.sort(test)


def make_model(name: str, seed: int = 0) -> Pipeline:
    """A scaler followed by one classifier; all expose ``predict_proba``."""
    estimators = {
        "logistic_regression": LogisticRegression(max_iter=5000),
        # Platt-scaled probabilities via cross-validation (replaces the deprecated SVC(probability=True)).
        "svm_rbf": CalibratedClassifierCV(SVC(kernel="rbf", random_state=seed),
                                          method="sigmoid", cv=5, ensemble=False),
        "random_forest": RandomForestClassifier(n_estimators=300, random_state=seed),
        "knn": KNeighborsClassifier(n_neighbors=7),
    }
    if name not in estimators:
        raise ValueError(f"unknown model {name!r}; choose from {MODEL_NAMES}")
    return Pipeline([("scale", StandardScaler()), ("model", estimators[name])])


def binary_metrics(y_true: Any, y_pred: Any, y_score: Any | None = None) -> dict[str, float | int | None]:
    """Metrics with malignant as the positive class.

    recall = sensitivity = TP / (TP + FN); specificity = TN / (TN + FP).
    ``roc_auc`` needs scores (probability of malignant) and both classes present.
    """
    y_true, y_pred = as_binary(y_true, "y_true"), as_binary(y_pred, "y_pred")
    if y_true.shape != y_pred.shape:
        raise ValueError("y_true and y_pred must have the same length")
    tn, fp, fn, tp = (int(v) for v in confusion_matrix(y_true, y_pred, labels=[BENIGN, MALIGNANT]).ravel())

    def ratio(a: float, b: float) -> float:
        return a / b if b else 0.0

    precision, recall, specificity = ratio(tp, tp + fp), ratio(tp, tp + fn), ratio(tn, tn + fp)
    result: dict[str, float | int | None] = {
        "accuracy": ratio(tp + tn, len(y_true)),
        "balanced_accuracy": (recall + specificity) / 2,
        "precision": precision, "recall": recall, "specificity": specificity,
        "f1": ratio(2 * precision * recall, precision + recall),
        "roc_auc": None, "tn": tn, "fp": fp, "fn": fn, "tp": tp,
    }
    if y_score is not None:
        score = np.asarray(y_score, dtype=np.float64)
        if score.shape != y_true.shape:
            raise ValueError("y_score must have one score per sample")
        if len(np.unique(y_true)) == 2:
            result["roc_auc"] = float(roc_auc_score(y_true, score))
    return result


def cross_validate(model: Pipeline, x: Any, y: Any, *, n_splits: int = 5, seed: int = 0,
                   threshold: float = 0.5) -> list[dict[str, Any]]:
    """Stratified k-fold scores; a fresh clone of ``model`` is fitted in each fold."""
    x, y = np.asarray(x, dtype=np.float64), as_binary(y)
    folds = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    out = []
    for fold, (tr, va) in enumerate(folds.split(x, y)):
        fitted = clone(model).fit(x[tr], y[tr])
        score = fitted.predict_proba(x[va])[:, 1]
        out.append({"fold": fold, **binary_metrics(y[va], (score >= threshold).astype(int), score)})
    return out


def out_of_fold_scores(model: Pipeline, x: Any, y: Any, *, n_splits: int = 5, seed: int = 0) -> NDArray[np.float64]:
    """Malignant probability for every training row, each predicted by a model that did not see it."""
    x, y = np.asarray(x, dtype=np.float64), as_binary(y)
    scores = np.empty(len(y))
    for tr, va in StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed).split(x, y):
        scores[va] = clone(model).fit(x[tr], y[tr]).predict_proba(x[va])[:, 1]
    return scores


def threshold_for_recall(y: Any, scores: Any, target_recall: float) -> float:
    """Highest threshold whose malignant recall on (y, scores) is at least ``target_recall``.

    Pick it on training or validation scores, never on the test set.
    """
    y, scores = as_binary(y), np.asarray(scores, dtype=np.float64)
    if not 0 < target_recall <= 1:
        raise ValueError("target_recall must be in (0, 1]")
    positives = np.sort(scores[y == MALIGNANT])[::-1]
    if not len(positives):
        raise ValueError("need malignant samples")
    needed = int(np.ceil(target_recall * len(positives)))
    return float(positives[needed - 1])
