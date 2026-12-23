"""Execute configured WDBC application experiments using the project methods."""

from pathlib import Path
import json

import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import AgglomerativeClustering, SpectralClustering
from sklearn.decomposition import PCA
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import StratifiedKFold, learning_curve
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from threadpoolctl import threadpool_limits

from .classes import encode_labels
from .classification import (binary_metrics, cross_validate, make_model, out_of_fold_scores,
                             stratified_split, threshold_for_recall)
from .comparison import contingency, external_metrics, internal_metrics
from .data import FeatureData, select_subset
from .kmeans import KMeansConfig, solve_kmeans
from .neural_network import BinaryMLP
from .pca import fit_pca
from .preprocessing import fit_scaler
from .semi_supervised import (cluster_then_label, hide_labels, label_spreading, labeled_mask,
                              labeled_only_baseline, score_unlabeled, self_training)


ROOT = Path(__file__).resolve().parents[2]
CLASSIFICATION = json.loads((ROOT / "configs/classification.json").read_text())
NEURAL_NETWORK = json.loads((ROOT / "configs/neural_network.json").read_text())
KMEANS = json.loads((ROOT / "configs/kmeans_baseline.json").read_text())["kmeans"]
SEMI = json.loads((ROOT / "configs/semi_supervised.json").read_text())

MODELS = {
    "Clustering": {"Gaussian mixture": "gmm", "K-Means": "kmeans", "Spectral (k-NN)": "spectral",
                   "Agglomerative (Ward)": "ward"},
    "Semi-supervised learning": {"Cluster-then-label (2 clusters)": "ctl", "Label Spreading": "spreading",
                                 "Self-Training": "self_training", "Labeled-only Logistic Regression": "labeled_only"},
    "Binary classification": {"Logistic Regression": "logistic_regression", "SVM (RBF)": "svm_rbf",
                              "Random Forest": "random_forest", "K-Nearest Neighbors": "knn",
                              "Neural Network (8 neurons)": "mlp"},
}
METRICS = {
    "Clustering": {"Matched accuracy": "matched_accuracy", "Benign recall": "benign_recall",
                   "Malignant recall": "malignant_recall", "ARI": "ari", "Silhouette": "silhouette", "NMI": "nmi"},
    "Semi-supervised learning": {"Accuracy": "accuracy", "Benign recall": "benign_recall",
                                 "Malignant recall": "malignant_recall", "F1": "malignant_f1"},
    "Binary classification": {"Accuracy": "accuracy", "Benign recall": "benign_recall", "Malignant recall": "malignant_recall",
                              "F1": "f1", "ROC AUC": "roc_auc"},
}


def make_classifier(name, settings):
    if name == "mlp":
        params = {**NEURAL_NETWORK["base"], **NEURAL_NETWORK["candidates"]["1 layer (8)"]}
        params["hidden_layers"] = tuple(params["hidden_layers"])
        model = Pipeline([("scale", StandardScaler()), ("model", BinaryMLP(**params))])
    else:
        model = make_model(name, seed=CLASSIFICATION["model_seed"])
    if settings["scaling"] == "range":
        # Centered range scaling, equivalent to (x - mean) / (max - min).
        model.set_params(scale=Pipeline([("range", MinMaxScaler()), ("center", StandardScaler(with_std=False))]))
    if settings["components"]:
        model.steps.insert(1, ("pca", PCA(n_components=settings["components"], svd_solver="full")))
    return model


def cluster(name, representation, settings):
    x = representation.X
    seed = settings["seed"]
    if name == "gmm":
        return GaussianMixture(2, covariance_type="full", n_init=5, random_state=seed).fit_predict(x)
    if name == "kmeans":
        result = solve_kmeans(representation, config=KMeansConfig(**{**KMEANS, "random_state": seed}))
        if not result.valid:
            raise RuntimeError(result.reason)
        return np.asarray(result.labels)
    if name == "spectral":
        return SpectralClustering(2, affinity="nearest_neighbors", n_neighbors=10, random_state=seed).fit_predict(x)
    return AgglomerativeClustering(2, linkage="ward").fit_predict(x)


def semi_supervised_predict(name, x, partial):
    if name == "ctl":
        return cluster_then_label(x, partial, seed=SEMI["kmeans_seed"]).predictions
    if name == "spreading":
        return label_spreading(x, partial, **SEMI["label_spreading"])
    if name == "self_training":
        return self_training(x, partial, **SEMI["self_training"])
    return labeled_only_baseline(x, partial)


def run_classifier(name, x, y, train, test, settings):
    model = make_classifier(name, settings)
    cv = cross_validate(model, x[train], y[train], n_splits=CLASSIFICATION["cv_folds"], seed=CLASSIFICATION["cv_seed"])
    threshold = 0.5
    if settings["recall_threshold"]:
        scores = out_of_fold_scores(model, x[train], y[train], n_splits=CLASSIFICATION["cv_folds"],
                                    seed=CLASSIFICATION["cv_seed"])
        threshold = threshold_for_recall(y[train], scores, CLASSIFICATION["target_recall"])
    model.fit(x[train], y[train])
    train_scores = model.predict_proba(x[train])[:, 1]
    scores = model.predict_proba(x[test])[:, 1]
    predictions = (scores >= threshold).astype(int)
    return {"model": model, "predictions": predictions, "scores": scores, "threshold": threshold,
            "metrics": binary_metrics(y[test], predictions, scores),
            "train_accuracy": float(np.mean((train_scores >= 0.5) == y[train])),
            "cv_accuracy": float(np.mean([fold["accuracy"] for fold in cv]))}


def execute_experiment(features, labels, settings, progress):
    """Fit only the selected models and keep the settings and data for evaluation."""
    task = settings["task"]
    if task == "Clustering":
        features = select_subset(features, settings["samples"], settings["subset_seed"])
    y = encode_labels(labels, features.sample_ids)
    indices = [features.feature_names.index(name) for name in settings["features"]]
    selected = FeatureData(features.sample_ids, tuple(settings["features"]), features.X[:, indices])
    run = {"settings": settings, "features": selected, "y": y, "models": {}, "errors": {}}

    with threadpool_limits(limits=1):
        if task == "Binary classification":
            train, test = stratified_split(y, settings["test_size"], settings["seed"])
            run.update(train=train, test=test)
        else:
            scaled = fit_scaler(selected, settings["scaling"]).transform(selected)
            pca = fit_pca(scaled, settings["components"] or 2)
            scores = pca.transform(scaled)
            representation = scores if settings["components"] else scaled
            run.update(projection=scores.X[:, :2], variance=pca.explained_variance_ratio[:2])
            if task == "Clustering":
                evaluation_space = fit_scaler(features).transform(features).X
            else:
                mask = labeled_mask(y, settings["labeled_fraction"], settings["seed"])
                partial = hide_labels(y, mask)
                run["mask"] = mask

        for index, display_name in enumerate(settings["models"]):
            progress(index, display_name)
            name = MODELS[task][display_name]
            try:
                if task == "Clustering":
                    predictions = cluster(name, representation, settings)
                    metrics = {**external_metrics(y, predictions), **internal_metrics(evaluation_space, predictions)}
                    result = {"predictions": predictions, "metrics": metrics}
                elif task == "Semi-supervised learning":
                    predictions = semi_supervised_predict(name, representation.X, partial)
                    result = {"predictions": predictions, "metrics": score_unlabeled(y, predictions, mask)}
                else:
                    result = run_classifier(name, selected.X, y, train, test, settings)
                run["models"][display_name] = result
            except (ValueError, RuntimeError, np.linalg.LinAlgError) as exc:
                run["errors"][display_name] = str(exc)
    return run


def evaluation_details(run, result):
    """Count correct and incorrect assignments in each task's evaluation population."""
    task = run["settings"]["task"]
    actual, predicted = run["y"], result["predictions"]
    mapping = {}
    if task == "Clustering":
        rows, columns = linear_sum_assignment(-contingency(actual, predicted))
        classes, clusters = np.unique(actual), np.unique(predicted)
        mapping = {int(clusters[column]): int(classes[row]) for row, column in zip(rows, columns)}
        predicted = np.array([mapping.get(int(cluster), -1) for cluster in predicted])
    elif task == "Semi-supervised learning":
        hidden = ~run["mask"]
        actual, predicted = actual[hidden], predicted[hidden]
    else:
        actual = actual[run["test"]]

    counts = []
    for label in (0, 1):
        total = int((actual == label).sum())
        correct = int(((actual == label) & (predicted == label)).sum())
        counts.append({"total": total, "correct": correct, "incorrect": total - correct,
                       "recall": correct / total if total else None})
    return {"mapping": mapping, "counts": counts, "total": len(actual), "correct": sum(row["correct"] for row in counts),
            "metrics": {**result["metrics"], "benign_recall": counts[0]["recall"], "malignant_recall": counts[1]["recall"]}}


def learning_curve_for_run(run, name):
    settings = run["settings"]
    x, y, train = run["features"].X, run["y"], run["train"]
    cv = StratifiedKFold(n_splits=CLASSIFICATION["cv_folds"], shuffle=True, random_state=CLASSIFICATION["cv_seed"])
    with threadpool_limits(limits=1):
        sizes, training, validation = learning_curve(
            make_classifier(MODELS[settings["task"]][name], settings), x[train], y[train], cv=cv,
            train_sizes=np.linspace(0.2, 1.0, 5), scoring="accuracy", shuffle=True,
            random_state=CLASSIFICATION["cv_seed"], error_score="raise",
        )
    return sizes, training.mean(axis=1), validation.mean(axis=1)
