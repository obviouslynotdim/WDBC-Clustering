"""Guided WDBC research experiment application."""

from copy import deepcopy
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import roc_curve

from ml_project.app_experiment import (METRICS, MODELS, evaluation_details, execute_experiment, learning_curve_for_run)
from ml_project.classes import encode_labels
from ml_project.data import load_wdbc, verify_wdbc


ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data/raw/wdbc.data"
STAGES = ["Data", "Preprocessing", "Representation", "Models", "Evaluation", "Review & run", "Results"]
CLASS_NAMES = np.array(["Benign", "Malignant"])
CLASS_COLORS = {"Benign": "#4C78A8", "Malignant": "#E45756"}
PANELS = {"All 30 features": None, "Mean features": "mean_", "Standard error features": "se_", "Worst features": "worst_"}
SCALING = {"Z-score standardization": "zscore", "Centered range scaling": "range"}
PERCENT_METRICS = {"matched_accuracy", "accuracy", "benign_recall", "malignant_recall"}
METRIC_EXPLANATIONS = {
    "Accuracy": "Out of all evaluated samples, what percentage did the model predict correctly?",
    "Matched accuracy": "Out of all clustered samples, what percentage agrees with the actual diagnosis after matching cluster numbers to classes?",
    "Benign recall": "Out of all actual benign samples, what percentage was correctly identified as benign? Also called specificity.",
    "Malignant recall": "Out of all actual malignant samples, what percentage was correctly identified as malignant? Also called sensitivity.",
    "ARI": "Adjusted Rand Index. Measures how closely the grouping agrees with the actual diagnoses, correcting for chance. A score of 1 means perfect agreement.",
    "Silhouette": "Measures how well-separated the clusters are in the standardized 30-feature space. Closer to 1 means clearer separation.",
    "NMI": "Normalized Mutual Information. Measures how much information the clusters share with the actual diagnoses, from 0 to 1.",
    "F1": "Combines malignant precision and recall into one score. A score of 1 means perfect precision and recall.",
    "ROC AUC": "Measures how well a classifier ranks malignant samples above benign samples across possible thresholds. A score of 1 means perfect ranking.",
}


def basic_metrics(task):
    accuracy = "Matched accuracy" if task == "Clustering" else "Accuracy"
    return [accuracy, "Benign recall", "Malignant recall"]


def evaluation_labels(settings):
    basic = basic_metrics(settings["task"])
    return basic + [label for label in METRICS[settings["task"]] if label not in basic and label in settings["metrics"]]


def explain_metrics(labels):
    st.markdown("\n".join(f"- **{label}** — {METRIC_EXPLANATIONS[label]}" for label in labels))


def initial_settings(features):
    return {"task": "Clustering", "panel": "All 30 features", "features": list(features.feature_names),
            "samples": len(features.sample_ids), "subset_seed": 42, "scaling": "zscore", "components": 0,
            "models": ["Gaussian mixture", "K-Means"], "seed": 42, "test_size": 0.2, "labeled_fraction": 0.05,
            "metrics": list(METRICS["Clustering"]), "recall_threshold": False}


@st.cache_data(show_spinner=False)
def read_dataset(path, checksum):
    # The verified checksum is part of the cache key.
    return load_wdbc(path)


def ensure_dataset():
    if not DATA_PATH.exists():
        with st.spinner("Downloading the verified WDBC dataset..."):
            try:
                subprocess.run([sys.executable, str(ROOT / "scripts/setup_data.py")], cwd=ROOT,
                               check=True, capture_output=True, text=True, timeout=90)
            except subprocess.CalledProcessError as exc:
                raise ValueError(exc.stderr.strip() or "Dataset setup failed.") from exc
    return verify_wdbc(DATA_PATH)


def move_to(stage):
    st.session_state.stage = stage
    st.rerun()


def reset(features):
    st.session_state.settings = initial_settings(features)
    st.session_state.stage = 0
    st.session_state.pop("run", None)
    for key in list(st.session_state):
        if key.startswith("field_"):
            del st.session_state[key]
    st.rerun()


def navigation(stage, features):
    columns = st.columns([1, 1.35, 1.45, 1, 1.1, 1.3, 1])
    for index, (column, name) in enumerate(zip(columns, STAGES)):
        if column.button(f"{index + 1}. {name}", key=f"nav_{index}", disabled=index >= stage,
                         type="primary" if index == stage else "secondary", use_container_width=True):
            move_to(index)
    progress, reset_column = st.columns([5, 1])
    progress.progress(stage / (len(STAGES) - 1), text=f"Step {stage + 1} of {len(STAGES)} — {STAGES[stage]}")
    if reset_column.button("Start over", use_container_width=True):
        reset(features)
    st.divider()


def scaling_name(value):
    return next(label for label, name in SCALING.items() if name == value)


def buttons(stage, valid=True, label="Continue"):
    back, forward = st.columns([1, 4])
    if stage and back.button("Back", key=f"back_{stage}"):
        move_to(stage - 1)
    if forward.button(label, disabled=not valid, type="primary", key=f"continue_{stage}"):
        move_to(stage + 1)


def metric_row(metrics):
    for column, (label, value) in zip(st.columns(len(metrics)), metrics.items()):
        column.metric(label, value)


def data_stage(features, labels, settings):
    st.header("1. Choose data and learning task")
    y = encode_labels(labels, features.sample_ids)
    metric_row({"Samples": len(y), "Available features": len(features.feature_names),
                "Benign": int((y == 0).sum()), "Malignant": int((y == 1).sum())})
    tasks = list(MODELS)
    task = st.radio("Learning task", tasks, index=tasks.index(settings["task"]), key="field_task")
    if task != settings["task"]:
        settings.update(task=task, models=list(MODELS[task])[:2], metrics=list(METRICS[task]),
                        seed=0 if task == "Semi-supervised learning" else 42)
    descriptions = {
        "Clustering": "Group samples without diagnoses, then compare the clusters to the reference classes.",
        "Semi-supervised learning": "Reveal a small labeled subset, train with both known and hidden labels, then score the hidden samples.",
        "Binary classification": "Train classifiers on labeled samples and evaluate them on a held-out test set.",
    }
    st.caption(descriptions[task])

    panel_options = [*PANELS, "Custom"]
    panel = st.selectbox("Feature panel", panel_options, index=panel_options.index(settings["panel"]), key="field_panel")
    settings["panel"] = panel
    if panel == "Custom":
        names = st.multiselect("Select measurements", features.feature_names, default=settings["features"], key="field_features")
    else:
        prefix = PANELS[panel]
        names = [name for name in features.feature_names if prefix is None or name.startswith(prefix)]
    settings["features"] = list(names)
    st.write(f"Selected measurements: {len(names)} of {len(features.feature_names)}")
    if names:
        sample_frame = pd.DataFrame(features.X[:, [features.feature_names.index(name) for name in names]], columns=names)
        with st.expander("Preview selected features"):
            preview = sample_frame.assign(**{"Sample ID": features.sample_ids, "Diagnosis": CLASS_NAMES[y]})
            st.dataframe(preview[["Sample ID", "Diagnosis", *names]], hide_index=True)
            feature = st.selectbox("Show feature distribution", names, key="field_distribution")
            st.plotly_chart(px.histogram(preview, x=feature, color="Diagnosis", barmode="overlay", opacity=0.65,
                                        color_discrete_map=CLASS_COLORS))
        with st.expander("Feature correlations"):
            st.plotly_chart(px.imshow(sample_frame.corr(), zmin=-1, zmax=1, color_continuous_scale="RdBu_r", aspect="auto"))
    if task == "Clustering":
        left, right = st.columns(2)
        settings["samples"] = int(left.number_input("Samples to cluster", min_value=40, max_value=len(y),
                                                   value=settings["samples"], key="field_samples"))
        settings["subset_seed"] = int(right.number_input("Sample selection seed", min_value=0, max_value=2**32 - 1,
                                                        value=settings["subset_seed"], key="field_subset_seed"))
        st.caption("The subset is selected randomly without inspecting the diagnoses.")
    else:
        st.caption(f"All {len(y)} samples are available for this experiment.")
    if len(names) < 2:
        st.warning("Choose at least two features for the experiment and visualization.")
    buttons(0, len(names) >= 2)


def preprocessing_stage(settings):
    st.header("2. Choose preprocessing")
    options = list(SCALING)
    label = st.radio("Scaling method", options, index=options.index(scaling_name(settings["scaling"])), key="field_scaling")
    settings["scaling"] = SCALING[label]
    if settings["scaling"] == "zscore":
        st.write("Subtract the feature mean and divide by its standard deviation.")
        st.latex(r"z = \frac{x - \mu}{\sigma}")
    else:
        st.write("Subtract the feature mean and divide by its range.")
        st.latex(r"z = \frac{x - \mu}{x_{\max} - x_{\min}}")
    if settings["task"] == "Binary classification":
        st.caption("Scaling is fitted only on the training split, including within each validation fold.")
    else:
        st.caption("Scaling uses the selected samples' features without diagnoses.")
    buttons(1)


def representation_stage(settings):
    st.header("3. Choose feature representation")
    options = ["Keep selected features", "Principal Component Analysis (PCA)"]
    choice = st.radio("Dimensionality reduction", options, index=int(bool(settings["components"])), key="field_reduction")
    if choice == options[1]:
        maximum = len(settings["features"])
        settings["components"] = int(st.number_input("Number of PCA components", 2, maximum,
                                                       min(settings["components"] or 2, maximum), key="field_components"))
        st.write(f"The model will receive {settings['components']} principal components.")
        if settings["task"] == "Binary classification":
            st.caption("PCA is fitted inside each training fold and on the final training split.")
    else:
        settings["components"] = 0
        st.write(f"The model will receive all {len(settings['features'])} selected measurements.")
    buttons(2)


def model_stage(settings):
    st.header("4. Choose models")
    task = settings["task"]
    settings["models"] = st.multiselect("Models to run (select one or more)", list(MODELS[task]),
                                        default=settings["models"], key=f"field_models_{task}")
    if task == "Clustering":
        st.caption("Each selected method produces two clusters. All methods receive the same representation and sample IDs.")
        settings["seed"] = int(st.number_input("Model seed", 0, 2**32 - 1, settings["seed"], key="field_model_seed"))
    elif task == "Semi-supervised learning":
        fractions = [0.02, 0.05, 0.1, 0.2]
        settings["labeled_fraction"] = st.selectbox("Labeled fraction", fractions, index=fractions.index(settings["labeled_fraction"]),
                                                   format_func=lambda value: f"{value:.0%}", key="field_labeled_fraction")
        settings["seed"] = int(st.number_input("Label selection seed", 0, 2**32 - 1, settings["seed"], key="field_label_seed"))
        st.caption("All models see the same labeled subset. The remaining diagnoses are hidden until evaluation.")
    else:
        sizes = [0.2, 0.25, 0.3]
        settings["test_size"] = st.selectbox("Held-out test fraction", sizes, index=sizes.index(settings["test_size"]),
                                            format_func=lambda value: f"{value:.0%}", key="field_test_size")
        settings["seed"] = int(st.number_input("Train/test split seed", 0, 2**32 - 1, settings["seed"], key="field_split_seed"))
        st.caption("All classifiers use the same stratified split and five-fold cross-validation on the training samples.")
    if not settings["models"]:
        st.warning("Select at least one model.")
    buttons(3, bool(settings["models"]))


def evaluation_stage(settings):
    st.header("5. Choose evaluation metrics")
    task = settings["task"]
    basic = basic_metrics(task)
    extras = [label for label in METRICS[task] if label not in basic]
    if task == "Clustering":
        st.write("We evaluate the selected samples by matching the clusters to the reference diagnoses after clustering.")
    elif task == "Semi-supervised learning":
        st.write("We evaluate only the samples whose diagnoses were hidden during learning.")
    else:
        st.write("We evaluate the predictions on the held-out test samples.")
    st.subheader("Basic metrics")
    explain_metrics(basic)
    additional = st.multiselect("Additional metrics (optional)", extras, default=[label for label in extras if label in settings["metrics"]],
                                key=f"field_extra_metrics_{task}")
    settings["metrics"] = basic + additional
    if additional:
        explain_metrics(additional)
    if task == "Binary classification":
        options = ["Default threshold (0.5)", "Recall-oriented threshold (98% training CV target)"]
        choice = st.radio("Decision threshold", options, index=int(settings["recall_threshold"]), key="field_threshold")
        settings["recall_threshold"] = choice == options[1]
        st.caption("A sample is predicted malignant when its score meets the chosen threshold. The recall-oriented threshold is calculated from training predictions before testing.")
    buttons(4)


def summary(settings):
    task = settings["task"]
    rows = {"Learning task": task, "Dataset": "Wisconsin Diagnostic Breast Cancer (WDBC)",
            "Samples": str(settings["samples"]) if task == "Clustering" else "All 569 samples",
            "Features": f"{len(settings['features'])} — {settings['panel']}", "Scaling": scaling_name(settings["scaling"]),
            "Representation": f"PCA ({settings['components']} components)" if settings["components"] else "Keep selected features",
            "Models": ", ".join(settings["models"]), "Evaluation metrics": ", ".join(evaluation_labels(settings))}
    if task == "Clustering":
        rows.update({"Sample selection seed": str(settings["subset_seed"]), "Model seed": str(settings["seed"])})
    elif task == "Semi-supervised learning":
        rows.update({"Labeled fraction": f"{settings['labeled_fraction']:.0%}", "Label selection seed": str(settings["seed"])})
    else:
        rows.update({"Test fraction": f"{settings['test_size']:.0%}", "Split seed": str(settings["seed"]),
                     "Threshold": "Recall-oriented" if settings["recall_threshold"] else "0.5"})
    return pd.DataFrame(rows.items(), columns=["Setting", "Value"])


def review_stage(features, labels, settings):
    st.header("6. Review & run")
    st.write("Check the configuration before fitting the selected models.")
    st.dataframe(summary(settings), hide_index=True)
    with st.expander("Selected feature names"):
        st.write(", ".join(settings["features"]))
    back, run_button = st.columns([1, 4])
    if back.button("Back", key="review_back"):
        move_to(4)
    if run_button.button("Run experiment", type="primary"):
        status = st.progress(0, text="Preparing data...")
        try:
            run = execute_experiment(features, labels, deepcopy(settings),
                                     lambda index, name: status.progress(index / len(settings["models"]), text=f"Running {name}..."))
        except (ValueError, RuntimeError, np.linalg.LinAlgError) as exc:
            status.empty()
            st.error(f"Experiment failed: {exc}")
            return
        status.progress(1.0, text="Evaluation complete")
        st.session_state.run = run
        st.session_state.pop("learning_curve", None)
        move_to(6)


def format_metric(key, value):
    if value is None:
        return "Unavailable"
    return f"{value:.1%}" if key in PERCENT_METRICS else f"{value:.3f}"


def comparison_table(run, evaluations):
    settings = run["settings"]
    metric_names = METRICS[settings["task"]]
    rows = []
    for name, evaluation in evaluations.items():
        row = {"Model": name}
        for label in evaluation_labels(settings):
            row[label] = format_metric(metric_names[label], evaluation["metrics"][metric_names[label]])
        rows.append(row)
    return pd.DataFrame(rows)


def class_breakdown(evaluation, clustering):
    st.subheader("Correct and incorrect samples")
    total, correct = evaluation["total"], evaluation["correct"]
    st.write(f"**{correct} of {total} samples** were {'correctly grouped' if clustering else 'correctly predicted'}. {total - correct} were incorrect.")
    rows = [{"Actual diagnosis": label, "Total samples": row["total"], "Correct": row["correct"],
             "Incorrect": row["incorrect"], "Recall": format_metric("benign_recall", row["recall"])}
            for label, row in zip(CLASS_NAMES, evaluation["counts"])]
    st.dataframe(pd.DataFrame(rows), hide_index=True)
    st.caption("Recall is the percentage correctly identified within each actual diagnosis. The incorrect column shows the number missed for each class.")


def partition_detail(run, result, evaluation):
    settings, features, y = run["settings"], run["features"], run["y"]
    clustering = settings["task"] == "Clustering"
    predictions = result["predictions"]
    frame = pd.DataFrame({"PC1": run["projection"][:, 0], "PC2": run["projection"][:, 1],
                          "Sample ID": features.sample_ids, "Diagnosis": CLASS_NAMES[y]})
    if clustering:
        group = "Matched cluster"
        mapping = evaluation["mapping"]
        names = {cluster: f"Cluster {cluster} → {CLASS_NAMES[mapping[cluster]]}" if cluster in mapping else f"Cluster {cluster} (unmatched)"
                 for cluster in np.unique(predictions)}
        frame["Cluster"] = [f"Cluster {c}" for c in predictions]
        frame[group] = [names[c] for c in predictions]
        colors = {names[c]: CLASS_COLORS[CLASS_NAMES[mapping[c]]] if c in mapping else "#888888" for c in names}
        st.write("**Cluster matching:** " + ", ".join(names.values()))
        st.caption("The diagnosis names are assigned after clustering to maximize agreement with the actual diagnoses. Cluster numbers are arbitrary.")
    else:
        group = "Predicted diagnosis"
        colors = CLASS_COLORS
        frame[group] = CLASS_NAMES[predictions]
        frame["Label status"] = np.where(run["mask"], "Labeled", "Hidden")
        st.caption(f"{run['mask'].sum()} labeled and {(~run['mask']).sum()} hidden samples. Evaluation scores only hidden samples.")
    evaluated = frame if clustering else frame[frame["Label status"] == "Hidden"]
    st.subheader("Actual diagnosis vs. assignment")
    columns = list(names.values()) if clustering else list(CLASS_NAMES)
    matrix = pd.crosstab(evaluated["Diagnosis"], evaluated[group]).reindex(index=CLASS_NAMES, columns=columns, fill_value=0)
    matrix.index.name = "Actual diagnosis"
    st.dataframe(matrix)
    st.caption("Each cell counts how many samples of the actual diagnosis (row) were assigned to the group (column).")

    st.subheader("Visual comparison")
    variance = run["variance"]
    axes = {"PC1": f"PC1 ({variance[0]:.1%})", "PC2": f"PC2 ({variance[1]:.1%})"}
    left, right = st.columns(2)
    left.plotly_chart(px.scatter(frame, x="PC1", y="PC2", color=group, labels=axes, hover_data=["Sample ID"], title=group,
                                 color_discrete_map=colors))
    right.plotly_chart(px.scatter(frame, x="PC1", y="PC2", color="Diagnosis", labels=axes, hover_data=["Sample ID"],
                                  title="Reference diagnoses", color_discrete_map=CLASS_COLORS))
    if not clustering:
        st.caption("The plots show all samples. The evaluation above counts only hidden samples.")
    st.download_button("Download assignments", frame.to_csv(index=False), file_name="assignments.csv", mime="text/csv")


def classification_detail(run, name, result):
    test = run["test"]
    features, y, scores = run["features"], run["y"], result["scores"]
    metrics = result["metrics"]
    st.caption(f"{len(run['train'])} training and {len(test)} test samples. Threshold: {result['threshold']:.3f}.")
    left, right = st.columns(2)
    matrix = [[metrics["tn"], metrics["fp"]], [metrics["fn"], metrics["tp"]]]
    left.plotly_chart(px.imshow(matrix, x=CLASS_NAMES, y=CLASS_NAMES, text_auto=True, aspect="auto",
                                labels={"x": "Predicted diagnosis", "y": "Actual diagnosis", "color": "Samples"}, title="Actual vs. predicted diagnosis"))
    fpr, tpr, _ = roc_curve(y[test], scores)
    figure = go.Figure()
    figure.add_scatter(x=fpr, y=tpr, name=f"AUC {metrics['roc_auc']:.3f}")
    figure.add_scatter(x=[0, 1], y=[0, 1], name="Chance", line={"dash": "dash", "color": "gray"})
    figure.update_layout(title="Test ROC curve", xaxis_title="False positive rate", yaxis_title="True positive rate")
    right.plotly_chart(figure)

    st.subheader("Explore a test sample")
    position = st.selectbox("Sample ID", range(len(test)), format_func=lambda i: features.sample_ids[test[i]], key="field_test_sample")
    metric_row({"Reference diagnosis": CLASS_NAMES[y[test[position]]], "Predicted class": CLASS_NAMES[result['predictions'][position]],
                "Malignant probability": f"{scores[position]:.1%}"})
    with st.expander("Sample measurements"):
        st.dataframe(pd.DataFrame({"Feature": features.feature_names, "Value": features.X[test[position]]}), hide_index=True)

    st.subheader("Fitting behavior")
    metric_row({"Training accuracy": f"{result['train_accuracy']:.1%}",
                "5-fold validation accuracy": f"{result['cv_accuracy']:.1%}"})
    st.caption("Both fitting scores use the default threshold of 0.5. High training accuracy with much lower validation accuracy can suggest overfitting. Low scores on both can suggest underfitting.")
    st.caption("The learning curve uses only the training split.")
    if st.button("Calculate learning curve", key="curve_button"):
        with st.spinner("Calculating learning curve..."):
            try:
                st.session_state.learning_curve = (name, learning_curve_for_run(run, name))
            except (ValueError, RuntimeError) as exc:
                st.error(f"Learning curve failed: {exc}")
    curve = st.session_state.get("learning_curve")
    if curve and curve[0] == name:
        sizes, train, validation = curve[1]
        frame = pd.DataFrame({"Training samples": sizes, "Training accuracy": train, "Validation accuracy": validation})
        figure = px.line(frame, x="Training samples", y=["Training accuracy", "Validation accuracy"], markers=True,
                         labels={"value": "Accuracy", "variable": "Split"})
        figure.update_yaxes(tickformat=".0%", range=[0, 1.05])
        st.plotly_chart(figure)
    if MODELS[run["settings"]["task"]][name] == "mlp":
        history = result["model"].named_steps["model"].history_
        frame = pd.DataFrame({"Training loss": history["train_loss"], "Validation loss": history["val_loss"]})
        frame.insert(0, "Epoch", np.arange(1, len(frame) + 1))
        st.plotly_chart(px.line(frame, x="Epoch", y=["Training loss", "Validation loss"],
                                title="Neural network loss", labels={"value": "Binary cross-entropy"}))


def results_stage():
    run = st.session_state.run
    settings = run["settings"]
    st.header("7. Experiment results")
    for name, reason in run["errors"].items():
        st.error(f"{name}: {reason}")
    with st.expander("Executed configuration"):
        st.dataframe(summary(settings), hide_index=True)
    if run["models"]:
        task = settings["task"]
        labels = evaluation_labels(settings)
        basic = basic_metrics(task)
        metric_names = METRICS[task]
        evaluations = {name: evaluation_details(run, result) for name, result in run["models"].items()}
        population = {"Clustering": "selected samples", "Semi-supervised learning": "samples with hidden diagnoses",
                      "Binary classification": "held-out test samples"}[task]
        st.success(f"Completed {len(run['models'])} of {len(settings['models'])} selected models.")
        st.caption(f"All models were evaluated on the same {next(iter(evaluations.values()))['total']} {population}.")
        st.subheader("Model comparison")
        table = comparison_table(run, evaluations)
        st.dataframe(table, hide_index=True)
        with st.expander("What do the metrics mean?"):
            explain_metrics(labels)
        if task == "Binary classification":
            fitting = pd.DataFrame([{"Model": name, "Training accuracy": f"{result['train_accuracy']:.1%}",
                                     "5-fold validation accuracy": f"{result['cv_accuracy']:.1%}",
                                     "Test decision threshold": f"{result['threshold']:.3f}"}
                                    for name, result in run["models"].items()])
            with st.expander("Compare training and validation accuracy"):
                st.dataframe(fitting, hide_index=True)
                st.caption("Training and validation accuracy use the default threshold of 0.5.")
            export = table.merge(fitting, on="Model")
        else:
            export = table
        if len(run["models"]) > 1:
            label = st.selectbox("Metric to compare", labels, key="field_compare_metric")
            metric_key = metric_names[label]
            chart = pd.DataFrame({"Model": list(evaluations), label: [evaluation["metrics"][metric_key] for evaluation in evaluations.values()]})
            figure = px.bar(chart, x="Model", y=label, color="Model", title=f"Compare {label}")
            figure.update_layout(showlegend=False)
            if metric_key in PERCENT_METRICS:
                figure.update_yaxes(tickformat=".0%", range=[0, 1.05])
            st.plotly_chart(figure)
        st.download_button("Download evaluation", export.to_csv(index=False), file_name="evaluation.csv", mime="text/csv")
        st.divider()
        st.subheader("How did each model perform?")
        name = st.selectbox("Select a model to inspect", list(run["models"]), key="field_result_model")
        result = run["models"][name]
        evaluation = evaluations[name]
        metric_row({label: format_metric(metric_names[label], evaluation["metrics"][metric_names[label]]) for label in basic})
        class_breakdown(evaluation, task == "Clustering")
        extras = [label for label in labels if label not in basic]
        if extras:
            with st.expander("Additional evaluation scores"):
                metric_row({label: format_metric(metric_names[label], evaluation["metrics"][metric_names[label]]) for label in extras})
        if task == "Binary classification":
            classification_detail(run, name, result)
        else:
            partition_detail(run, result, evaluation)
    else:
        st.warning("No model completed. Review the configuration and try again.")
    if st.button("Edit experiment settings", type="primary"):
        move_to(0)


def main():
    st.set_page_config(page_title="WDBC Experiment Explorer", layout="wide")
    _, content, _ = st.columns([1, 12, 1])
    with content:
        experiment_page()


def experiment_page():
    st.title("WDBC Experiment Explorer")
    st.caption("Research and education demonstration")
    try:
        features, labels = read_dataset(DATA_PATH, ensure_dataset())
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        st.error(f"Unable to load the verified WDBC dataset: {exc}")
        st.code("python scripts/setup_data.py", language="bash")
        st.stop()
    if "settings" not in st.session_state:
        st.session_state.settings = initial_settings(features)
        st.session_state.stage = 0
    stage = st.session_state.stage
    settings = st.session_state.settings
    navigation(stage, features)
    if stage == 0:
        data_stage(features, labels, settings)
    elif stage == 1:
        preprocessing_stage(settings)
    elif stage == 2:
        representation_stage(settings)
    elif stage == 3:
        model_stage(settings)
    elif stage == 4:
        evaluation_stage(settings)
    elif stage == 5:
        review_stage(features, labels, settings)
    else:
        results_stage()


if __name__ == "__main__":
    main()
