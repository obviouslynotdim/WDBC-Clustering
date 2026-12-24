"""Guided WDBC research experiment application."""

from copy import deepcopy
from html import escape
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
CLASS_COLORS = {"Benign": "#3f73a8", "Malignant": "#c2416b"}
COUNT_SCALE = ["#f3f5f7", "#3f73a8"]
CORRELATION_SCALE = ["#3f73a8", "#ffffff", "#c2416b"]
STYLE = """
<style>
[data-testid="stMainBlockContainer"] {max-width: 46rem; margin: 0 auto; padding-top: 3.5rem;}
[data-testid="stMainBlockContainer"]:has(.st-key-results) {max-width: 66rem;}
[data-testid="stSidebar"] [data-testid="stVerticalBlock"] {gap: 0.15rem;}
[class*="st-key-nav_"], [class*="st-key-nav_"] .stButton {width: 100% !important;}
.st-key-nav_0 {margin-top: 1rem;}
[class*="st-key-nav_"] button {width: 100%; justify-content: flex-start; text-align: left; border: 0;
    background: transparent; padding: 0.3rem 0.6rem; min-height: 0;}
[class*="st-key-nav_"] button > div {justify-content: flex-start;}
[class*="st-key-choice_"] {padding: 0 0.6rem 0.45rem;}
[class*="st-key-choice_"] p {font-size: 0.82rem; line-height: 1.35;}
.st-key-reset {margin-top: 1.25rem;}
.st-key-stage_actions {margin-top: 1.25rem;}
[data-testid="stMetricValue"] {font-size: 1.5rem; font-variant-numeric: tabular-nums;}
[data-testid="stTable"] td {font-variant-numeric: tabular-nums;}
[data-testid="stTable"] :is(th, td):not(:first-child), [data-testid="stTable"] :is(th, td):not(:first-child) * {text-align: right !important;}
.stButton button {transition: transform 120ms cubic-bezier(0.23, 1, 0.32, 1);}
.stButton button:active:not(:disabled) {transform: scale(0.98);}
@media (prefers-reduced-motion: reduce) {.stButton button:active:not(:disabled) {transform: none;}}
.defs {display: grid; grid-template-columns: minmax(8rem, 11rem) 1fr; margin: 0 0 1rem !important; padding: 0 !important; line-height: 1.5;}
.defs dt, .defs dd {margin: 0 !important; padding: 0.55rem 0; border-top: 1px solid #d5dbe1; overflow-wrap: anywhere;}
.defs dt {font-weight: 600; padding-right: 1rem;}
.split {display: flex; gap: 2px; height: 0.6rem; margin-bottom: 0.45rem;}
.split-key {display: flex; justify-content: space-between; font-size: 0.9rem; margin-bottom: 1rem;}
@media (max-width: 40rem) {.defs {grid-template-columns: 1fr;} .defs dd {border-top: 0; padding-top: 0;}}
</style>
"""
PANELS = {"All 30 features": None, "Mean features": "mean_", "Standard error features": "se_", "Worst features": "worst_"}
SCALING = {"Z-score standardization": "zscore", "Centered range scaling": "range"}
PERCENT_METRICS = {"matched_accuracy", "accuracy", "benign_recall", "malignant_recall"}
METRIC_EXPLANATIONS = {
    "Accuracy": "Share of scored samples the model got right.",
    "Matched accuracy": "Share of samples whose cluster agrees with the actual diagnosis, once each cluster is matched to one.",
    "Benign recall": "Share of benign samples identified as benign. Also called specificity.",
    "Malignant recall": "Share of malignant samples identified as malignant. Also called sensitivity.",
    "ARI": "Adjusted Rand Index. Agreement between clusters and diagnoses, corrected for chance. 1 is perfect, around 0 is random.",
    "Silhouette": "How clearly the clusters are separated, measured on all 30 standardized features. Closer to 1 is clearer.",
    "NMI": "Normalized Mutual Information. How much the clusters tell you about the diagnoses, from 0 to 1.",
    "F1": "Balance of precision and recall for malignant samples. 1 is perfect.",
    "ROC AUC": "How reliably malignant samples score higher than benign ones, across all thresholds. 1 is perfect, 0.5 is chance.",
}


def basic_metrics(task):
    accuracy = "Matched accuracy" if task == "Clustering" else "Accuracy"
    return [accuracy, "Benign recall", "Malignant recall"]


def evaluation_labels(settings):
    basic = basic_metrics(settings["task"])
    return basic + [label for label in METRICS[settings["task"]] if label not in basic and label in settings["metrics"]]


def definitions(rows):
    items = "".join(f"<dt>{escape(str(term))}</dt><dd>{escape(str(text))}</dd>" for term, text in rows.items())
    st.html(f'<dl class="defs">{items}</dl>')


def explain_metrics(labels):
    definitions({label: METRIC_EXPLANATIONS[label] for label in labels})


def show_chart(figure, container=st, **kwargs):
    figure.update_layout(legend={"title": "", "orientation": "h", "y": -0.22}, title_font_size=15, bargap=0.35)
    container.plotly_chart(figure, config={"displayModeBar": False}, **kwargs)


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
        with st.spinner("Downloading the WDBC dataset"):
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


def stage_choices(settings):
    count = len(settings["features"])
    return [f"{settings['task']}, {count} features", scaling_name(settings["scaling"]),
            f"PCA, {settings['components']} components" if settings["components"] else "Measurements as they are",
            ", ".join(settings["models"]), f"{len(evaluation_labels(settings))} metrics", ""]


def navigation(stage, features, settings):
    choices = stage_choices(settings)
    with st.sidebar:
        st.markdown("**WDBC Experiment Explorer**")
        st.caption("For research and teaching. Not for diagnosis.")
        for index, name in enumerate(STAGES):
            if st.button(name, key=f"nav_{index}", disabled=index >= stage):
                move_to(index)
            if index < stage and choices[index]:
                with st.container(key=f"choice_{index}"):
                    st.caption(choices[index])
        if st.button("Start over", key="reset"):
            reset(features)
    # The current step is disabled as a button, so mark it as the place you are.
    st.html(f"<style>.st-key-nav_{stage} button:disabled, .st-key-nav_{stage} button:disabled p "
            "{color: #1d2730; font-weight: 600;} "
            f".st-key-nav_{stage} button:disabled {{background: #dfe6ed;}}</style>")


def scaling_name(value):
    return next(label for label, name in SCALING.items() if name == value)


def buttons(stage, valid=True, label="Continue"):
    with st.container(key="stage_actions"):
        back, forward = st.columns([1, 5]) if stage else (None, st.container())
        if back and back.button("Back", key=f"back_{stage}"):
            move_to(stage - 1)
        if forward.button(label, disabled=not valid, type="primary", key=f"continue_{stage}"):
            move_to(stage + 1)


def metric_row(metrics):
    for column, (label, value) in zip(st.columns(len(metrics)), metrics.items()):
        column.metric(label, value)


def data_stage(features, labels, settings):
    st.header("Data and task")
    y = encode_labels(labels, features.sample_ids)
    benign, malignant = int((y == 0).sum()), int((y == 1).sum())
    st.write(f"The Wisconsin Diagnostic Breast Cancer dataset has {len(y)} cell samples from breast masses. "
             f"Each one has {len(features.feature_names)} measurements of the cell nuclei and a known diagnosis.")
    st.html(f'<div class="split" aria-hidden="true"><div style="flex:{benign};background:{CLASS_COLORS["Benign"]}"></div>'
            f'<div style="flex:{malignant};background:{CLASS_COLORS["Malignant"]}"></div></div>'
            f'<div class="split-key"><span>{benign} benign</span><span>{malignant} malignant</span></div>')
    tasks = list(MODELS)
    descriptions = {
        "Clustering": "Group the samples without using the diagnoses, then see how well the groups match them.",
        "Semi-supervised learning": "Show the models a few diagnoses, hide the rest, and score the hidden ones.",
        "Binary classification": "Train on labeled samples and test on samples the models have not seen.",
    }
    task = st.radio("Learning task", tasks, index=tasks.index(settings["task"]), key="field_task",
                    captions=[descriptions[name] for name in tasks])
    if task != settings["task"]:
        settings.update(task=task, models=list(MODELS[task])[:2], metrics=list(METRICS[task]),
                        seed=0 if task == "Semi-supervised learning" else 42)

    panel_options = [*PANELS, "Custom"]
    panel = st.selectbox("Measurements to use", panel_options, index=panel_options.index(settings["panel"]), key="field_panel")
    settings["panel"] = panel
    if panel == "Custom":
        names = st.multiselect("Select measurements", features.feature_names, default=settings["features"], key="field_features")
    else:
        prefix = PANELS[panel]
        names = [name for name in features.feature_names if prefix is None or name.startswith(prefix)]
    settings["features"] = list(names)
    if panel != "All 30 features":
        st.caption(f"{len(names)} of {len(features.feature_names)} measurements selected.")
    if names:
        sample_frame = pd.DataFrame(features.X[:, [features.feature_names.index(name) for name in names]], columns=names)
        with st.expander("Look at the data"):
            preview = sample_frame.assign(**{"Sample ID": features.sample_ids, "Diagnosis": CLASS_NAMES[y]})
            st.dataframe(preview[["Sample ID", "Diagnosis", *names]], hide_index=True)
            feature = st.selectbox("Distribution of", names, key="field_distribution")
            show_chart(px.histogram(preview, x=feature, color="Diagnosis", barmode="overlay", opacity=0.65,
                                    color_discrete_map=CLASS_COLORS, labels={"count": "Samples"}))
        with st.expander("How the measurements correlate"):
            show_chart(px.imshow(sample_frame.corr(), zmin=-1, zmax=1, color_continuous_scale=CORRELATION_SCALE, aspect="auto"))
    if task == "Clustering":
        left, right = st.columns(2)
        settings["samples"] = int(left.number_input("Samples to cluster", min_value=40, max_value=len(y),
                                                   value=settings["samples"], key="field_samples"))
        settings["subset_seed"] = int(right.number_input("Sample selection seed", min_value=0, max_value=2**32 - 1,
                                                        value=settings["subset_seed"], key="field_subset_seed"))
        st.caption("If you use fewer samples, they are picked at random without looking at the diagnoses.")
    else:
        st.caption(f"This task uses all {len(y)} samples.")
    if len(names) < 2:
        st.warning("Choose at least two measurements to continue.")
    buttons(0, len(names) >= 2)


def preprocessing_stage(settings):
    st.header("Preprocessing")
    st.write("The measurements have very different ranges, so they are put on a common scale first.")
    options = list(SCALING)
    label = st.radio("Scaling method", options, index=options.index(scaling_name(settings["scaling"])), key="field_scaling",
                     captions=["Subtract the mean, divide by the standard deviation.", "Subtract the mean, divide by the range."])
    settings["scaling"] = SCALING[label]
    if settings["scaling"] == "zscore":
        st.latex(r"z = \frac{x - \mu}{\sigma}")
    else:
        st.latex(r"z = \frac{x - \mu}{x_{\max} - x_{\min}}")
    if settings["task"] == "Binary classification":
        st.caption("The scale is worked out from the training samples only, including inside each validation fold.")
    else:
        st.caption("The scale is worked out from the measurements alone. Diagnoses are not used.")
    buttons(1)


def representation_stage(settings):
    st.header("Representation")
    st.write("Many of the measurements overlap. PCA can combine them into a few components.")
    options = ["Keep the measurements as they are", "Reduce them with PCA"]
    choice = st.radio("What the models receive", options, index=int(bool(settings["components"])), key="field_reduction")
    if choice == options[1]:
        maximum = len(settings["features"])
        settings["components"] = int(st.number_input("Number of components", 2, maximum,
                                                       min(settings["components"] or 2, maximum), key="field_components"))
        if settings["task"] == "Binary classification":
            st.caption("PCA is fitted on training samples only, including inside each validation fold.")
    else:
        settings["components"] = 0
    buttons(2)


def model_stage(settings):
    st.header("Models")
    task = settings["task"]
    settings["models"] = st.multiselect("Models to run", list(MODELS[task]),
                                        default=settings["models"], key=f"field_models_{task}")
    if task == "Clustering":
        st.caption("Every model sorts the same samples into two clusters.")
        settings["seed"] = int(st.number_input("Model seed", 0, 2**32 - 1, settings["seed"], key="field_model_seed"))
    elif task == "Semi-supervised learning":
        fractions = [0.02, 0.05, 0.1, 0.2]
        settings["labeled_fraction"] = st.selectbox("Labeled fraction", fractions, index=fractions.index(settings["labeled_fraction"]),
                                                   format_func=lambda value: f"{value:.0%}", key="field_labeled_fraction")
        settings["seed"] = int(st.number_input("Label selection seed", 0, 2**32 - 1, settings["seed"], key="field_label_seed"))
        st.caption("Every model sees the same labeled samples. The other diagnoses stay hidden until scoring.")
    else:
        sizes = [0.2, 0.25, 0.3]
        settings["test_size"] = st.selectbox("Held-out test fraction", sizes, index=sizes.index(settings["test_size"]),
                                            format_func=lambda value: f"{value:.0%}", key="field_test_size")
        settings["seed"] = int(st.number_input("Train/test split seed", 0, 2**32 - 1, settings["seed"], key="field_split_seed"))
        st.caption("Every classifier uses the same stratified split, with five-fold cross-validation on the training samples.")
    if not settings["models"]:
        st.warning("Choose at least one model to continue.")
    buttons(3, bool(settings["models"]))


def evaluation_stage(settings):
    st.header("Evaluation")
    task = settings["task"]
    basic = basic_metrics(task)
    extras = [label for label in METRICS[task] if label not in basic]
    if task == "Clustering":
        st.write("After clustering, each cluster is matched to a diagnosis and scored against the real ones.")
    elif task == "Semi-supervised learning":
        st.write("Only the samples whose diagnoses were hidden are scored.")
    else:
        st.write("Predictions are scored on the held-out test samples.")
    st.subheader("Always reported")
    explain_metrics(basic)
    additional = st.multiselect("Also report", extras, default=[label for label in extras if label in settings["metrics"]],
                                key=f"field_extra_metrics_{task}")
    settings["metrics"] = basic + additional
    if additional:
        explain_metrics(additional)
    if task == "Binary classification":
        options = ["Default (0.5)", "Tuned to miss fewer cancers"]
        choice = st.radio("Decision threshold", options, index=int(settings["recall_threshold"]), key="field_threshold",
                          captions=["Call a sample malignant when its score is at least 0.5.",
                                    "Aim for 98% malignant recall in cross-validation on the training samples."])
        settings["recall_threshold"] = choice == options[1]
        st.caption("The threshold is fixed before the test samples are scored.")
    buttons(4)


def summary(settings):
    task = settings["task"]
    rows = {"Learning task": task,
            "Samples": str(settings["samples"]) if task == "Clustering" else "All 569",
            "Features": settings["panel"] if settings["panel"] != "Custom" else f"{len(settings['features'])} chosen by hand", "Scaling": scaling_name(settings["scaling"]),
            "Representation": f"PCA ({settings['components']} components)" if settings["components"] else "Measurements as they are",
            "Models": ", ".join(settings["models"]), "Metrics": ", ".join(evaluation_labels(settings))}
    if task == "Clustering":
        rows.update({"Sample selection seed": str(settings["subset_seed"]), "Model seed": str(settings["seed"])})
    elif task == "Semi-supervised learning":
        rows.update({"Labeled fraction": f"{settings['labeled_fraction']:.0%}", "Label selection seed": str(settings["seed"])})
    else:
        rows.update({"Test fraction": f"{settings['test_size']:.0%}", "Split seed": str(settings["seed"]),
                     "Threshold": "Tuned to miss fewer cancers" if settings["recall_threshold"] else "0.5"})
    return rows


def review_stage(features, labels, settings):
    st.header("Review and run")
    definitions(summary(settings))
    with st.expander("Measurements used"):
        st.write(", ".join(settings["features"]))
    back, run_button = st.columns([1, 5])
    if back.button("Back", key="review_back"):
        move_to(4)
    if run_button.button("Run experiment", type="primary"):
        status = st.progress(0, text="Preparing the data")
        try:
            run = execute_experiment(features, labels, deepcopy(settings),
                                     lambda index, name: status.progress(index / len(settings["models"]), text=f"Running {name}"))
        except (ValueError, RuntimeError, np.linalg.LinAlgError) as exc:
            status.empty()
            st.error(f"The experiment stopped: {exc}")
            return
        status.progress(1.0, text="Done")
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
    total, correct = evaluation["total"], evaluation["correct"]
    verb = "grouped with the right diagnosis" if clustering else "predicted correctly"
    st.write(f"{correct} of {total} samples were {verb}. {total - correct} were not.")
    rows = [{"Actual diagnosis": label, "Samples": row["total"], "Correct": row["correct"],
             "Incorrect": row["incorrect"], "Recall": format_metric("benign_recall", row["recall"])}
            for label, row in zip(CLASS_NAMES, evaluation["counts"])]
    st.table(pd.DataFrame(rows).set_index("Actual diagnosis"))


def partition_detail(run, result, evaluation):
    settings, features, y = run["settings"], run["features"], run["y"]
    clustering = settings["task"] == "Clustering"
    predictions = result["predictions"]
    frame = pd.DataFrame({"PC1": run["projection"][:, 0], "PC2": run["projection"][:, 1],
                          "Sample ID": features.sample_ids, "Diagnosis": CLASS_NAMES[y]})
    if clustering:
        group = "Matched cluster"
        mapping = evaluation["mapping"]
        names = {cluster: f"Cluster {cluster} ({CLASS_NAMES[mapping[cluster]].lower()})" if cluster in mapping else f"Cluster {cluster} (unmatched)"
                 for cluster in np.unique(predictions)}
        frame["Cluster"] = [f"Cluster {c}" for c in predictions]
        frame[group] = [names[c] for c in predictions]
        colors = {names[c]: CLASS_COLORS[CLASS_NAMES[mapping[c]]] if c in mapping else "#888888" for c in names}
        st.caption("Cluster numbers are arbitrary. Each cluster is named after the diagnosis that gives the best overall match.")
    else:
        group = "Predicted diagnosis"
        colors = CLASS_COLORS
        frame[group] = CLASS_NAMES[predictions]
        frame["Label status"] = np.where(run["mask"], "Labeled", "Hidden")
        st.caption(f"{run['mask'].sum()} labeled and {(~run['mask']).sum()} hidden samples. Only the hidden ones are scored.")
    evaluated = frame if clustering else frame[frame["Label status"] == "Hidden"]
    st.subheader("Where the samples ended up")
    columns = list(names.values()) if clustering else list(CLASS_NAMES)
    matrix = pd.crosstab(evaluated["Diagnosis"], evaluated[group]).reindex(index=CLASS_NAMES, columns=columns, fill_value=0)
    matrix.index.name = "Actual diagnosis"
    st.table(matrix)

    st.subheader("Assigned and actual, side by side")
    st.caption("Samples plotted on the first two principal components.")
    variance = run["variance"]
    axes = {"PC1": f"PC1 ({variance[0]:.1%})", "PC2": f"PC2 ({variance[1]:.1%})"}
    left, right = st.columns(2)
    show_chart(px.scatter(frame, x="PC1", y="PC2", color=group, labels=axes, hover_data=["Sample ID"], title=group,
                                 color_discrete_map=colors), left)
    show_chart(px.scatter(frame, x="PC1", y="PC2", color="Diagnosis", labels=axes, hover_data=["Sample ID"],
                                  title="Actual diagnosis", color_discrete_map=CLASS_COLORS), right)
    if not clustering:
        st.caption("The plots show every sample. The scores above count only the hidden ones.")
    st.download_button("Download assignments (CSV)", frame.to_csv(index=False), file_name="assignments.csv", mime="text/csv")


def classification_detail(run, name, result):
    test = run["test"]
    features, y, scores = run["features"], run["y"], result["scores"]
    metrics = result["metrics"]
    st.caption(f"{len(run['train'])} training and {len(test)} test samples. Threshold: {result['threshold']:.3f}.")
    left, right = st.columns(2)
    matrix = [[metrics["tn"], metrics["fp"]], [metrics["fn"], metrics["tp"]]]
    show_chart(px.imshow(matrix, x=CLASS_NAMES, y=CLASS_NAMES, text_auto=True, aspect="auto",
                                labels={"x": "Predicted diagnosis", "y": "Actual diagnosis", "color": "Samples"}, title="Actual and predicted diagnosis",
                         color_continuous_scale=COUNT_SCALE).update_coloraxes(showscale=False), left)
    fpr, tpr, _ = roc_curve(y[test], scores)
    figure = go.Figure()
    figure.add_scatter(x=fpr, y=tpr, name=f"AUC {metrics['roc_auc']:.3f}", mode="lines", line_color="#3f73a8")
    figure.add_scatter(x=[0, 1], y=[0, 1], name="Chance", mode="lines", line={"dash": "dash", "color": "#6b7783"})
    figure.update_layout(title="ROC curve on the test samples", xaxis_title="False positive rate", yaxis_title="True positive rate")
    show_chart(figure, right)

    st.subheader("Look up a test sample")
    position = st.selectbox("Sample ID", range(len(test)), format_func=lambda i: features.sample_ids[test[i]], key="field_test_sample")
    metric_row({"Actual diagnosis": CLASS_NAMES[y[test[position]]], "Predicted": CLASS_NAMES[result['predictions'][position]],
                "Malignant probability": f"{scores[position]:.1%}"})
    with st.expander("Sample measurements"):
        st.dataframe(pd.DataFrame({"Feature": features.feature_names, "Value": features.X[test[position]]}), hide_index=True)

    st.subheader("Overfitting check")
    metric_row({"Training accuracy": f"{result['train_accuracy']:.1%}",
                "5-fold validation accuracy": f"{result['cv_accuracy']:.1%}"})
    st.caption("Training accuracy far above validation accuracy suggests overfitting. Low scores on both suggest underfitting. Both use a threshold of 0.5.")
    if st.button("Draw learning curve", key="curve_button"):
        with st.spinner("Drawing the learning curve from the training samples"):
            try:
                st.session_state.learning_curve = (name, learning_curve_for_run(run, name))
            except (ValueError, RuntimeError) as exc:
                st.error(f"Learning curve failed: {exc}")
    curve = st.session_state.get("learning_curve")
    if curve and curve[0] == name:
        sizes, train, validation = curve[1]
        frame = pd.DataFrame({"Training samples": sizes, "Training accuracy": train, "Validation accuracy": validation})
        figure = px.line(frame, x="Training samples", y=["Training accuracy", "Validation accuracy"], markers=True,
                         labels={"value": "Accuracy", "variable": "Split"}, color_discrete_sequence=["#9aa5b0", "#1d2730"])
        figure.update_yaxes(tickformat=".0%", range=[0, 1.05])
        show_chart(figure)
    if MODELS[run["settings"]["task"]][name] == "mlp":
        history = result["model"].named_steps["model"].history_
        frame = pd.DataFrame({"Training loss": history["train_loss"], "Validation loss": history["val_loss"]})
        frame.insert(0, "Epoch", np.arange(1, len(frame) + 1))
        show_chart(px.line(frame, x="Epoch", y=["Training loss", "Validation loss"],
                                title="Neural network loss", labels={"value": "Binary cross-entropy"}, color_discrete_sequence=["#9aa5b0", "#1d2730"]))


def results_stage():
    run = st.session_state.run
    settings = run["settings"]
    st.header("Results")
    for name, reason in run["errors"].items():
        st.error(f"{name}: {reason}")
    if run["models"]:
        task = settings["task"]
        labels = evaluation_labels(settings)
        basic = basic_metrics(task)
        metric_names = METRICS[task]
        evaluations = {name: evaluation_details(run, result) for name, result in run["models"].items()}
        population = {"Clustering": "selected samples", "Semi-supervised learning": "samples with hidden diagnoses",
                      "Binary classification": "held-out test samples"}[task]
        st.write(f"{settings['task']}, scored on {next(iter(evaluations.values()))['total']} {population}.")
        table = comparison_table(run, evaluations)
        st.table(table.set_index("Model"))
        with st.expander("What these metrics mean"):
            explain_metrics(labels)
        if task == "Binary classification":
            fitting = pd.DataFrame([{"Model": name, "Training accuracy": f"{result['train_accuracy']:.1%}",
                                     "5-fold validation accuracy": f"{result['cv_accuracy']:.1%}",
                                     "Test decision threshold": f"{result['threshold']:.3f}"}
                                    for name, result in run["models"].items()])
            with st.expander("Training and validation accuracy"):
                st.table(fitting.set_index("Model"))
                st.caption("Training and validation accuracy use a threshold of 0.5.")
            export = table.merge(fitting, on="Model")
        else:
            export = table
        if len(run["models"]) > 1:
            label = st.selectbox("Compare by", labels, key="field_compare_metric")
            metric_key = metric_names[label]
            chart = pd.DataFrame({"Model": list(evaluations), label: [evaluation["metrics"][metric_key] for evaluation in evaluations.values()]})
            chart["Score"] = [format_metric(metric_key, value) for value in chart[label]]
            figure = px.bar(chart, x=label, y="Model", text="Score", orientation="h")
            figure.update_traces(marker_color="#3f73a8", textposition="outside", cliponaxis=False)
            figure.update_yaxes(title="", autorange="reversed")
            if metric_key in PERCENT_METRICS:
                figure.update_xaxes(tickformat=".0%", range=[0, 1.1])
            figure.update_layout(height=110 + 48 * len(chart), margin={"t": 10, "r": 50})
            show_chart(figure)
        st.download_button("Download scores (CSV)", export.to_csv(index=False), file_name="evaluation.csv", mime="text/csv")
        st.subheader("One model in detail")
        name = st.selectbox("Model", list(run["models"]), key="field_result_model")
        result = run["models"][name]
        evaluation = evaluations[name]
        metric_row({label: format_metric(metric_names[label], evaluation["metrics"][metric_names[label]]) for label in basic})
        class_breakdown(evaluation, task == "Clustering")
        extras = [label for label in labels if label not in basic]
        if extras:
            with st.expander("Other scores"):
                metric_row({label: format_metric(metric_names[label], evaluation["metrics"][metric_names[label]]) for label in extras})
        if task == "Binary classification":
            classification_detail(run, name, result)
        else:
            partition_detail(run, result, evaluation)
    else:
        st.warning("None of the models finished. Change the settings and try again.")
    with st.expander("Settings used for this run"):
        definitions(summary(settings))
    if st.button("Change settings", type="primary"):
        move_to(0)


def main():
    st.set_page_config(page_title="WDBC Experiment Explorer", layout="wide")
    st.html(STYLE)
    experiment_page()


def experiment_page():
    try:
        features, labels = read_dataset(DATA_PATH, ensure_dataset())
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        st.error(f"The WDBC dataset could not be loaded: {exc}")
        st.code("python scripts/setup_data.py", language="bash")
        st.stop()
    if "settings" not in st.session_state:
        st.session_state.settings = initial_settings(features)
        st.session_state.stage = 0
    stage = st.session_state.stage
    settings = st.session_state.settings
    navigation(stage, features, settings)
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
        with st.container(key="results"):
            results_stage()


if __name__ == "__main__":
    main()
