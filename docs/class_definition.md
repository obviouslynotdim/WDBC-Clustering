# Class definition: benign and malignant

Every supervised and semi-supervised part of the project uses one fixed coding,
defined in `src/ml_project/classes.py` and shown in
[08_class_definition.ipynb](../notebooks/08_class_definition.ipynb).

| Index | Name | WDBC code | Role |
|---|---|---|---|
| 0 (`BENIGN`) | benign | `B` | negative class |
| 1 (`MALIGNANT`) | malignant | `M` | positive class (`POSITIVE_CLASS`) |

Malignant is the positive class because a missed malignant tumour (false
negative) is the costlier error. Precision, recall, F1 and ROC AUC are
therefore reported for the malignant class.

## Functions

- `encode_diagnosis(codes)` maps `B`/`M` to 0/1 and rejects any other value.
- `encode_labels(labels, sample_ids)` aligns `EvaluationLabels` to a feature
  matrix by sample ID before encoding, so the label order always follows the
  feature rows.
- `class_names(y)` maps 0/1 back to names.
- `class_distribution(y)` returns the count and share of both classes.

## Class balance

The verified WDBC file has 357 benign (62.7%) and 212 malignant (37.3%)
samples. Because of this imbalance, train/test and labeled/unlabeled splits are
stratified by class, and results report more than accuracy.

Diagnoses stay separate from features: clustering never reads them, and they
are used only to evaluate clusters, to supply the small labeled subset in
semi-supervised learning, and to train classifiers.
