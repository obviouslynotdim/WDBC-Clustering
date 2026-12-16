# Binary classification

Code: `src/ml_project/classification.py`. Walkthrough:
[13_binary_classification.ipynb](../notebooks/13_binary_classification.ipynb).
Settings: [configs/classification.json](../configs/classification.json), which
notebook 14 also uses.

## Protocol

- `stratified_split(y, 0.2, seed=42)`: 455 training and 114 test rows (42
  malignant). The test rows are scored once, at the end.
- `make_model(name)`: a `StandardScaler → classifier` pipeline, so scaling is
  learned inside each training fold. Models: `logistic_regression`, `svm_rbf`
  (RBF SVM with sigmoid-calibrated probabilities), `random_forest` and `knn`.
- `cross_validate(model, X, y)`: 5-fold stratified CV on the training split.
- `binary_metrics(y, pred, score)`: accuracy, balanced accuracy, precision,
  recall (sensitivity), specificity, F1, ROC AUC and confusion counts. Malignant
  is the positive class.
- `out_of_fold_scores` + `threshold_for_recall`: choose a decision threshold
  that reaches a target malignant recall on **training** out-of-fold scores.

## Results

Cross-validation (training split, mean ± SD over 5 folds):

| model | accuracy | recall | specificity | ROC AUC |
|---|---|---|---|---|
| logistic regression | 0.976 ± 0.009 | 0.947 ± 0.025 | 0.993 ± 0.010 | 0.992 ± 0.009 |
| SVM (RBF) | 0.969 ± 0.016 | 0.953 ± 0.016 | 0.979 ± 0.023 | 0.992 ± 0.008 |
| k-NN (k = 7) | 0.967 ± 0.017 | 0.918 ± 0.038 | 0.996 ± 0.008 | 0.988 ± 0.010 |
| random forest | 0.958 ± 0.026 | 0.929 ± 0.034 | 0.975 ± 0.027 | 0.988 ± 0.008 |

Held-out test split (114 rows):

| model, threshold | accuracy | recall | specificity | ROC AUC | missed malignant | false alarms |
|---|---|---|---|---|---|---|
| logistic regression, 0.5 | 0.965 | 0.929 | 0.986 | 0.996 | 3 | 1 |
| SVM (RBF), 0.5 | 0.974 | 0.952 | 0.986 | 0.995 | 2 | 1 |
| **SVM (RBF), 0.164** | 0.965 | **0.976** | 0.958 | 0.995 | **1** | 3 |
| random forest, 0.5 | 0.974 | 0.929 | 1.000 | 0.995 | 3 | 0 |
| k-NN, 0.5 | 0.956 | 0.905 | 0.986 | 0.982 | 4 | 1 |

## Interpretation

- All models reach a ROC AUC of about 0.99, so the classes are nearly
  separable. The linear model is as good as the non-linear ones, which agrees
  with the semi-supervised results (notebook 09).
- The SVM and logistic regression tie on CV ROC AUC (0.992). The SVM was
  chosen because its recall is higher and less variable.
- At the default threshold, every model misses 2–4 of the 42 test malignant
  cases. Lowering the SVM threshold to 0.164 (chosen on training data for ≥ 98%
  recall) cuts the missed cancers from 2 to 1, at the cost of 2 more false
  alarms. For screening, this is usually the preferred trade-off.
- Logistic regression's largest coefficient is `worst_texture`, a feature
  with only a moderate effect size by itself. Clustering underweights texture
  (notebook 12), but supervised learning can use it to separate the borderline
  cases. Because the size features are strongly correlated, their weight is
  spread over radius, perimeter and area.
- With 114 test rows, one sample is 0.9 percentage points of accuracy, so the
  differences between models on the test split are within noise. The CV
  table is the better basis for comparing them. [significance.md](significance.md)
  tests this formally: none of the differences is significant.
