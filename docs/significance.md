# Are the classifiers really different?

Code: `src/ml_project/significance.py`. Walkthrough:
[15_significance.ipynb](../notebooks/15_significance.ipynb). It uses the same
80/20 split as notebooks 13 and 14.

## Why this is needed

The classifiers in notebooks 13 and 14 differ by about one percentage point.
On the 114-row test split, one sample is 0.9 points, so differences of this
size need a statistical check before they mean anything.

## Methods

| Function | Purpose |
|---|---|
| `repeated_cv(models, X, y, n_splits=5, n_repeats=10)` | Scores every model on the same 50 folds, so fold scores are paired. |
| `corrected_ci(values, test_train_ratio, bounds=(0, 1))` | Mean and 95% interval of fold scores with the Nadeau–Bengio correction. |
| `corrected_t_test(a, b, test_train_ratio)` | Paired corrected resampled t-test. |
| `holm(p_values)` | Holm step-down adjustment for testing many pairs at once. |
| `mcnemar_test(y, pred_a, pred_b)` | Exact test on the test rows where two models disagree. |
| `bootstrap_ci(y, pred, metric)` | Percentile interval for a test-set metric (2,000 resamples). |

Folds of repeated cross-validation overlap in their training rows, so their
scores are correlated. A plain t-test treats them as independent and is
overconfident. The Nadeau–Bengio correction (Nadeau & Bengio, 2003; Bouckaert
& Frank, 2004) replaces the variance factor `1/k` with `1/k + n_test/n_train`
(here `1/50 + 0.25`).

## Results

Repeated 10 × 5-fold CV on the training split (mean and corrected 95% CI):

| model | accuracy | recall | ROC AUC |
|---|---|---|---|
| logistic regression | 0.973 [0.954, 0.991] | 0.947 [0.905, 0.989] | 0.994 [0.987, 1.000] |
| SVM (RBF) | 0.968 [0.951, 0.986] | 0.956 [0.923, 0.989] | 0.994 [0.988, 1.000] |
| neural network (8) | 0.971 [0.954, 0.988] | 0.957 [0.918, 0.996] | 0.994 [0.987, 1.000] |
| k-NN | 0.967 [0.950, 0.985] | 0.922 [0.881, 0.964] | 0.986 [0.972, 0.999] |
| random forest | 0.956 [0.936, 0.977] | 0.931 [0.888, 0.974] | 0.989 [0.979, 0.999] |

Paired tests against logistic regression (4 models × 3 metrics = 12 tests):

- Corrected t-test: the smallest p is 0.094 (random forest accuracy). After
  the Holm adjustment, **0 of 12** differences are significant.
- A plain paired t-test on the same folds would call **9 of 12** significant.
  This is the overconfidence the correction removes.

Test split (114 rows, 42 malignant):

| model | accuracy [95% bootstrap CI] | recall [95% CI] | McNemar p vs LR |
|---|---|---|---|
| logistic regression | 0.965 [0.930, 0.991] | 0.929 [0.841, 1.000] | |
| SVM (RBF) | 0.974 [0.947, 1.000] | 0.952 [0.881, 1.000] | 1.0 |
| random forest | 0.974 [0.939, 1.000] | 0.929 [0.846, 1.000] | 1.0 |
| neural network (8) | 0.974 [0.939, 1.000] | 0.929 [0.844, 1.000] | 1.0 |
| k-NN | 0.956 [0.912, 0.991] | 0.905 [0.800, 0.978] | 1.0 |

The models disagree on only 3–5 test rows, so the test split cannot tell
them apart.

## Conclusion

No classifier is significantly better than logistic regression, in
cross-validation or on the test split. The rankings in notebooks 13 and 14
are noise. Logistic regression is the sensible default, because it is the
simplest and easiest to interpret. To catch more malignant cases, lower the
decision threshold (notebook 13) instead of switching models. That changes
recall by about as much as a model switch would, but in a controlled
direction and with a known cost in false alarms.
