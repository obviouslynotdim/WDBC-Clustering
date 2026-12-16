# Semi-supervised learning

Code: `src/ml_project/semi_supervised.py`. Walkthrough:
[09_semi_supervised.ipynb](../notebooks/09_semi_supervised.ipynb). Settings:
[configs/semi_supervised.json](../configs/semi_supervised.json).

## Setting

All WDBC samples have a diagnosis, so the semi-supervised setting is
simulated. `labeled_mask(y, fraction, seed)` keeps a stratified share of labels
(at least one per class). `hide_labels` replaces every other diagnosis with
`UNLABELED = -1`. Hidden diagnoses are used only by `score_unlabeled`, which
scores predictions on the hidden samples alone.

Scaling is fitted on all samples' features. This uses no diagnosis, and using
unlabeled data is the point of the setting.

## Methods

| Function | Idea |
|---|---|
| `cluster_then_label(X, y_partial, n_clusters)` | K-Means on **all** samples without labels; each cluster takes the majority class of its labeled members. A cluster without a labeled member takes the class of the nearest centre that has one (`unvoted_clusters` lists them). |
| `label_spreading(X, y_partial)` | scikit-learn `LabelSpreading` on a k-NN graph. |
| `self_training(X, y_partial)` | `SelfTrainingClassifier(LogisticRegression)`; samples never confident enough to be pseudo-labeled are predicted by the final model. |
| `labeled_only_baseline(X, y_partial)` | Logistic regression trained on the labeled samples only (supervised reference). |

## Results (10 seeds per share, accuracy on hidden samples)

| labeled | CtL k=2 | CtL k=8 | label spreading | self-training | labeled only |
|---|---|---|---|---|---|
| 2% | 0.904 ± 0.001 | 0.860 ± 0.021 | 0.895 ± 0.038 | 0.909 ± 0.040 | 0.912 ± 0.036 |
| 5% | 0.904 ± 0.002 | 0.860 ± 0.024 | 0.902 ± 0.031 | 0.945 ± 0.014 | 0.944 ± 0.015 |
| 10% | 0.906 ± 0.004 | 0.874 ± 0.035 | 0.926 ± 0.017 | 0.956 ± 0.018 | 0.952 ± 0.017 |
| 20% | 0.904 ± 0.004 | 0.887 ± 0.010 | 0.947 ± 0.009 | 0.968 ± 0.007 | 0.965 ± 0.010 |

Cluster-then-label with two clusters is the most stable method. Very few
labels are enough for it, but the K-Means partition caps it at about 90%.
More clusters hurt when there are few labels, because small clusters get too
few votes. Because WDBC is close to linearly separable, a linear model trained
on a few dozen labels already does better. Self-training adds at most a small
gain.
