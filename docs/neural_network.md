# Classification neural network

Code: `src/ml_project/neural_network.py`. Walkthrough:
[14_neural_network.ipynb](../notebooks/14_neural_network.ipynb). Settings:
[configs/neural_network.json](../configs/neural_network.json); it uses the train/test
split in [configs/classification.json](../configs/classification.json).

## The model

`BinaryMLP` is a feed-forward network written in NumPy:

```
input (30, standardized) → [Dense → ReLU] × L → Dense(1) → sigmoid = P(malignant)
```

| Part | Choice |
|---|---|
| initialization | He normal (suits ReLU), zero biases |
| loss | binary cross-entropy from logits (numerically stable), optional `class_weight="balanced"`, plus `l2/2 · ΣW²` |
| optimizer | mini-batch Adam (β₁ = 0.9, β₂ = 0.999) |
| early stopping | stratified 15% validation split; stop after `patience` epochs without validation-loss improvement and restore the best weights |
| API | scikit-learn estimator (`fit`, `predict`, `predict_proba`, `clone`-able), so it works in a `Pipeline` with a `StandardScaler` and with `classification.cross_validate` |

Backpropagation is checked against central finite differences, with and
without class weights (`tests/test_neural_network.py`).

## Results

5-fold CV on the training split (the same folds as notebook 13):

| model | accuracy | recall | specificity | ROC AUC |
|---|---|---|---|---|
| **1 layer (8)** (chosen) | 0.969 ± 0.016 | 0.959 ± 0.026 | 0.975 ± 0.016 | **0.994 ± 0.009** |
| 2 layers (16, 8), L2 = 0.01 | 0.976 ± 0.009 | 0.947 ± 0.025 | 0.993 ± 0.010 | 0.993 ± 0.011 |
| 2 layers (16, 8), balanced | 0.976 ± 0.009 | 0.959 ± 0.016 | 0.986 ± 0.015 | 0.992 ± 0.011 |
| 2 layers (32, 16) | 0.967 ± 0.008 | 0.947 ± 0.032 | 0.979 ± 0.008 | 0.992 ± 0.012 |
| 2 layers (16, 8) | 0.965 ± 0.020 | 0.941 ± 0.029 | 0.979 ± 0.015 | 0.990 ± 0.011 |
| 3 layers (64, 32, 16) | 0.967 ± 0.016 | 0.929 ± 0.034 | 0.989 ± 0.010 | 0.986 ± 0.014 |
| logistic regression | 0.976 ± 0.009 | 0.947 ± 0.025 | 0.993 ± 0.010 | 0.992 ± 0.009 |
| sklearn `MLPClassifier` (16, 8), 500 epochs | 0.967 | 0.959 ± 0.034 | 0.972 ± 0.020 | 0.993 ± 0.006 |
| sklearn `MLPClassifier` (16, 8), early stopping | 0.908 ± 0.030 | 0.959 ± 0.016 | 0.877 ± 0.041 | 0.983 ± 0.010 |

Across 10 seeds on the test split, the chosen network averages accuracy
0.979 ± 0.009, recall 0.950 ± 0.024 and ROC AUC 0.996 ± 0.002. It misses
1–4 malignant cases depending on the seed.

Test split (seed 0, 114 rows, 42 malignant):

| model, threshold | accuracy | recall | specificity | ROC AUC | missed | false alarms |
|---|---|---|---|---|---|---|
| logistic regression, 0.5 | 0.965 | 0.929 | 0.986 | 0.996 | 3 | 1 |
| network (8), 0.5 | 0.974 | 0.929 | 1.000 | 0.992 | 3 | 0 |
| network (8), 0.312 | 0.974 | 0.952 | 0.986 | 0.992 | 2 | 1 |

## Interpretation

- **Bigger networks are not better here.** The smallest network has the best
  ROC AUC, and the 3-layer network is the worst. With 455 training rows and
  nearly linear class separation, the extra capacity mostly adds variance.
  Strong L2 or class weighting helps the (16, 8) network more than more layers do.
- **The network matches logistic regression but does not clearly beat it.**
  Their CV intervals overlap, and on the test split the difference is one
  sample. A corrected repeated-CV test finds no significant difference
  ([significance.md](significance.md)). The network's real advantage would show on non-linear boundaries
  (it reaches > 97% on the two-moons test data), which WDBC does not need.
- **Early stopping on validation loss with best-weight restore works.** It
  stops after about 80–500 epochs, depending on the seed. scikit-learn's
  accuracy-based early stopping stopped on a clearly worse model on this data.
- **The errors are mostly the same hard cases.** Two of the three missed
  malignant test samples (859983, 874858) are confidently wrong (P(malignant)
  < 0.03), and logistic regression misses them too (0.06 and 0.32). The third
  (862548, P = 0.42) is a near miss that logistic regression catches (0.58).
  Two of the three (859983, 862548) are also among the malignant samples that
  K-Means places with the benign group (notebook 12).
- **Threshold.** A recall-oriented threshold of 0.312, chosen from
  out-of-fold training scores, recovers one missed cancer at the cost of one
  false alarm.
