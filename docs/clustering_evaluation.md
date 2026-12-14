# Clustering evaluation and validity

Covers Euclidean Silhouette and external ARI. The numerical functions use scikit-learn's
[Silhouette](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.silhouette_score.html)
and [ARI](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.adjusted_rand_score.html)
implementations. Open [07_clustering_evaluation.ipynb](../notebooks/07_clustering_evaluation.ipynb)
in the project environment for the walkthrough. No new dependency is needed beyond
the existing core and notebook extras.

## Shared scoring representation

`prepare_evaluation_space(original_features, method="zscore")` fits the existing
scaler without diagnoses and returns an `EvaluationSpace`. Call it once and reuse
the same object across matched algorithms. The default fits on the supplied
unlabeled rows; `evaluation_features=` can select a different scoring population
while retaining that fit. Agree the fit population and original feature columns
with preprocessing owners before final comparisons. The helper cannot infer
whether a caller has incorrectly described PCA scores as original features.

The primary score uses all selected rows and Euclidean distances in these shared
scaled original columns, even if clustering used PCA or a graph. Constant columns follow the existing scaler's drop policy; an
all-constant fitting table raises an explicit setup error. Record the method,
centers, scales, dropped columns, fitting IDs, scoring IDs, ordered columns, and
scoring-value checksum. `EvaluationSpace.to_dict()` includes these fields.

The low-level `evaluate_silhouette(features, result)` scores the supplied geometry.
Use `evaluate_clustering(space, result, references)` for
the primary protocol. No reduced-space score is added automatically. If the
low-level function is used for an optional PCA-space diagnostic, save it under a
different name such as `silhouette_reduced`, with its dimension and fit metadata;
do not mix it into the primary `silhouette` column.

## IDs and evaluation-only labels

Scoring features must contain exactly the solver's sample-ID set; they are
reordered to the solver's row order. Missing/extra scoring IDs, duplicates,
nonfinite coordinates, and malformed arrays cannot yield a successful score.
Reference labels may come from a larger dataset: validate unique IDs and one
nonempty string label per ID, then select/reorder the required samples. Missing
references do not cause silent intersections or dropping of samples.

Diagnoses are supplied separately through `EvaluationLabels`, after solver
execution. They must not select subsets, scaling, PCA dimensions, graph settings,
stopping rules, or a preferred run. ARI needs no
feature geometry; an invalid geometry can disable Silhouette while ARI remains
available. Missing or malformed references disable ARI while leaving a valid
Silhouette available. Matching cluster names to diagnosis names is unnecessary.

## Explicit validity policy

`partition_diagnostics` reports requested/observed group counts, observed group
sizes keyed by label, singleton count, solver validity, and headline-quality
validity/reason. An unoccupied requested group is evident from observed versus
requested counts; arbitrary cluster numbers are not interpreted as contiguous
indices. Known K-Means sizes including zero entries also remain in its fit record.

| Condition | Initial protocol |
|---|---|
| Completed, requested group count met, 2 <= observed groups < samples | Eligible for quality evaluation. |
| Single group, all-singleton partition, wrong group count, or absent partition | Excluded from headline quality scores; null value with a reason. |
| Failed solver | Retain failure and available partial data/timing; no fabricated scores. |
| One singleton among otherwise admissible groups | Report it; not automatically an invalid partition. |
| Missing/unmatched reference labels | ARI unavailable independently of Silhouette. |
| Reference has only one class or every reference class is a singleton | ARI unavailable under the explicit project policy below. |

Silhouette's admissible range of group counts is a metric requirement. ARI can be
mathematically defined for some task-invalid partitions, so excluding their ARI
from the headline table is a **project reporting choice**, not an assertion that
ARI is undefined. The initial implementation also excludes single-class and
all-singleton reference populations, with dedicated reasons rather than adopting
a library edge-case convention as evidence of recovered diagnoses. These reference
exclusions are explicit conservative project choices and can be revisited with the
team; they do not prevent computing Silhouette. Two-observation partitions cannot
have both two groups and a defined Silhouette under this protocol.

`MetricResult` exposes `value`, `reason`, and a derived `status` of available or
unavailable. `to_dict()` uses the existing record format `{value, reason}`.
Zero and negative finite scores are actual values, never substitutes for missing
metrics. There is no universal score threshold that marks a valid partition good.

## Usage

```python
from ml_project.evaluation import prepare_evaluation_space, evaluate_clustering

space = prepare_evaluation_space(original_features)
evaluation = evaluate_clustering(space, solver_result, evaluation_labels)
```

Any method returning the shared `SolverResult` can be scored this way. Reuse the same
`space` for every method being compared. The labels are used only for ARI and never
reach a fitting function. K-Means cost stays separate from Silhouette and ARI.

Tests include a hand-computed one-dimensional Silhouette, perfect and crossed
ARI cases, renamed group labels, reordered IDs, singleton/invalid partitions,
and K-Means/PCA handoffs.
