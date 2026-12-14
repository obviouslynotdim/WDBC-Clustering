# Direct K-Means baseline

Open [05_kmeans_baseline.ipynb](../notebooks/05_kmeans_baseline.ipynb) using the
project environment and run the cells in order. The synthetic example works
offline. The optional WDBC example uses the downloaded file described in
[the data guide](../data/README.md). Install with `python -m pip install -e ".[notebook]"`
using that environment's Python.

## Input and output

`fit_kmeans(features, config=KMeansConfig(...))` accepts the existing label-free
`FeatureData`: an n-by-d finite numeric matrix, unique sample IDs in row order,
and unique feature names in column order. Raw coordinates, scaled coordinates,
and PCA scores use the same contract. It fits directly to those coordinates.
There is no graph, Laplacian, or spectral embedding in this baseline.

The returned `KMeansFit` contains a shared `SolverResult`, returned centers,
actual cluster sizes in cluster-number order, distinct-row count, selected fit's
iteration count, warnings, and timings. `to_dict()` produces JSON-safe metadata.
Use `solve_kmeans` when a component only requires `SolverResult`, for example
`partial(solve_kmeans, config=config)` as a `FeatureSolver`.

The cost is the sum, over input rows, of squared Euclidean distances to each
row's assigned returned center. It is minimized. The implementation independently
checks this sum against the backend's `inertia_`. This cost is specific to the
input representation: changing scaling or PCA dimension changes its meaning.
Do not compare raw, scaled, and reduced-space costs as evidence of better
clustering. Common-space
Silhouette and external-label ARI evaluation should use the shared evaluation protocol.

## Explicit settings

[configs/kmeans_baseline.json](../configs/kmeans_baseline.json) supplies the notebook
settings. `KMeansConfig` supplies identical algorithm defaults for Python callers.
These are proposed reproducible baseline settings, rather than tuned optima.

| Setting | Value and meaning |
|---|---|
| `n_clusters` | 2 requested groups; no diagnosis is consulted. |
| `init` | `k-means++`; scikit-learn's greedy variant. |
| `n_init` | 10 initializations within one fit, selecting the smallest inertia. |
| `random_state` | 42; explicit initialization seed. |
| `max_iter` | 300 iterations per initialization. |
| `tol` | 0.0001 convergence tolerance. |
| `algorithm` | `lloyd`. |
| `n_threads` | 1 numerical worker thread, limited during the fit with threadpoolctl. |

The backend uses `copy_x=True`. The [official KMeans documentation](https://scikit-learn.org/stable/modules/generated/sklearn.cluster.KMeans.html)
defines these settings and the returned attributes. In particular, its K-Means++
uses greedy candidate selection; it is not the vanilla algorithm of the original
paper. Ten initializations are **one fit**, not ten independent runs.
For independent repetitions, fit with predetermined different seeds and keep
every result. Reproducibility also requires matching data, versions,
and numerical environment; an integer seed alone does not promise identical
results across machines and library versions.

`n_iter_best_init` covers the selected initialization only. The library does not
expose total internal SSE evaluations across all starts, so that count is null
in the fit record.
Reaching `max_iter` is recorded as reaching the limit or stopping on the last
iteration; it does not prove nonconvergence. Returned centers can differ from the
means of final reassigned groups after early stopping, so the cost check uses the
actual returned centers and labels rather than recomputing new centers.

## Invalid inputs and outputs

- Invalid group counts (noninteger, below 2, or exceeding the sample count),
  malformed shapes/IDs, nonfinite values, and unsupported settings raise explicit
  precondition errors. The minimum group count follows the project's solver contract.
- Repeated coordinates with different IDs are retained as separate observations.
  If fewer than k distinct rows remain, no fit runs: the result is completed but
  invalid with reason `insufficient_distinct_samples`, no labels, and no cost.
  The requested k is never silently reduced.
- If a fit returns fewer than k occupied groups, its actual sizes (including
  zeros), cost, warning, and invalid reason are retained.
- Ordinary backend failures or inconsistent/nonfinite output become failed solver
  results, with no invented successful cost. A failure before the backend, such as fitting a scaler to all-constant
  features, is a preprocessing failure rather than a valid K-Means partition.

Cluster IDs are names, not diagnoses. The controlled four-point test compares
pairwise group membership, so swapping cluster numbers does not change correctness.
Its two vertical pairs have centers (0, 0.5) and (4, 4.5), and total squared-distance
cost 1. These are synthetic correctness checks, not breast-cancer project findings.

## Fitting and timing

```python
from ml_project.kmeans import KMeansConfig, fit_kmeans
from ml_project.preprocessing import fit_scaler
from ml_project.pca import fit_pca

scaled = fit_scaler(features).transform(features)
scores = fit_pca(scaled, 2).transform(scaled)
fitted = fit_kmeans(scores, config=KMeansConfig(random_state=42))
```

The example fits the scaler and PCA on the **unlabeled** rows, then fits K-Means.
Record the fitting population with the results. `fit_seconds` measures the backend
`.fit()` only; `total_seconds` also includes validation and cost/output checks, but
not scaling or PCA. Score the returned partition as described in
[clustering_evaluation.md](clustering_evaluation.md).

The notebook's eight-sample WDBC subset is a smoke demonstration, not a final
sample-size decision or repeated benchmark.
