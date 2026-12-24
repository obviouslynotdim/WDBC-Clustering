# Labeled vs. unlabeled data and clustering evaluation

Code: `src/ml_project/comparison.py`. Walkthrough:
[10_labeled_vs_unlabeled.ipynb](../notebooks/10_labeled_vs_unlabeled.ipynb).

## Functions

| Function | Measures |
|---|---|
| `external_metrics(y, clusters)` | ARI, NMI, homogeneity, completeness, V-measure, purity, and matched accuracy (best one-to-one cluster-to-class matching, Hungarian algorithm). Cluster numbers are arbitrary. |
| `internal_metrics(X, clusters)` | Silhouette (higher is better), Davies-Bouldin (lower), Calinski-Harabasz (higher); `None` for a single cluster. Uses no labels. |
| `contingency(y, clusters)` | class × cluster counts. |
| `subset_shift(X_a, X_b, names)` | per-feature standardized mean difference (SMD) and two-sample KS test. |
| `compare_labeled_unlabeled(y, clusters, mask)` | external metrics on the labeled part, the unlabeled part, and all samples. |
| `nearest_centroid_partition(X, centroids)` | assign to the nearest centroid. |

## Findings (z-scored 30 features, 10% stratified labeled subset)

**The labeled subset is representative.** No feature's KS test is significant
(0 of 30 at p < 0.05), and no |SMD| exceeds twice its sampling noise (SE ≈ 0.14
for 57 vs. 512 samples). The usual |SMD| < 0.1 rule flags 17 features, but
that rule assumes large groups; with 57 samples, chance alone produces SMDs of
that size. For contrast, a deliberately biased labeled set (the 10% largest
tumours, all of them malignant) differs on 25 of 30 features, with a mean
|SMD| of 1.33.

**Unsupervised clusters match the diagnoses fairly well.** With two clusters:

| Representation | K-Means | Spectral (k-NN) |
|---|---|---|
| scaled (30) | ARI 0.654 / acc 0.905 | **0.761 / 0.937** |
| PCA (5) | 0.671 / 0.910 | **0.761 / 0.937** |
| PCA (2) | 0.659 / 0.907 | 0.649 / 0.903 |

The k-NN spectral method does best on the full features and on five
components, because it groups samples through their nearest neighbours and can
follow non-spherical class shapes. On two components it loses that advantage.
K-Means is stable across representations at about 90%. Internal metrics do not
rank the methods the way the diagnoses do: on the full features K-Means has a
slightly higher Silhouette (0.343 vs. 0.337) but a lower ARI. A good geometric
partition is therefore not necessarily the clinically meaningful one, which is
why both kinds of metric are reported.

**The clusters fit labeled and unlabeled samples equally well.** K-Means
matched accuracy is 0.912 on the labeled part and 0.904 on the unlabeled
part. Labels learned from the labeled subset therefore transfer.

**Label-free vs. label-derived centroids.** Class centroids computed from
just 57 labeled samples give a nearest-centroid accuracy of 0.921 (ARI 0.707),
against 0.905 (ARI 0.654) for the K-Means centroids. The K-Means benign
centroid is 0.74 scaled units from the benign class mean, and the malignant
centroid is 1.25 away. The two class means are 6.34 apart. K-Means pulls the
malignant centroid toward the benign group, because malignant samples are
more spread out and K-Means prefers clusters of similar spread.

## Feature ablation

Notebook 10, section 5. Each removal covers the `mean`, `se` and `worst`
version of a measurement. Scaling, hyperparameters and seed (42) are unchanged.
Silhouette is always computed in the full scaled 30-feature space.

| Configuration | Features | Removed | K-Means: Silhouette / ARI / accuracy | Spectral: Silhouette / ARI / accuracy |
|---|---|---|---|---|
| Baseline | 30 | none | 0.343 / 0.654 / 0.905 | 0.337 / 0.761 / 0.937 |
| Size reduction | 24 | perimeter, area | 0.338 / 0.533 / 0.866 | 0.332 / 0.649 / 0.903 |
| Concavity reduction A | 27 | concavity | 0.345 / **0.712** / **0.923** | 0.331 / **0.792** / **0.946** |
| Concavity reduction B | 27 | concave points | **0.348** / 0.676 / 0.912 | 0.335 / 0.761 / 0.937 |
| Combined reduction A | 21 | perimeter, area, concavity | 0.338 / 0.533 / 0.866 | 0.331 / 0.643 / 0.902 |
| Combined reduction B | 21 | perimeter, area, concave points | 0.339 / 0.512 / 0.859 | 0.333 / 0.637 / 0.900 |
| PCA | 5 | replaced by 5 components | 0.345 / 0.671 / 0.910 | 0.336 / 0.761 / 0.937 |

- **Size:** radius, perimeter and area correlate at 0.95 or more, but removing
  perimeter and area makes both algorithms significantly worse (McNemar with
  Holm adjustment, p ≤ 0.002). The repeated columns probably help by giving
  size more weight in the distances.
- **Concavity and concave points** (r = 0.921 for the `mean` versions, 0.772
  for `se`, 0.855 for `worst`): removing either one does no significant harm,
  and neither does removing both (43 wrong for K-Means, 32 for spectral). There
  is no sign that they are complementary for clustering.
- **Best configuration:** removing concavity gives the highest ARI and accuracy,
  but the gain is not significant (Holm p = 0.13 and 0.90) and comes from benign
  samples, not from fewer missed malignant ones.
- **PCA** matches the baseline with 5 columns and needs no choice of features.

The diagnoses were used to compare the configurations, so the ranking is
exploratory.
