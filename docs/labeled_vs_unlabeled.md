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

| Representation | K-Means | Ward | Gaussian mixture | Spectral (k-NN) |
|---|---|---|---|---|
| scaled (30) | ARI 0.654 / acc 0.905 | 0.575 / 0.880 | **0.774 / 0.940** | 0.761 / 0.937 |
| PCA (5) | 0.671 / 0.910 | 0.538 / 0.868 | 0.462 / 0.840 | 0.761 / 0.937 |
| PCA (2) | 0.659 / 0.907 | 0.659 / 0.907 | 0.655 / 0.905 | 0.649 / 0.903 |

The full-covariance Gaussian mixture and the k-NN spectral method do best
because they can follow elongated, non-spherical class shapes. K-Means is
stable across representations at about 90%. Internal metrics do not rank the
methods the way the diagnoses do: K-Means has the best Silhouette (0.343)
but not the best ARI. A good geometric partition is therefore not necessarily
the clinically meaningful one, which is why both kinds of metric are reported.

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
