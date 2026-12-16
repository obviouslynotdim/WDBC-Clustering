# Learning and extracting features from synthetic data

Code: `src/ml_project/synthetic.py`. Walkthrough:
[11_synthetic_features.ipynb](../notebooks/11_synthetic_features.ipynb).
Settings: [configs/synthetic_features.json](../configs/synthetic_features.json).

## Synthetic data

- `make_controlled(n_samples, n_features, n_informative, shift, seed)`: balanced
  toy data in which every column is N(0, 1) noise, except the first
  `n_informative`, where class 1 is shifted by `shift`. It also returns a
  mask of the informative columns, so an extractor can be checked against
  the known answer.
- `ClassGaussianGenerator.fit(X, y)`: one multivariate Gaussian per class, with
  Ledoit-Wolf shrinkage covariance. `sample(n, seed, balanced=False)` draws new
  rows with the fitted class shares, or equal shares if `balanced=True`. In the
  notebook it is fitted on the **training split only**, so test rows never
  leak into the synthetic data.

## Feature extractors

`fit_extractor(name, X, y=None, n_components, seed)` returns an object with
`transform(X)`:

| name | labels | learns |
|---|---|---|
| `pca` | no | top principal components |
| `autoencoder` | no | bottleneck of a symmetric tanh MLP (d-16-k-16-d), trained to reconstruct its input |
| `lda` | yes | linear discriminant direction(s) |
| `mutual_info` | yes | the k columns with the highest mutual information with the class (`selected`, `scores`) |

## Findings

**Controlled data.** On the controlled data, mutual information selects exactly the 4 informative
columns. When the class shift is the largest source of variance, LDA and PCA also put about 70% of their weight on
those columns. When four *noise* columns are made louder (SD 3), PCA's first
component moves to the noise (82% of its weight), and a classifier on its 2
components falls to 54% accuracy. The supervised extractors stay at 94%.
Unsupervised extraction finds the largest structure, which is not
necessarily the class structure.

**WDBC-like synthetic data.** The generator matches the real training data's
per-class means (mean gap ≤ 0.02 SD), spreads (≤ 0.03 SD) and correlations
(≤ 0.05). A linear real-vs-synthetic discriminator scores AUC 0.43, so it
cannot tell them apart. The generator does not copy skew: the mean skewness is
1.76 in the real data and 0.46 in the synthetic data, and 8–15% of synthetic
values of the `se_*` features fall below the real minimum. This is a known
limit of a Gaussian generator.

**Train on synthetic, test on real** (171 real test rows; one row = 0.6%):

| extractor (dims) | test acc., learned on synthetic | learned on real train | K-Means ARI on test (syn / real) |
|---|---|---|---|
| all 30 features | 0.988 | 0.971 | 0.735 / 0.735 |
| LDA (1) | 0.988 | 0.982 | 0.908 / 0.953 |
| autoencoder (2) | 0.953 | 0.930 | 0.820 / 0.777 |
| PCA (2) | 0.953 | 0.942 | 0.715 / 0.735 |
| mutual info (5) | 0.959 | 0.959 | 0.616 / 0.616 |

Features learned from synthetic data transfer to real data with no loss.
The small gains over training on real data are within one or two test rows.
LDA gives the best single feature for both classification and clustering. The
feature ranking by mutual information is almost the same on synthetic and real
data (Spearman ρ = 0.97, with the same top 5). The top features are
`worst_perimeter`, `worst_radius`, `worst_area`, `mean_concave_points` and
`worst_concave_points`: tumour size and boundary concavity.
