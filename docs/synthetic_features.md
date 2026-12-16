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
- `ClassGaussianGenerator.fit(X, y, log_space=False, log_offset_fraction=0.1)`:
  one multivariate Gaussian per class, with Ledoit-Wolf shrinkage covariance.
  Columns are standardized before shrinkage, so the fit does not depend on
  feature units. With `log_space=True`, the Gaussians are fitted to
  `log(x + offset)`, where the offset is `log_offset_fraction` × the column
  median, and samples are transformed back with `exp`. This log-Gaussian
  version keeps measurements positive and right-skewed. `sample(n, seed,
  balanced=False)` draws new rows with the fitted class shares, or equal
  shares if `balanced=True`. In the notebook, the generators are fitted on the
  **training split only**, so test rows never leak into the synthetic data.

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

**WDBC-like synthetic data.** Two generators, fitted on the 398 training rows:

| | Gaussian | log-Gaussian | real |
|---|---|---|---|
| mean / std / corr gap (z units) | 0.014 / 0.022 / 0.042 | 0.019 / 0.086 / 0.047 | |
| mean skewness | 0.46 | 1.29 | 1.76 |
| values below real minimum | 4.7% | 0.5% | 0% |
| negative values | 2.7% | 0.1% | 0% |
| discriminator AUC, linear | 0.43 | 0.47 | |
| discriminator AUC, random forest | 0.87 | **0.65** | |

A linear discriminator cannot tell either generator from real data, because
both match the means and correlations. A random forest can also see
*shape*. It easily spots the Gaussian data, whose skewed features have become
symmetric and partly negative, and finds the log-Gaussian data much harder to
separate. The log offset matters. 11 training rows have exactly zero
concavity, and a tiny offset puts them far into the left tail of log space,
inflating the variance. A 1% offset gives an AUC of 0.74, which falls to 0.65
at 10% and then levels off (0.63 at 25%), while skewness keeps dropping. 10%
was chosen from these training-only numbers.

**Train on synthetic, test on real** (171 real test rows; one row = 0.6%):

| extractor (dims) | test acc. syn. Gaussian / log-Gaussian / real train | K-Means ARI on test (same order) |
|---|---|---|
| all 30 features | 0.988 / 0.953 / 0.971 | 0.735 / 0.735 / 0.735 |
| LDA (1) | 0.988 / 0.971 / 0.982 | 0.908 / 0.798 / 0.953 |
| autoencoder (2) | 0.953 / 0.965 / 0.930 | 0.820 / **0.930** / 0.777 |
| PCA (2) | 0.953 / 0.912 / 0.942 | 0.715 / 0.715 / 0.735 |
| mutual info (5) | 0.959 / 0.942 / 0.959 | 0.616 / 0.598 / 0.616 |

(For "all 30 features", K-Means runs on the test rows directly, so its ARI does
not depend on the source.)

Features learned from synthetic data transfer to real data. The more
realistic generator is **not** the more useful one for linear feature learning.
PCA and LDA depend only on means and covariances, which the plain Gaussian
matches best, so its wrong shape does not hurt them. The log-Gaussian data
helps the non-linear autoencoder, which can use the shape. It is worse for LDA
clustering, where its looser variance match shifts the learned direction.
Choose a Gaussian generator for linear feature learning, and the log-Gaussian
one wherever the generated values themselves are used (augmentation,
realistic stand-in data, tail-sensitive methods).

The feature ranking by mutual information is almost the same on synthetic and
real data (Spearman ρ = 0.97 Gaussian, 0.99 log-Gaussian). The top features are
`worst_perimeter`, `worst_radius`, `worst_area`, `mean_concave_points` and
`worst_concave_points`: tumour size and boundary concavity.
