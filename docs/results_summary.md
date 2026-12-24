# Results summary

One page covering the whole project. Each section links to its detailed
doc and notebook. All results use the verified WDBC file (569 samples, 30
features; see [the data guide](../data/README.md)).

## 1. Two classes ([class_definition.md](class_definition.md), nb 08)

Benign = 0, malignant = 1, and malignant is the positive class, because a
missed cancer is the costlier error. The data has 357 benign (62.7%) and 212
malignant (37.3%) samples, so every split is stratified and every result
reports more than accuracy.

## 2. Semi-supervised learning ([semi_supervised.md](semi_supervised.md), nb 09)

Accuracy on the hidden labels, mean of 10 random labeled subsets:

| labeled | cluster-then-label (k=2) | label spreading | self-training | labeled only |
|---|---|---|---|---|
| 2% | 0.904 | 0.895 | 0.909 | 0.912 |
| 20% | 0.904 | 0.947 | 0.968 | 0.965 |

Two K-Means clusters already line up with the diagnoses, so 7 labels are
enough to name them. That approach stays at about 90%, however many labels
are added. Once about 5% of the data is labeled, a linear model does better.

## 3. Labeled vs. unlabeled data, cluster quality ([labeled_vs_unlabeled.md](labeled_vs_unlabeled.md), nb 10)

- A random stratified labeled subset is representative: no feature differs
  significantly from the unlabeled rest.
- Best unsupervised partition: k-NN spectral clustering, ARI 0.761 and
  93.7% matched accuracy. K-Means reaches about 90.5%.
- Feature ablation: removing perimeter and area significantly hurts both
  algorithms, although they are nearly copies of radius. Concavity or concave
  points can be dropped without significant harm, and 5 PCA components match
  all 30 features.
- Internal metrics (Silhouette) rank partitions differently from the
  diagnoses do. The geometrically "best" clusters are not the clinically
  meaningful ones.

## 4. Features from synthetic data ([synthetic_features.md](synthetic_features.md), nb 11)

- Features learned **only** from synthetic data transfer to real test data:
  91–99% accuracy, with the same top features (Spearman ρ ≥ 0.97).
- A log-Gaussian generator reproduces the skew of the measurements and is much
  harder to tell from real data (random-forest AUC 0.65 vs 0.87). For linear
  feature learning, though, the plain Gaussian is just as useful, because PCA
  and LDA depend only on means and covariances.

## 5. Qualitative analysis ([qualitative_analysis.md](qualitative_analysis.md), nb 12)

- **What separates the classes:** nucleus size and boundary concavity
  (Cohen's d ≈ 2.1–2.7 for perimeter, radius, area and concave points). The
  `worst` block carries the most signal and the `se` block the least.
- **What clustering gets wrong:** 36 malignant samples that are mid-sized and
  only moderately concave, but have malignant-level texture. Texture is a
  weaker feature, so it has little pull on the clusters.

## 6–7. Classification and the neural network ([binary_classification.md](binary_classification.md), [neural_network.md](neural_network.md), nb 13–14)

All models reach a cross-validated ROC AUC of 0.99. A one-hidden-layer NumPy
network (8 units) is as good as logistic regression. Bigger networks are not
better on 455 training rows. Lowering the decision threshold, chosen on
training data, cuts missed cancers on the test split (SVM: 2 → 1).

## 8. Are the differences real? ([significance.md](significance.md), nb 15)

Repeated 10 × 5-fold CV with the Nadeau–Bengio correction: **none** of the 12
comparisons against logistic regression is significant (smallest corrected
p = 0.094). A plain t-test would wrongly call 9 of 12 significant. On the test
split, every McNemar p is 1.0.

## How the pieces connect

- **The same borderline tumours keep coming back.** Clustering places 36
  mid-sized malignant tumours with the benign group (nb 12). Two of the
  network's three missed cancers on the test split are among them, and
  logistic regression misses the confidently wrong ones too (nb 14). On the
  measured features, these tumours genuinely overlap with benign ones.
- **The data is close to linearly separable.** That is why two K-Means
  clusters already reach 90% (nb 09–10), why LDA's single learned direction
  transfers from synthetic to real data (nb 11), and why no non-linear model
  beats logistic regression (nb 15).
- **Recommendation:** logistic regression with a decision threshold chosen
  for high malignant recall. It performs as well as any model here, is the
  easiest to interpret, and its main weakness, the borderline tumours, is
  shared by every method tried.
