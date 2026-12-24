# Qualitative analysis

Code: `src/ml_project/qualitative.py`. Walkthrough:
[12_qualitative_analysis.ipynb](../notebooks/12_qualitative_analysis.ipynb).
Figures are written to `results/qualitative/`.

## Functions

| Function | Purpose |
|---|---|
| `cohens_d(X, y)` | per-feature effect size, (malignant mean − benign mean) / pooled SD |
| `group_means(X, groups)` | mean feature profile per class or cluster |
| `majority_mapping(y, clusters)` | cluster → majority class |
| `disagreements(y, clusters)` | 0 = agrees, 1 = malignant in a benign cluster, 2 = benign in a malignant cluster |
| `plot_groups`, `plot_profile_heatmap`, `plot_effect_sizes` | 2-D scatter with disagreements ringed, profile heatmap, effect-size bars |

## Findings

**Cluster shape.** Benign samples form a compact group. Malignant samples
spread out in a long tail along PC 1 (44% of the variance). K-Means (54
disagreements) cuts with a straight boundary and pushes it into the
spread-out malignant group. Spectral clustering (36
disagreements) links nearest neighbours, so its boundary can bend around the
benign group. In t-SNE, the disagreements sit where the classes touch: they
are borderline cases, not outliers.

**Feature patterns.** Each cluster's mean profile closely follows the class it
mostly holds (profile correlation 0.94 for K-Means, 0.98 for spectral
clustering). The clusters therefore really are a "benign-like" and a
"malignant-like" group.

**Class differences (Cohen's d).**

- Largest (d ≈ 2.1–2.7): `worst`/`mean` concave points, perimeter, radius and
  area. Malignant nuclei are larger, with more and deeper indentations.
- Mean |d| per block: `worst` 1.71, `mean` 1.51, `se` 0.66. The most abnormal
  cells carry the most signal.
- Moderate (d ≈ 0.7–1.1): texture, smoothness and symmetry in the `mean`/`worst` blocks.
- Near zero: `mean_fractal_dimension` and the `se` texture, smoothness,
  symmetry and fractal-dimension features.

**What clustering gets wrong (K-Means).**

- 36 malignant samples placed with benign: their size and concavity lie
  midway between the classes, but their texture is at malignant level. Texture
  is a weaker feature, so it has little pull on the clusters.
- 18 benign samples placed with malignant: these are normal-sized (mean area
  ≈ benign average), but their boundaries are malignant-like (high
  `worst_concave_points`).

Missed malignant samples are the clinically important error. This is why the
supervised models (notebooks 13–14) are judged on malignant recall.
