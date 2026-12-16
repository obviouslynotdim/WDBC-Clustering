# WDBC-Clustering

Machine learning project code: data preparation, feature extraction, clustering and evaluation. It was derived from the classical parts of [QCluster-Lab](https://github.com/Zorng/QCluster-Lab).

## What is here

| Stage | Module | Notebook |
|---|---|---|
| Load the WDBC dataset | `data.py` | `01_data_preparation` |
| Scale features | `preprocessing.py` | `02_preprocessing` |
| PCA | `pca.py` | `03_classical_pca` |
| Similarity graphs | `graphs.py` | `04_similarity_graphs` |
| K-Means | `kmeans.py` | `05_kmeans_baseline` |
| Spectral clustering | `spectral.py` | `06_spectral_clustering` |
| Silhouette and ARI | `evaluation.py` | `07_clustering_evaluation` |
| Benign / malignant classes | `classes.py` | `08_class_definition` |
| Semi-supervised learning | `semi_supervised.py` | `09_semi_supervised` |
| Labeled vs. unlabeled data, cluster evaluation | `comparison.py` | `10_labeled_vs_unlabeled` |
| Features learned from synthetic data | `synthetic.py` | `11_synthetic_features` |
| Qualitative analysis | `qualitative.py` | `12_qualitative_analysis` |
| Binary classification | `classification.py` | `13_binary_classification` |
| Classification neural network | `neural_network.py` | `14_neural_network` |
| Significance of model differences | `significance.py` | `15_significance` |

For the findings across all tasks on one page, see the [results summary](docs/results_summary.md).

Shared containers and checks are in `interfaces.py`; small synthetic examples are in `fixtures.py`. All modules are in `src/ml_project/`.

## Setup

Requires Python 3.10 or newer and internet access for the first setup (macOS and Linux):

```sh
./scripts/setup.sh
```

This creates `.venv`, installs the package, and downloads and verifies the WDBC dataset if it is missing. See the [data guide](data/README.md).

```sh
.venv/bin/jupyter lab                                # notebooks; select the .venv kernel
.venv/bin/python -m unittest discover -s tests -v    # tests
```

## Layout

- `src/ml_project/`: reusable code
- `notebooks/`: walkthroughs, numbered in pipeline order
- `configs/`: settings used by the notebooks and tests
- `data/`: dataset documentation; `data/raw/` is not tracked
- `results/`: generated output, not tracked
- `docs/`: method notes
- `tests/`: unit tests
