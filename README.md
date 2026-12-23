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

## Streamlit application

The local application is a guided experiment pipeline. Choose a learning task
(clustering, semi-supervised learning or binary classification), select features,
scaling, PCA, models and evaluation metrics, review the configuration, then run
the experiment. Compare completed models, inspect plots and predictions, and
download evaluation results. Results are calculated from the verified dataset
using the existing project modules. The application is a research demonstration.

On Windows (PowerShell), run these commands from the project folder:

```powershell
python -m venv .venv                            # first setup only
.venv\Scripts\python.exe -m pip install -e ".[app]"
.venv\Scripts\python.exe scripts\setup_data.py
.venv\Scripts\python.exe -m streamlit run app.py
```

On macOS or Linux, after running `./scripts/setup.sh`:

```sh
.venv/bin/python -m pip install -e ".[app]"
.venv/bin/python -m streamlit run app.py
```

Open the local URL printed by Streamlit (normally `http://localhost:8501`).
Use Continue and Back to move through the pipeline, or revisit earlier steps
using the navigation at the top of the page. Models are fitted only after selecting Run experiment.
Evaluation always reports overall accuracy and recall for both diagnoses, with
optional task-specific metrics and per-class correct and incorrect sample counts.
Clustering matches cluster numbers to diagnoses only for evaluation.
Classification defaults to the same stratified 80/20 split as notebooks 13–15;
scaling, PCA and threshold selection are fitted using training data only. The
learning curve is computed on the training split when requested.

### Deploy on Streamlit Community Cloud

Select this repository, the branch containing the application, and `app.py`
as the entrypoint. `requirements.txt` installs the project and its application
dependencies in the cloud environment. On a fresh checkout, the application
downloads the public WDBC dataset using the existing checksum-verified setup
script before displaying the experiment pipeline. An internet connection is
required for this initial download.

## Layout

- `app.py`: local Streamlit application
- `src/ml_project/`: reusable code
- `notebooks/`: walkthroughs, numbered in pipeline order
- `configs/`: settings used by the notebooks and tests
- `data/`: dataset documentation; `data/raw/` is not tracked
- `results/`: generated output, not tracked
- `docs/`: method notes
- `tests/`: unit tests
