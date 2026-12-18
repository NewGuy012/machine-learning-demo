<div align="center">

# machine-learning-notebook

**Interactive ML labs built with [Marimo](https://marimo.io/), [scikit-learn](https://scikit-learn.org/), [Plotly](https://plotly.com/python/), and [uv](https://docs.astral.sh/uv/).**

Explore decision boundaries, dimensionality reduction, validation pitfalls, and leak-free pipelines with live sliders—locally or in your browser with zero setup.

[![Live WASM Demo](https://img.shields.io/badge/Live_Demo-GitHub_Pages-2563EB?style=for-the-badge&logo=webassembly&logoColor=white)](https://newguy012.github.io/machine-learning-notebook/)
[![Python 3.15+](https://img.shields.io/badge/Python-3.15+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![uv](https://img.shields.io/badge/uv-managed-DE5FE9?style=for-the-badge&logo=uv&logoColor=white)](https://docs.astral.sh/uv/)
[![Marimo](https://img.shields.io/badge/Marimo-reactive_notebooks-16A34A?style=for-the-badge)](https://marimo.io/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.10+-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![License](https://img.shields.io/badge/License-BSD_3--Clause-64748B?style=for-the-badge)](LICENSE)

[Launch Browser Labs](https://newguy012.github.io/machine-learning-notebook/) · [Notebooks](#notebooks) · [Quick Start](#quick-start) · [Architecture](docs/architecture.md)

</div>

---

## Previews

| Supervised Boundaries | Clustering Comparison |
| :---: | :---: |
| ![Supervised Decision Boundaries](assets/01_decision_boundaries.png) | ![Clustering Comparison](assets/02_clustering_comparison.png) |
| **Imbalanced Metrics & Confusion Matrix** | **Pipeline GridSearchCV Surface** |
| ![Imbalanced Metrics and Confusion Matrix](assets/03_evaluation_curves.png) | ![Pipeline GridSearch Heatmap](assets/04_gridsearch_heatmap.png) |

---

## Notebooks

All labs are deterministic, pure-Python [Marimo](https://marimo.io/) notebooks—moving any slider reactively updates charts and metrics with no hidden cell state.

| Notebook | Focus | Datasets | Browser |
| :--- | :--- | :--- | :--- |
| [01 · Supervised Learning](notebooks/01_supervised_learning.py) | k-NN, SVM scaling, Trees/Forests/GBDT, 8-model showdown, Ridge/Lasso | Iris, Breast Cancer, Moons, Circles, XOR, Blobs | [Open](https://newguy012.github.io/machine-learning-notebook/01_supervised_learning/) |
| [02 · Unsupervised Learning](notebooks/02_unsupervised_learning.py) | Scaled vs. unscaled PCA, NMF parts, t-SNE, k-Means, Agglomerative, DBSCAN | Breast Cancer, Digits, Moons, Circles, Blobs | [Open](https://newguy012.github.io/machine-learning-notebook/02_unsupervised_learning/) |
| [03 · Model Evaluation](notebooks/03_model_evaluation.py) | `KFold` vs. `StratifiedKFold`, learning/validation curves, `GridSearchCV`, ROC/PR thresholds | Iris, Breast Cancer, Digits (`== 9`) | [Open](https://newguy012.github.io/machine-learning-notebook/03_model_evaluation/) |
| [04 · Building Pipelines](notebooks/04_building_pipelines.py) | `Pipeline` builder, data leakage simulator, multi-model `GridSearchCV`, `ColumnTransformer` | Breast Cancer, High-Dim Noise, Synthetic Tabular | [Open](https://newguy012.github.io/machine-learning-notebook/04_building_pipelines/) |

---

## Quick Start

Requires [`uv`](https://docs.astral.sh/uv/getting-started/installation/), which provisions Python `3.15` and locked dependencies automatically.

```bash
git clone https://github.com/NewGuy012/machine-learning-notebook.git
cd machine-learning-notebook
uv sync
```

Run notebooks locally:

```bash
uv run marimo edit notebooks/                                       # Edit code & interactive plots
uv run marimo run --no-sandbox notebooks/01_supervised_learning.py  # Clean interactive app mode
uvx marimo edit --sandbox notebooks/01_supervised_learning.py       # Standalone via inline PEP 723 deps
```

---

## Architecture & Development

See [`docs/architecture.md`](docs/architecture.md) for the system diagram, repository layout, WASM site builder, CI/CD workflow, and developer check commands.

---

## Credits & License

- **Inspiration:** Adapted and expanded from [*Introduction to Machine Learning with Python*](https://www.oreilly.com/library/view/introduction-to-machine/9781449369880/) by Andreas C. Müller and Sarah Guido.
- **License:** [BSD 3-Clause](LICENSE).
