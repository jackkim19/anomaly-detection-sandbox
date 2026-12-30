# anomaly-detection-sandbox
This repository is my sandbox to study different methodologies to undergo anomaly detections.

## Setup

Needs Python 3.14 and [Poetry](https://python-poetry.org) 2.x
(`brew install python@3.14 pipx && pipx install poetry`).

```bash
poetry env use /opt/homebrew/bin/python3.14
poetry install                 # core + notebook + dev tools
poetry install --with deep     # add PyTorch for deep learning detectors
poetry run python -m ipykernel install --user --name anomaly-study-sandbox-v1 \
    --display-name "Python (anomaly-study-sandbox-v1)"
```

In VS Code or Jupyter, choose the **Python (anomaly-study-sandbox-v1)** kernel for notebooks.
`poetry.lock` pins every package; commit it with any change to `pyproject.toml`.

Data is downloaded on first use and is never committed (`data/` and `*.csv` are gitignored).

### Packages

| Package | Used for |
|---|---|
| numpy, pandas, scipy | data handling, z-scores, extreme value fits, convex hulls |
| scikit-learn | PCA, one-class SVM, kNN, LOF, k-means, isolation forest, AdaBoost, metrics |
| pyod (with `combo`) | ABOD, feature bagging, and other detectors behind one API |
| statsmodels | regression, ARIMA and AR models, seasonal decomposition |
| stumpy | matrix profile (time series discords) |
| imbalanced-learn | over- and undersampling for supervised detection |
| matplotlib, seaborn | plots |
| kagglehub | dataset downloads |
| torch (`deep` group) | autoencoders, LSTM models, pyod's deep detectors |

Every package is at its latest release except:
- **numpy 2.5.5, not 2.6.0.** numba 0.68.1, which pyod and stumpy need, requires
  `numpy<2.6`. Lift the cap in `pyproject.toml` when numba supports 2.6.
- **mpmath and networkx**, held back by torch's own dependencies.

`numba>=0.68.1` is listed even though nothing imports it directly. Without that
floor, a NumPy bound numba can't meet makes Poetry fall back to an old numba beta
that installs but breaks at runtime.

### Course code on current libraries

The course notebooks were written in 2019 for Python 3.6. These calls no longer
work and need the replacement:

| Lesson | Old call | Use instead |
|---|---|---|
| 2 | `df.append(other)` | `pd.concat([df, other])` |
| 6 | `sampler.fit_sample(X, y)` | `sampler.fit_resample(X, y)` |
| 6 | `mlxtend.plotting.plot_decision_regions` | `sklearn.inspection.DecisionBoundaryDisplay` |
| 7 | `from statsmodels.tsa.arima_model import ARIMA` | `from statsmodels.tsa.arima.model import ARIMA` |
| 7 | `sns.distplot(...)` | `sns.histplot(..., kde=True)` |
| 8 | `IsolationForest(behaviour="new", ...)` | drop `behaviour` |

## Layout

```
src/helper/        shared code, imported as `helper`
  nab.py           NAB loader: Kaggle data + official labels
exploration/
  nab/NAB_EDA.ipynb
```

## Datasets

### NAB (Numenta Anomaly Benchmark)

58 univariate time series in 7 categories, from the Kaggle mirror
[`boltzmannbrain/nab`](https://www.kaggle.com/datasets/boltzmannbrain/nab).

```python
from helper import nab

nab.list_series()                                    # catalog of all 58 series
nab.load_series("realKnownCause/nyc_taxi")           # one series, with label columns
nab.load_category("realKnownCause", dedupe="first")  # a category, one long frame
```

- **Labels** are not on Kaggle. They are fetched from
  [numenta/NAB](https://github.com/numenta/NAB) (pinned commit) into `data/nab/labels/`.
- **Raw rows** are returned by default, as NAB scores them. Several files repeat
  timestamps at daylight saving changes, and `machine_temperature_system_failure`
  repeats one hour. `dedupe="first"` or `"mean"` gives one sorted row per timestamp.
- **realTraffic** series are irregularly sampled; resample them before lag-based methods.

## Note on iCloud

This folder is in iCloud-synced Documents. A virtual environment inside it had its
files flagged hidden, and Python skips hidden `.pth` files, which breaks editable
installs. Poetry keeps the environment in `~/Library/Caches/pypoetry/virtualenvs/`,
outside iCloud, so don't set `virtualenvs.in-project = true`.
