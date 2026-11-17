# Decision tree (pure Python)

CART-style binary classification tree on plain lists: pick best `(feature, threshold)` by impurity gain → recurse until depth / sample limits → predict by majority leaf class.

```text
X (n_samples, n_features), y ∈ {0…C−1}
  → impurity (gini | entropy)
  → split: x_j ≤ t  |  x_j > t
  → gain = I(parent) − weighted I(children)
  → leaf → majority class
```

No NumPy / scikit-learn in `src/` — only the Python standard library (plus matplotlib for plots).

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
make install
```

## Generate data

```bash
make data
# or: python3 src/main.py data --force
```

Writes `dataset/classification.csv` + `dataset/meta.csv` (2D Gaussian blobs, 3 classes).

## Run decision tree

```bash
make run
make run MAX_DEPTH=4 CRITERION=entropy SEED=0
# or: python3 src/main.py run --max-depth 4 --criterion entropy
```

Writes:

- `output/decision_boundary.png` — scatter + colored regions
- `output/tree.png` — tree structure
- `output/confusion.png` — test-set confusion matrix
- `output/feature_importance.png` — normalized importances
- `output/result.json` — predictions, rules, history
- `output/metrics.json` — summary stats

## Clean

```bash
make clean
```

## Layout

| Path | Description |
|------|-------------|
| `src/decision_tree.py` | `DecisionTreeClassifier` fit / predict on Python lists |
| `src/dataset.py` | Gaussian blob generation + CSV load/save |
| `src/visualize.py` | boundary / tree / confusion / importance plots |
| `src/main.py` | `data` / `run` CLI |
| `src/config.py` | default paths and hyperparameters |
| `dataset/` | `classification.csv`, `meta.csv` |
| `output/` | plots and metrics |
