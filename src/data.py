"""Datasets: three qml-benchmarks generators (Bowles et al. 2024, vendored, Apache-2.0) and two MedMNIST tasks.

Every dataset is binary with 8 features. Each seed gives a fresh stratified split into
train / ts (temperature fit) / cal (conformal) / test. Scalers and PCA are fit on train only.
"""
import os
import numpy as np
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from qmlb_data.linearly_separable import generate_linearly_separable
from qmlb_data.hidden_manifold import generate_hidden_manifold_model
from qmlb_data.two_curves import generate_two_curves

N_FEATURES = 8
N_SYNTH = 1500  # Bowles et al. use 300; we need room for separate ts/cal/test splits
FRACTIONS = {"train": 0.40, "ts": 0.10, "cal": 0.20, "test": 0.30}
DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")

DATASETS = ["linearly_separable", "hidden_manifold", "two_curves", "pneumoniamnist", "breastmnist"]
PRETTY = {"linearly_separable": "Lin. separable", "hidden_manifold": "Hidden manifold",
          "two_curves": "Two curves", "pneumoniamnist": "PneumoniaMNIST", "breastmnist": "BreastMNIST"}


def _raw(name, seed):
    """Return raw (X, y) with y in {0,1}. Synthetic data is regenerated per seed (generators use np.random)."""
    if name in ("linearly_separable", "hidden_manifold", "two_curves"):
        np.random.seed(seed)
        if name == "linearly_separable":
            # parameters as in qml-benchmarks paper/benchmarks/generate_linearly_separable.py
            X, y = generate_linearly_separable(N_SYNTH, N_FEATURES, margin=0.02 * N_FEATURES)
        elif name == "hidden_manifold":
            X, y = generate_hidden_manifold_model(N_SYNTH, N_FEATURES, manifold_dimension=6)
        else:
            X, y = generate_two_curves(N_SYNTH, N_FEATURES, degree=5, offset=0.1, noise=0.01)
        X, y = np.asarray(X, float), np.asarray(y)
        return X, (y > 0).astype(int)
    d = np.load(os.path.join(DATA_DIR, f"{name}.npz"))
    X = np.concatenate([d[f"{s}_images"] for s in ("train", "val", "test")]).reshape(-1, 28 * 28) / 255.0
    y = np.concatenate([d[f"{s}_labels"] for s in ("train", "val", "test")]).ravel().astype(int)
    if len(y) > N_SYNTH:  # PneumoniaMNIST: stratified subsample to the same size as the synthetic sets
        idx, _ = train_test_split(np.arange(len(y)), train_size=N_SYNTH, stratify=y, random_state=seed)
        X, y = X[idx], y[idx]
    return X, y


def load(name, seed):
    """Return dict split -> (X, y) with standardized 8-d features."""
    X, y = _raw(name, seed)
    idx = np.arange(len(y))
    rest = 1.0 - FRACTIONS["train"]
    tr, other = train_test_split(idx, train_size=FRACTIONS["train"], stratify=y, random_state=seed)
    ts, other = train_test_split(other, train_size=FRACTIONS["ts"] / rest, stratify=y[other], random_state=seed)
    cal, te = train_test_split(other, train_size=FRACTIONS["cal"] / (FRACTIONS["cal"] + FRACTIONS["test"]),
                               stratify=y[other], random_state=seed)
    Xtr = X[tr]
    steps = []
    if X.shape[1] > N_FEATURES:
        pca = PCA(n_components=N_FEATURES, random_state=seed).fit(Xtr)
        steps.append(pca.transform)
    Z = X
    for f in steps:
        Z = f(Z)
    sc = StandardScaler().fit(Z[tr])
    Z = sc.transform(Z)
    return {k: (Z[v], y[v]) for k, v in (("train", tr), ("ts", ts), ("cal", cal), ("test", te))}


if __name__ == "__main__":
    for n in DATASETS:
        s = load(n, 0)
        print(n, {k: (v[0].shape[0], round(float(v[1].mean()), 3)) for k, v in s.items()})
