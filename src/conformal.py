"""Calibration and split conformal prediction utilities.

All functions take probability matrices P of shape (n, K) and integer labels y of shape (n,).
"""
import numpy as np


def softmax(logits, T=1.0):
    z = logits / T
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def nll(logits, y, T=1.0):
    P = softmax(logits, T)
    return -np.mean(np.log(np.clip(P[np.arange(len(y)), y], 1e-12, None)))


def fit_temperature(logits, y):
    """Temperature scaling (Guo et al., 2017): 1-D search for T minimising NLL on a held-out set."""
    grid = np.exp(np.linspace(np.log(0.05), np.log(20.0), 400))
    losses = [nll(logits, y, T) for T in grid]
    T0 = grid[int(np.argmin(losses))]
    # refine around the best grid point
    fine = np.linspace(T0 * 0.9, T0 * 1.1, 200)
    return float(fine[int(np.argmin([nll(logits, y, T) for T in fine]))])


def ece(P, y, n_bins=15):
    """Top-label expected calibration error with equal-width confidence bins."""
    conf = P.max(axis=1)
    pred = P.argmax(axis=1)
    correct = (pred == y).astype(float)
    edges = np.linspace(0, 1, n_bins + 1)
    total = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            total += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(total)


def reliability(P, y, n_bins=15):
    conf = P.max(axis=1)
    correct = (P.argmax(axis=1) == y).astype(float)
    edges = np.linspace(0, 1, n_bins + 1)
    rows = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            rows.append((float((lo + hi) / 2), float(conf[m].mean()), float(correct[m].mean()), int(m.sum())))
    return rows


def conformal_quantile(scores, alpha):
    """Finite-sample corrected (1-alpha) quantile. Returns +inf when n is too small."""
    n = len(scores)
    if n == 0:
        return np.inf
    level = np.ceil((n + 1) * (1 - alpha)) / n
    if level > 1:
        return np.inf
    return float(np.quantile(scores, level, method="higher"))


# ---------- LAC (least ambiguous set-valued classifier, Sadinle et al. 2019) ----------

def lac_scores(P, y):
    return 1.0 - P[np.arange(len(y)), y]


def lac_sets(P, qhat):
    return (1.0 - P) <= qhat


def mondrian_lac_sets(P_cal, y_cal, P_test, alpha, K):
    """Class-conditional (Mondrian) LAC: one threshold per class."""
    s = lac_scores(P_cal, y_cal)
    q = np.array([conformal_quantile(s[y_cal == k], alpha) for k in range(K)])
    return (1.0 - P_test) <= q[None, :], q


# ---------- APS (adaptive prediction sets, Romano et al. 2020), randomised ----------

def aps_scores(P, y, rng):
    order = np.argsort(-P, axis=1)
    Ps = np.take_along_axis(P, order, axis=1)
    cum = np.cumsum(Ps, axis=1)
    rank = np.argmax(order == y[:, None], axis=1)
    u = rng.random(len(y))
    return cum[np.arange(len(y)), rank] - u * Ps[np.arange(len(y)), rank]


def aps_sets(P, qhat, rng):
    n, K = P.shape
    order = np.argsort(-P, axis=1)
    Ps = np.take_along_axis(P, order, axis=1)
    cum = np.cumsum(Ps, axis=1)
    u = rng.random((n, 1))
    # include class at sorted position j if (cum_j - u * p_j) <= qhat
    include_sorted = (cum - u * Ps) <= qhat
    sets = np.zeros((n, K), dtype=bool)
    np.put_along_axis(sets, order, include_sorted, axis=1)
    return sets


# ---------- metrics on prediction sets ----------

def set_metrics(sets, y, P):
    n, K = sets.shape
    size = sets.sum(axis=1)
    covered = sets[np.arange(n), y]
    single = size == 1
    pred = P.argmax(axis=1)
    per_class = []
    for k in range(K):
        m = y == k
        per_class.append(float(covered[m].mean()) if m.any() else float("nan"))
    pc = np.array(per_class)
    return {
        "coverage": float(covered.mean()),
        "mean_size": float(size.mean()),
        "singleton_rate": float(single.mean()),
        "empty_rate": float((size == 0).mean()),
        "referral_rate": float(1 - single.mean()),
        "singleton_acc": float((pred[single] == y[single]).mean()) if single.any() else float("nan"),
        "per_class_coverage": per_class,
        "worst_class_coverage": float(np.nanmin(pc)),
    }
