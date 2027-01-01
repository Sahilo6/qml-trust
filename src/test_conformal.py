"""Sanity check: on synthetic exchangeable data, split conformal must hit 1-alpha coverage."""
import numpy as np
from conformal import (softmax, lac_scores, lac_sets, aps_scores, aps_sets, conformal_quantile,
                       mondrian_lac_sets, set_metrics, fit_temperature)

rng = np.random.default_rng(0)
K, n = 6, 60000
y = rng.integers(0, K, n)
logits = rng.normal(0, 1, (n, K))
logits[np.arange(n), y] += 2.0
logits *= 2.5  # make it overconfident
T = fit_temperature(logits[:5000], y[:5000])
P = softmax(logits, T)
cal, test = slice(5000, 10000), slice(10000, n)
ok = True
for alpha in (0.1, 0.05):
    q = conformal_quantile(lac_scores(P[cal], y[cal]), alpha)
    m = set_metrics(lac_sets(P[test], q), y[test], P[test])
    qa = conformal_quantile(aps_scores(P[cal], y[cal], rng), alpha)
    ma = set_metrics(aps_sets(P[test], qa, rng), y[test], P[test])
    sm, _ = mondrian_lac_sets(P[cal], y[cal], P[test], alpha, K)
    mm = set_metrics(sm, y[test], P[test])
    for name, mt in (("LAC", m), ("APS", ma), ("Mondrian", mm)):
        good = abs(mt["coverage"] - (1 - alpha)) < 0.015
        ok &= good
        print(f"alpha={alpha} {name:9s} cov={mt['coverage']:.4f} size={mt['mean_size']:.2f} {'OK' if good else 'FAIL'}")
print("fitted T =", round(T, 3), "(expect > 1 for overconfident logits)")
assert ok and T > 1
print("ALL CHECKS PASSED")
