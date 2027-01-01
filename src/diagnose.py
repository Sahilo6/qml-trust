"""Mechanism diagnostics (Section 5.4): retrain seed-0 VQCs and inspect the readout head.

For each dataset and VQC variant, report |<Z>| magnitudes, the head-weight norm, the bias, the
spread of clean test logits, the logit noise added by 64 shots, and how depolarizing noise
(p=0.01) contracts the logits toward the bias. Writes results/diagnostics.json.
"""
import json
import os

import numpy as np
import torch

from data import DATASETS, load
from qmodels import VQC, _ZSIGN
from run_all import CONFIG

torch.set_num_threads(4)
out = {}
for ds in DATASETS:
    s = load(ds, 0)
    (Xtr, ytr), (Xte, yte) = s["train"], s["test"]
    for name, ent in (("vqc", True), ("vqc_noent", False)):
        m = VQC(entangle=ent, layers=CONFIG["vqc_layers"], epochs=CONFIG["vqc_epochs"], lr=CONFIG["vqc_lr"], seed=0).fit(Xtr, ytr)
        w = m.w.detach().numpy()
        b = float(m.b.detach())
        P0 = m.bitstring_probs(Xte, 0.0)
        z0 = P0 @ _ZSIGN
        l0 = m._head(z0)
        rng = np.random.default_rng(0)
        zs = (np.stack([rng.multinomial(64, p) for p in P0]) / 64) @ _ZSIGN
        ls = m._head(zs)
        P1 = m.bitstring_probs(Xte, 0.01)
        l1 = m._head(P1 @ _ZSIGN)
        out[f"{ds}|{name}"] = {
            "mean_abs_z": float(np.abs(z0).mean()),
            "w_norm": float(np.linalg.norm(w)),
            "bias": b,
            "clean_logit_sd": float(l0.std()),
            "shot64_logit_noise_sd": float((ls - l0).std()),
            "shot_noise_to_signal": float((ls - l0).std() / l0.std()),
            "depol_contraction": float(np.polyfit(l0 - b, l1 - b, 1)[0]),  # slope of (noisy - b) on (clean - b)
            "frac_pred1_clean": float((l0 > 0).mean()),
            "frac_pred1_depol": float((l1 > 0).mean()),
            "test_acc": float(((l0 > 0) == yte).mean()),
        }
        print(ds, name, {k: round(v, 3) for k, v in out[f"{ds}|{name}"].items()}, flush=True)
json.dump(out, open(os.path.join(os.path.dirname(__file__), "..", "results", "diagnostics.json"), "w"), indent=1)
