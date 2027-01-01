"""Run every (dataset, seed) job and write results/results.json.

All settings below were fixed before the full run (see CONFIG). Usage:
    python run_all.py            # full run, parallel
    python run_all.py --smoke    # 1 dataset, 1 seed, few epochs
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch
from joblib import Parallel, delayed

from conformal import (aps_scores, aps_sets, conformal_quantile, ece, fit_temperature, lac_scores, lac_sets,
                       reliability, set_metrics, softmax)
from cmodels import Classical
from data import DATASETS, load
from qmodels import VQC, QKernelSVM, n_params_vqc, _ZSIGN

CONFIG = {
    "seeds": [0, 1, 2, 3, 4],
    "alphas": [0.1, 0.05],
    "ece_bins": 15,
    "vqc_layers": 3,
    "vqc_epochs": 200,
    "vqc_lr": 0.05,
    "noise_p": [0.0, 0.001, 0.003, 0.01],
    "shots": [None, 1024, 256, 64],
    "models_quantum": ["vqc", "vqc_noent", "qkernel"],
    "models_classical": ["logreg", "mlp_matched", "mlp_default", "svm_rbf"],
}
OUT = os.path.join(os.path.dirname(__file__), "..", "results")


def probs2(logit, T=1.0):
    z = np.stack([np.zeros_like(logit), logit], axis=1)
    return softmax(z, T)


def calib_metrics(P, y):
    return {
        "acc": float((P.argmax(1) == y).mean()),
        "ece": ece(P, y, CONFIG["ece_bins"]),
        "nll": float(-np.mean(np.log(np.clip(P[np.arange(len(y)), y], 1e-12, None)))),
        "brier": float(np.mean((P[:, 1] - y) ** 2)),
        "mean_conf": float(P.max(1).mean()),
    }


def evaluate(l_ts, y_ts, l_cal, y_cal, l_te, y_te, rng):
    """Temperature-scale on ts, conformalize on cal, evaluate on test."""
    z = lambda l: np.stack([np.zeros_like(l), l], 1)
    T = fit_temperature(z(l_ts), y_ts)
    raw = calib_metrics(probs2(l_te), y_te)
    P_cal, P_te = probs2(l_cal, T), probs2(l_te, T)
    out = {"T": T, "raw": raw, "ts": calib_metrics(P_te, y_te), "cp": {}}
    for a in CONFIG["alphas"]:
        q = conformal_quantile(lac_scores(P_cal, y_cal), a)
        ml = set_metrics(lac_sets(P_te, q), y_te, P_te)
        qa = conformal_quantile(aps_scores(P_cal, y_cal, rng), a)
        ma = set_metrics(aps_sets(P_te, qa, rng), y_te, P_te)
        out["cp"][str(a)] = {"lac": ml, "aps": ma}
    return out


def run_job(ds, seed, smoke=False):
    torch.set_num_threads(1)
    t0 = time.time()
    s = load(ds, seed)
    (Xtr, ytr), (Xts, yts), (Xc, yc), (Xte, yte) = s["train"], s["ts"], s["cal"], s["test"]
    res = {"dataset": ds, "seed": seed, "n": {k: int(len(v[1])) for k, v in s.items()}, "models": {}}
    epochs = 10 if smoke else CONFIG["vqc_epochs"]
    rng = np.random.default_rng(seed)

    models = {}
    for k in CONFIG["models_classical"]:
        models[k] = Classical(k, seed).fit(Xtr, ytr)
    for k, ent in (("vqc", True), ("vqc_noent", False)):
        models[k] = VQC(entangle=ent, layers=CONFIG["vqc_layers"], epochs=epochs, lr=CONFIG["vqc_lr"], seed=seed).fit(Xtr, ytr)
    models["qkernel"] = QKernelSVM(seed).fit(Xtr, ytr)

    for k, m in models.items():
        l_ts, l_c, l_te = m.logits(Xts), m.logits(Xc), m.logits(Xte)
        r = evaluate(l_ts, yts, l_c, yc, l_te, yte, rng)
        r["train_acc"] = float(((m.logits(Xtr) > 0) == ytr).mean())
        r["reliability_raw"] = reliability(probs2(l_te), yte, CONFIG["ece_bins"])
        r["reliability_ts"] = reliability(probs2(l_te, r["T"]), yte, CONFIG["ece_bins"])
        if isinstance(m, VQC):
            r["n_params"] = n_params_vqc(CONFIG["vqc_layers"])
            r["loss_first_last"] = [m.loss_curve[0], m.loss_curve[-1]]
        elif isinstance(m, QKernelSVM):
            r["n_params"] = int(m.svc.n_support_.sum()) + 1
            r["bandwidth"] = m.bw
        else:
            r["n_params"] = int(m.n_params())
        res["models"][k] = {"clean": r}

    # ---- noise: shots x depolarizing p, for the two VQCs; shots only for the quantum kernel ----
    clean_l = {k: (models[k].logits(Xts), models[k].logits(Xc)) for k in CONFIG["models_quantum"]}
    noise_p = CONFIG["noise_p"][:2] if smoke else CONFIG["noise_p"]
    for k in ("vqc", "vqc_noent"):
        m = models[k]
        grid = {}
        for p in noise_p:
            Pb = {nm: m.bitstring_probs(X, p) for nm, X in (("ts", Xts), ("cal", Xc), ("test", Xte))}
            for shots in CONFIG["shots"]:
                r2 = np.random.default_rng([seed, int(p * 1e5), shots or 0, int(m.entangle)])
                lg = {}
                for nm, P in Pb.items():
                    if shots is None:
                        zz = P @ _ZSIGN
                    else:
                        zz = (np.stack([r2.multinomial(shots, pp) for pp in P]) / shots) @ _ZSIGN
                    lg[nm] = m._head(zz)
                key = f"p={p}|shots={shots}"
                grid[key] = {
                    # matched: temperature + conformal recalibrated under the same noise as test
                    "matched": evaluate(lg["ts"], yts, lg["cal"], yc, lg["test"], yte, r2),
                    # drift: calibrated on the clean simulator, deployed under noise
                    "drift": evaluate(clean_l[k][0], yts, clean_l[k][1], yc, lg["test"], yte, r2),
                }
        res["models"][k]["noise"] = grid
    grid = {}
    for shots in CONFIG["shots"]:
        r2 = np.random.default_rng([seed, shots or 0, 7])
        lg = {nm: models["qkernel"].logits(X, shots=shots, rng=r2) for nm, X in (("ts", Xts), ("cal", Xc), ("test", Xte))}
        grid[f"p=0.0|shots={shots}"] = {
            "matched": evaluate(lg["ts"], yts, lg["cal"], yc, lg["test"], yte, r2),
            "drift": evaluate(clean_l["qkernel"][0], yts, clean_l["qkernel"][1], yc, lg["test"], yte, r2),
        }
    res["models"]["qkernel"]["noise"] = grid
    res["seconds"] = time.time() - t0
    os.makedirs(os.path.join(OUT, "jobs"), exist_ok=True)
    with open(os.path.join(OUT, "jobs", f"{ds}_{seed}{'_smoke' if smoke else ''}.json"), "w") as f:
        json.dump(res, f)
    print(f"done {ds} seed={seed} in {res['seconds']:.0f}s", flush=True)
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--jobs", type=int, default=8)
    a = ap.parse_args()
    if a.smoke:
        r = run_job("hidden_manifold", 0, smoke=True)
        for k, v in r["models"].items():
            c = v["clean"]
            print(f"{k:12s} acc={c['raw']['acc']:.3f} ece_raw={c['raw']['ece']:.3f} ece_ts={c['ts']['ece']:.3f} "
                  f"cov90={c['cp']['0.1']['lac']['coverage']:.3f} size={c['cp']['0.1']['lac']['mean_size']:.2f}")
        sys.exit(0)
    jobs = [(d, s) for d in DATASETS for s in CONFIG["seeds"]]
    # heaviest (entangled noise sim on 1500-sample sets) first for better packing
    results = Parallel(n_jobs=a.jobs, verbose=0)(delayed(run_job)(d, s) for d, s in jobs)
    with open(os.path.join(OUT, "results.json"), "w") as f:
        json.dump({"config": CONFIG, "jobs": results}, f)
    print("wrote results/results.json")
