"""The paper's calibrate-then-drift question, on a physical (polarization-optics) single-qubit testbed.

    python bench_experiment.py --sim                       # dry run on the simulated bench (no parts needed)
    python bench_experiment.py --port /dev/tty.usbmodem1101 --phase day0
    python bench_experiment.py --port /dev/tty.usbmodem1101 --phase day1   # hours or days later

Protocol
  1. identify(): measure the bench and fit every plate's retardance, servo offset and the analyzer offset.
  2. Train the single-qubit re-uploading classifier IN SOFTWARE on the identified model (no bench time).
  3. day0: run the ts / cal / test inputs on the bench -> logits.
  4. day1: run the same inputs again after the bench has drifted (temperature, mount creep, laser warm-up).
  Policies, conformal at alpha = 0.1 (LAC), temperature scaling on ts, exactly as in the paper:
     model->day0   calibrated on the identified software model, deployed on the bench
     day0->day0    calibrated and deployed on the same bench session
     day0->day1    calibrated on day 0, deployed on day 1 (the drift case)
     day1->day1    recalibrated on day 1
Data: two interleaved half-moons (2 features), 600 points, splits 40/10/20/30 as in the paper.
Classical light, not a quantum computer: see bench_model.py docstring.
"""
import argparse
import json
import os
import sys

import numpy as np
from sklearn.datasets import make_moons
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))
from conformal import conformal_quantile, fit_temperature, lac_scores, lac_sets, set_metrics, softmax  # noqa

from bench_model import BenchClassifier, SimBench, identify  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
LAYERS, ALPHA = 2, 0.1


def data(seed=0, n=600, noise=0.15):
    X, y = make_moons(n, noise=noise, random_state=seed)
    X = StandardScaler().fit_transform(X)
    idx = np.random.default_rng(seed).permutation(n)
    cut = np.cumsum([int(0.4 * n), int(0.1 * n), int(0.2 * n)])
    sp = np.split(idx, cut)
    return {k: (X[i], y[i]) for k, i in zip(("train", "ts", "cal", "test"), sp)}


def evaluate(l_cal_src, l_dep, y):
    z = lambda l: np.stack([np.zeros_like(l), l], 1)
    T = fit_temperature(z(l_cal_src["ts"]), y["ts"])
    Pc, Pt = softmax(z(l_cal_src["cal"]), T), softmax(z(l_dep["test"]), T)
    q = conformal_quantile(lac_scores(Pc, y["cal"]), ALPHA)
    m = set_metrics(lac_sets(Pt, q), y["test"], Pt)
    m["acc"] = float((Pt.argmax(1) == y["test"]).mean())
    return {k: float(v) for k, v in m.items() if np.isscalar(v)}


def bench_logits(bench, clf, off, S):
    return {k: clf.logit_from_p0(bench.measure_p0(clf.angles(S[k][0]) - off)) for k in ("ts", "cal", "test")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim", action="store_true")
    ap.add_argument("--port")
    ap.add_argument("--phase", choices=["day0", "day1"], default="day0")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--noise", type=float, default=0.15, help="half-moons noise (harder task when larger)")
    a = ap.parse_args()
    P = LAYERS * 3
    S = data(a.seed, noise=a.noise)
    y = {k: S[k][1] for k in ("ts", "cal", "test")}
    state_f = os.path.join(HERE, "runs", f"state_seed{a.seed}.json")
    os.makedirs(os.path.dirname(state_f), exist_ok=True)

    if a.sim:
        # 550 nm retarder film used with a 650 nm laser, two plates mounted fast-axis-flipped
        G_true = np.array([0.42, 0.85, -0.42, 0.42, -0.85, 0.42]) * np.pi
        bench = SimBench(P, G_true, servo_sd_deg=1.0, det_rel_sd=0.01, seed=a.seed)
    else:
        from bench_io import SerialBench
        bench = SerialBench(a.port, n_plates=P)

    if a.sim or a.phase == "day0":
        G, off, an, rms = identify(bench.measure_p0, P)
        print(f"identified: |G|/pi = {np.round(np.abs(G) / np.pi, 3)}, fit rms {rms:.4f}")
        clf = BenchClassifier(2, LAYERS, G=G, analyzer=an, seed=a.seed).fit(*S["train"])
        import torch
        from bench_model import p0_torch
        soft = {}
        for k in ("ts", "cal", "test"):
            with torch.no_grad():
                soft[k] = clf.logit_from_p0(p0_torch(clf.angles(S[k][0]), G, an).numpy())
        day0 = bench_logits(bench, clf, off, S)
        if not a.sim:
            json.dump({"G": G.tolist(), "off": off.tolist(), "an": an, "A": clf.A.detach().tolist(),
                       "B": clf.B.detach().tolist(), "w": float(clf.w), "c": float(clf.c),
                       "soft": {k: v.tolist() for k, v in soft.items()},
                       "day0": {k: v.tolist() for k, v in day0.items()}}, open(state_f, "w"))
            print("saved", state_f, "- run --phase day1 later on the same bench without moving it")
            return
    if a.sim:
        bench.drift(dG_frac=0.04, doff_deg=2.0)  # e.g. a few degrees C of warming plus mount creep
    else:
        import torch
        st = json.load(open(state_f))
        clf = BenchClassifier(2, LAYERS, G=np.array(st["G"]), analyzer=st["an"], seed=a.seed)
        clf.A = torch.tensor(st["A"], dtype=torch.float64); clf.B = torch.tensor(st["B"], dtype=torch.float64)
        clf.w = torch.tensor([st["w"]], dtype=torch.float64); clf.c = torch.tensor([st["c"]], dtype=torch.float64)
        off = np.array(st["off"])
        soft = {k: np.array(v) for k, v in st["soft"].items()}
        day0 = {k: np.array(v) for k, v in st["day0"].items()}
    day1 = bench_logits(bench, clf, off, S)

    res = {"model->day0": evaluate(soft, day0, y), "day0->day0": evaluate(day0, day0, y),
           "day0->day1": evaluate(day0, day1, y), "day1->day1": evaluate(day1, day1, y),
           "model->model": evaluate(soft, soft, y)}
    print(f"{'policy':14s} {'acc':>6s} {'cov@90':>7s} {'size':>6s}")
    for k, v in res.items():
        print(f"{k:14s} {v['acc']:6.3f} {v['coverage']:7.3f} {v['mean_size']:6.2f}")
    out = os.path.join(HERE, "runs", f"result_{'sim' if a.sim else 'bench'}_seed{a.seed}.json")
    json.dump(res, open(out, "w"), indent=1)
    print("wrote", out)


if __name__ == "__main__":
    main()
