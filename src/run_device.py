"""Device-noise experiment: the trained VQCs executed through Qiskit on IBM device noise models.

Each fake backend carries a calibration snapshot of a real IBM chip: per-qubit readout error, T1/T2,
per-gate error rates, native gate set and coupling map (so the 8-qubit CNOT ring is routed with SWAPs,
as it would be on the chip). Execution is shot-based (1024 shots), through the same SamplerV2 call that
runs on real hardware (see backends.py and hardware/README.md).

Policies (conformal at alpha = 0.1 and 0.05, temperature scaling on the ts split, as in run_all.py):
  exact->D     calibrated on the exact simulator, deployed on device D          (no recalibration)
  D->D         calibrated and deployed on device D                               (recalibrated)
  D1->D2       calibrated on device D1, deployed on another chip D2 of the same family (device change)

Scope, fixed before running (simulation of the routed entangled circuit costs ~1.6 s per input):
  vqc_noent: every dataset x seed, devices FakeFez (full) and FakeMarrakesh (full)
  vqc      : every dataset, seed 0 only, FakeFez (full)

Usage: python run_device.py [--only vqc_noent|vqc]
"""
import argparse
import json
import os
import time

import numpy as np
import torch
from joblib import Parallel, delayed

import backends
from data import DATASETS, load
from qmodels import VQC
from run_all import CONFIG, OUT, evaluate

DEV_MAIN, DEV_OTHER = "FakeFez", "FakeMarrakesh"
SHOTS = 1024
PLAN = {"vqc_noent": {"seeds": CONFIG["seeds"], "devices": [DEV_MAIN, DEV_OTHER], "entangle": False},
        "vqc": {"seeds": [0], "devices": [DEV_MAIN], "entangle": True}}


def run(ds, seed, model_key, threads):
    torch.set_num_threads(1)
    t0 = time.time()
    spec = PLAN[model_key]
    s = load(ds, seed)
    (Xtr, ytr), (Xts, yts), (Xc, yc), (Xte, yte) = s["train"], s["ts"], s["cal"], s["test"]
    m = VQC(entangle=spec["entangle"], layers=CONFIG["vqc_layers"], epochs=CONFIG["vqc_epochs"],
            lr=CONFIG["vqc_lr"], seed=seed).fit(Xtr, ytr)
    exact = {"ts": m.logits(Xts), "cal": m.logits(Xc), "test": m.logits(Xte)}
    # the retrained model must be the one in results.json (training is deterministic)
    ref = json.load(open(os.path.join(OUT, "jobs", f"{ds}_{seed}.json")))["models"][model_key]["clean"]["raw"]["acc"]
    acc = float(((exact["test"] > 0) == yte).mean())
    assert abs(acc - ref) < 1e-12, (ds, seed, model_key, acc, ref)

    from qiskit_aer import AerSimulator
    from qiskit_ibm_runtime import fake_provider
    from qiskit import transpile
    dev_logits, stats = {}, {}
    for di, dname in enumerate(spec["devices"]):
        dev = getattr(fake_provider, dname)()
        be = AerSimulator.from_backend(dev, method="statevector", max_parallel_threads=threads)
        qc, x = backends.vqc_circuit(m.theta.detach().numpy(), m.entangle)
        tqc = transpile(qc, dev, optimization_level=3, seed_transpiler=seed)
        stats[dname] = backends.circuit_stats(tqc)
        dev_logits[dname] = {}
        for si, (nm, X) in enumerate((("ts", Xts), ("cal", Xc), ("test", Xte))):
            z = backends.run_z(be, tqc, x, X, SHOTS, seed=1000 * seed + 10 * di + si)
            dev_logits[dname][nm] = m._head(z)
            stats[dname][f"mean_abs_z_{nm}"] = float(np.abs(z).mean())

    y = {"ts": yts, "cal": yc, "test": yte}
    rng = lambda k: np.random.default_rng([seed, k])
    ev = lambda cal, dep, k: evaluate(cal["ts"], yts, cal["cal"], yc, dep["test"], yte, rng(k))
    res = {"dataset": ds, "seed": seed, "model": model_key, "shots": SHOTS, "clean_acc": acc,
           "circuit": stats, "policies": {}}
    for k, d in enumerate(spec["devices"]):
        res["policies"][f"exact->{d}"] = ev(exact, dev_logits[d], 10 + k)
        res["policies"][f"{d}->{d}"] = ev(dev_logits[d], dev_logits[d], 20 + k)
    if len(spec["devices"]) == 2:
        a, b = spec["devices"]
        res["policies"][f"{a}->{b}"] = ev(dev_logits[a], dev_logits[b], 30)
        res["policies"][f"{b}->{a}"] = ev(dev_logits[b], dev_logits[a], 31)
    res["seconds"] = time.time() - t0
    os.makedirs(os.path.join(OUT, "device"), exist_ok=True)
    with open(os.path.join(OUT, "device", f"{ds}_{seed}_{model_key}.json"), "w") as f:
        json.dump(res, f)
    print(f"done {ds} seed={seed} {model_key} in {res['seconds']:.0f}s", flush=True)
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=list(PLAN))
    ap.add_argument("--jobs", type=int, default=8)
    a = ap.parse_args()
    keys = [a.only] if a.only else list(PLAN)
    for k in keys:
        todo = [(d, s) for d in DATASETS for s in PLAN[k]["seeds"]
                if not os.path.exists(os.path.join(OUT, "device", f"{d}_{s}_{k}.json"))]
        # entangled: few heavy jobs, give Aer the threads; no-ent: many light jobs, one thread each
        nj, th = (min(a.jobs, 2), 4) if k == "vqc" else (a.jobs, 1)
        from run_device import run as run_by_ref  # picklable by reference for joblib workers
        Parallel(n_jobs=nj)(delayed(run_by_ref)(d, s, k, th) for d, s in todo)
