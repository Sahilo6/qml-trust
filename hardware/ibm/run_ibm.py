"""Run a trained VQC from the paper on a REAL IBM quantum computer (free Open Plan: 10 min/month).

The idea uses the monthly allowance as the experiment: calibrate in month 1, deploy in month 2, and
measure how much a real chip drifts in between, which no simulator can tell you.

  # one-time: save your IBM token locally (never commit it)
  python -c "from qiskit_ibm_runtime import QiskitRuntimeService as S; S.save_account(channel='ibm_quantum_platform', token='PASTE', set_as_default=True)"

  # rehearse everything locally on IBM's device noise model (free, no account needed)
  python run_ibm.py --phase calibrate --dry-run --limit 30
  python run_ibm.py --phase deploy    --dry-run --limit 30

  # month 1 on hardware (prints a usage estimate and stops unless you add --yes)
  python run_ibm.py --phase calibrate --backend ibm_fez
  # month 2, same backend
  python run_ibm.py --phase deploy --backend ibm_fez

Policies written to runs/*.json (conformal at alpha 0.1 and 0.05, temperature scaling on ts, as in the paper):
  exact->t0   calibrated on the exact simulator, deployed on the chip in month 1
  t0->t0      calibrated and deployed on the chip in month 1
  t0->t1      calibrated in month 1, deployed in month 2        (real temporal drift)
  exact->t1   calibrated on the exact simulator, deployed in month 2
"""
import argparse
import datetime as dt
import glob
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "src"))
import backends  # noqa: E402
from data import load  # noqa: E402
from qmodels import VQC  # noqa: E402
from run_all import CONFIG, evaluate  # noqa: E402


def estimate_seconds(n_inputs, shots, be):
    """Rough QPU usage: shots x (repetition delay + circuit duration) per input, plus a fixed overhead per
    job. IBM bills 'usage' slightly differently; treat this as an order-of-magnitude check and watch the
    usage counter on quantum.cloud.ibm.com after the first small job."""
    rep = getattr(be, "default_rep_delay", None) or 250e-6
    rep = rep if rep < 1 else rep * 1e-6
    return n_inputs * shots * (rep + 5e-6) + 10.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=["calibrate", "deploy"], required=True)
    ap.add_argument("--dataset", default="breastmnist")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--model", choices=["vqc_noent", "vqc"], default="vqc_noent")
    ap.add_argument("--backend", default="ibm_fez")
    ap.add_argument("--shots", type=int, default=1024)
    ap.add_argument("--dry-run", action="store_true", help="use the local fake device instead of hardware")
    ap.add_argument("--limit", type=int, default=None, help="use only the first N inputs of each split")
    ap.add_argument("--yes", action="store_true", help="really submit to hardware")
    a = ap.parse_args()

    s = load(a.dataset, a.seed)
    lim = slice(None, a.limit)
    (Xtr, ytr) = s["train"]
    sp = {k: (s[k][0][lim], s[k][1][lim]) for k in ("ts", "cal", "test")}
    m = VQC(entangle=(a.model == "vqc"), layers=CONFIG["vqc_layers"], epochs=CONFIG["vqc_epochs"],
            lr=CONFIG["vqc_lr"], seed=a.seed).fit(Xtr, ytr)
    exact = {k: m.logits(v[0]) for k, v in sp.items()}

    if a.dry_run:
        from qiskit_ibm_runtime import fake_provider
        name = "Fake" + a.backend.replace("ibm_", "").capitalize()
        dev = getattr(fake_provider, name)()
        from qiskit_aer import AerSimulator
        be = AerSimulator.from_backend(dev)
        tag = f"dryrun-{name}"
    else:
        from qiskit_ibm_runtime import QiskitRuntimeService
        be = QiskitRuntimeService().backend(a.backend)
        tag = a.backend
    be_compile, tqc, x = backends.compile_vqc(m, be, seed=a.seed)
    splits = ("ts", "cal", "test") if a.phase == "calibrate" else ("test",)
    n_in = sum(len(sp[k][0]) for k in splits)
    est = estimate_seconds(n_in, a.shots, be)
    print(f"{a.phase}: {n_in} inputs x {a.shots} shots on {tag}; circuit {backends.circuit_stats(tqc)}")
    print(f"estimated QPU usage ~{est / 60:.1f} min (Open Plan allowance: 10 min per month)")
    if not a.dry_run and not a.yes:
        print("not submitted: re-run with --yes to use hardware time")
        return

    t = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
    logits = {}
    for i, k in enumerate(splits):
        z = backends.run_z(be_compile, tqc, x, sp[k][0], a.shots, seed=100 + i)
        logits[k] = m._head(z).tolist()
    os.makedirs(os.path.join(HERE, "runs"), exist_ok=True)
    stem = f"{tag}_{a.dataset}_{a.seed}_{a.model}"
    rec = {"time_utc": t, "backend": tag, "phase": a.phase, "shots": a.shots, "limit": a.limit,
           "circuit": backends.circuit_stats(tqc), "logits": logits}
    f = os.path.join(HERE, "runs", f"{stem}_{a.phase}_{t.replace(':', '')}.json")
    json.dump(rec, open(f, "w"))
    print("saved", f)

    if a.phase == "deploy":
        prev = sorted(glob.glob(os.path.join(HERE, "runs", f"{stem}_calibrate_*.json")))
        assert prev, "no calibrate run for this backend/dataset/seed/model"
        c = json.load(open(prev[-1]))
        t0 = {k: np.array(v) for k, v in c["logits"].items()}
        t1 = {"test": np.array(logits["test"])}
        y = {k: sp[k][1] for k in sp}
        rng = np.random.default_rng(a.seed)
        ev = lambda cal, dep: evaluate(cal["ts"], y["ts"], cal["cal"], y["cal"], dep["test"], y["test"], rng)
        res = {"calibrated_at": c["time_utc"], "deployed_at": t,
               "exact->t0": ev(exact, t0), "t0->t0": ev(t0, t0), "t0->t1": ev(t0, t1), "exact->t1": ev(exact, t1)}
        out = os.path.join(HERE, "runs", f"{stem}_drift_{t.replace(':', '')}.json")
        json.dump(res, open(out, "w"), indent=1)
        print(f"{'policy':10s} {'cov@90':>7s} {'size':>6s}   (calibrated {c['time_utc']}, deployed {t})")
        for k in ("exact->t0", "t0->t0", "t0->t1", "exact->t1"):
            l = res[k]["cp"]["0.1"]["lac"]
            print(f"{k:10s} {l['coverage']:7.3f} {l['mean_size']:6.2f}")
        print("saved", out)


if __name__ == "__main__":
    main()
