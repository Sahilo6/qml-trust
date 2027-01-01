"""Load per-job results and aggregate them (mean and std over seeds). Shared by tables.py and figures.py."""
import glob
import json
import os

import numpy as np

ROOT = os.path.join(os.path.dirname(__file__), "..")
MODELS = ["logreg", "mlp_matched", "mlp_default", "svm_rbf", "vqc", "vqc_noent", "qkernel"]
QUANTUM = {"vqc", "vqc_noent", "qkernel"}
PRETTY_M = {"logreg": "LogReg", "mlp_matched": "MLP (matched)", "mlp_default": "MLP (100)",
            "svm_rbf": "SVM-RBF", "vqc": "VQC", "vqc_noent": "VQC (no ent.)", "qkernel": "Q-kernel"}


def load_jobs():
    p = os.path.join(ROOT, "results", "results.json")
    if os.path.exists(p):
        r = json.load(open(p))
        return r["config"], r["jobs"]
    jobs = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(ROOT, "results", "jobs", "*.json")))
            if "smoke" not in f]
    from run_all import CONFIG
    return CONFIG, jobs


def get(d, path):
    for k in path:
        d = d[k]
    return d


def collect(jobs, model, path, dataset=None):
    """Values of results['models'][model][*path] over jobs (optionally one dataset)."""
    return np.array([get(j["models"][model], path) for j in jobs if dataset is None or j["dataset"] == dataset], float)


def datasets(jobs):
    seen = []
    for j in jobs:
        if j["dataset"] not in seen:
            seen.append(j["dataset"])
    return seen


def ms(x):
    x = np.asarray(x, float)
    return float(np.nanmean(x)), float(np.nanstd(x))
