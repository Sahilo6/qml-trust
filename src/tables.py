"""Write LaTeX tables and paper/numbers.tex from the results. No number in the paper is typed by hand."""
import os

import numpy as np

from analyze import MODELS, PRETTY_M, QUANTUM, ROOT, collect, datasets, load_jobs, ms
from data import PRETTY

PAPER = os.path.join(ROOT, "paper")
CFG, JOBS = load_jobs()
DS = datasets(JOBS)
MACRO_M = {"logreg": "LR", "mlp_matched": "MLPm", "mlp_default": "MLPd", "svm_rbf": "SVM",
           "vqc": "VQC", "vqc_noent": "VQCne", "qkernel": "QK"}
MACRO_D = {"linearly_separable": "LS", "hidden_manifold": "HM", "two_curves": "TC",
           "pneumoniamnist": "PN", "breastmnist": "BR"}
macros = {}


def f3(x):
    return f"{x:.3f}"


def cell(vals, fmt="{:.3f}"):
    m, s = ms(vals)
    return f"{fmt.format(m)}\\std{{{fmt.format(s)}}}"


# ---------------- main table ----------------
rows = []
cols = [("raw", "acc"), ("raw", "ece"), ("ts", "ece"), ("ts", "nll")]
for d in DS:
    jobs_d = [j for j in JOBS if j["dataset"] == d]
    rows.append(f"\\midrule\n\\multicolumn{{7}}{{l}}{{\\textit{{{PRETTY[d]}}}}}\\\\")
    best_ece = min(ms(collect(jobs_d, m, ["clean", "ts", "ece"]))[0] for m in MODELS)
    for m in MODELS:
        vals = [cell(collect(jobs_d, m, ["clean", a, b])) for a, b in cols]
        cov = collect(jobs_d, m, ["clean", "cp", "0.1", "lac", "coverage"])
        size = collect(jobs_d, m, ["clean", "cp", "0.1", "lac", "mean_size"])
        name = PRETTY_M[m] + ("$^{\\dagger}$" if m in QUANTUM else "")
        rows.append(" & ".join([name] + vals + [cell(cov), cell(size, "{:.2f}")]) + " \\\\")
tab = r"""\begin{tabular}{lcccccc}
\toprule
Model & Acc. & ECE (raw) & ECE (TS) & NLL (TS) & Cov.@90\% & Set size@90\% \\
""" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n"
open(os.path.join(PAPER, "tab_main.tex"), "w").write(tab)

# ---------------- noise table (alpha = 0.1, LAC), mean over all datasets and seeds ----------------
shots_list = CFG["shots"]
lines = []
for m in ("vqc", "vqc_noent"):
    for p in CFG["noise_p"]:
        cells = []
        for sh in shots_list:
            k = f"p={p}|shots={sh}"
            dr = collect(JOBS, m, ["noise", k, "drift", "cp", "0.1", "lac", "coverage"])
            ma = collect(JOBS, m, ["noise", k, "matched", "cp", "0.1", "lac", "coverage"])
            cells.append(f"{np.mean(dr):.3f} / {np.mean(ma):.3f}")
        lines.append(" & ".join([PRETTY_M[m] if p == CFG["noise_p"][0] else "", f"{p:g}"] + cells) + " \\\\")
    lines.append("\\midrule")
lines = lines[:-1]
hdr = " & ".join(["$\\infty$" if s is None else str(s) for s in shots_list])
tabn = (r"\begin{tabular}{ll" + "c" * len(shots_list) + "}\n\\toprule\n"
        + f"Model & $p$ & \\multicolumn{{{len(shots_list)}}}{{c}}{{shots: drift / recalibrated coverage}} \\\\\n"
        + f" & & {hdr} \\\\\n\\midrule\n" + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n")
open(os.path.join(PAPER, "tab_noise.tex"), "w").write(tabn)

# ---------------- macros ----------------
def put(name, val, fmt="{:.3f}"):
    macros[name] = fmt.format(val)


put("nSeeds", len(CFG["seeds"]), "{:d}")
put("nDatasets", len(DS), "{:d}")
put("nJobs", len(JOBS), "{:d}")
put("vqcEpochs", CFG["vqc_epochs"], "{:d}")
put("vqcLayers", CFG["vqc_layers"], "{:d}")
put("vqcParams", int(np.mean(collect(JOBS, "vqc", ["clean", "n_params"]))), "{:d}")
put("mlpmParams", int(np.mean(collect(JOBS, "mlp_matched", ["clean", "n_params"]))), "{:d}")
put("maxNoise", max(CFG["noise_p"]), "{:g}")
put("minShots", min(s for s in CFG["shots"] if s), "{:d}")
for m in MODELS:
    a = MACRO_M[m]
    put(f"acc{a}", np.mean(collect(JOBS, m, ["clean", "raw", "acc"])))
    put(f"eceRaw{a}", np.mean(collect(JOBS, m, ["clean", "raw", "ece"])))
    put(f"eceTs{a}", np.mean(collect(JOBS, m, ["clean", "ts", "ece"])))
    put(f"cov{a}", np.mean(collect(JOBS, m, ["clean", "cp", "0.1", "lac", "coverage"])))
    put(f"size{a}", np.mean(collect(JOBS, m, ["clean", "cp", "0.1", "lac", "mean_size"])), "{:.2f}")
    put(f"temp{a}", np.median(collect(JOBS, m, ["clean", "T"])), "{:.2f}")
    for d in DS:
        b = MACRO_D[d]
        put(f"acc{a}{b}", np.mean(collect(JOBS, m, ["clean", "raw", "acc"], d)))
        put(f"size{a}{b}", np.mean(collect(JOBS, m, ["clean", "cp", "0.1", "lac", "mean_size"], d)), "{:.2f}")
        put(f"eceRaw{a}{b}", np.mean(collect(JOBS, m, ["clean", "raw", "ece"], d)))
# noise headlines (filled further in after inspecting the grid: see EXTRA below)
for m in ("vqc", "vqc_noent"):
    a = MACRO_M[m]
    for p in CFG["noise_p"]:
        pk = {0.0: "Zero", 0.001: "One", 0.003: "Three", 0.01: "Ten"}[p]
        for sh in CFG["shots"]:
            sk = {None: "Inf", 1024: "Hi", 256: "Mid", 64: "Lo"}[sh]
            k = f"p={p}|shots={sh}"
            for sc in ("drift", "matched"):
                put(f"cov{a}{sc.capitalize()}P{pk}S{sk}",
                    np.mean(collect(JOBS, m, ["noise", k, sc, "cp", "0.1", "lac", "coverage"])))
                put(f"ece{a}{sc.capitalize()}P{pk}S{sk}",
                    np.mean(collect(JOBS, m, ["noise", k, sc, "ts", "ece"])))
                put(f"size{a}{sc.capitalize()}P{pk}S{sk}",
                    np.mean(collect(JOBS, m, ["noise", k, sc, "cp", "0.1", "lac", "mean_size"])), "{:.2f}")
for sh in CFG["shots"]:
    sk = {None: "Inf", 1024: "Hi", 256: "Mid", 64: "Lo"}[sh]
    for sc in ("drift", "matched"):
        put(f"covQK{sc.capitalize()}S{sk}",
            np.mean(collect(JOBS, "qkernel", ["noise", f"p=0.0|shots={sh}", sc, "cp", "0.1", "lac", "coverage"])))

# ---------------- per-dataset noise table (drift policy, alpha = 0.1, LAC) ----------------
lines = []
for d in DS:
    c = []
    for m in ("vqc", "vqc_noent", "qkernel"):
        c.append(f3(np.mean(collect(JOBS, m, ["noise", "p=0.0|shots=64", "drift", "cp", "0.1", "lac", "coverage"], d))))
    for m in ("vqc", "vqc_noent"):
        k = ["noise", "p=0.01|shots=None", "drift", "cp", "0.1", "lac"]
        c.append(f3(np.mean(collect(JOBS, m, k + ["coverage"], d))))
        c.append(f3(np.mean(collect(JOBS, m, k + ["worst_class_coverage"], d))))
        c.append(f"{np.mean(collect(JOBS, m, k + ['mean_size'], d)):.2f}")
    lines.append(" & ".join([PRETTY[d]] + c) + " \\\\")
tabd = (r"""\begin{tabular}{lccc|ccc|ccc}
\toprule
 & \multicolumn{3}{c|}{64 shots, $p=0$: coverage} & \multicolumn{3}{c|}{VQC, $p=0.01$, exact} & \multicolumn{3}{c}{VQC (no ent.), $p=0.01$, exact} \\
Dataset & VQC & VQC (no ent.) & Q-kernel & cov. & worst class & size & cov. & worst class & size \\
\midrule
""" + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n")
open(os.path.join(PAPER, "tab_noise_ds.tex"), "w").write(tabd)

# ---------------- noise headline macros ----------------
for m in ("vqc", "vqc_noent", "qkernel"):
    a = MACRO_M[m]
    v = collect(JOBS, m, ["noise", "p=0.0|shots=64", "drift", "cp", "0.1", "lac", "coverage"])
    put(f"nLow{a}", int((v < 0.85).sum()), "{:d}")
    put(f"minDriftLo{a}", v.min())
    keys = [k for k in JOBS[0]["models"][m]["noise"]]
    allm = np.concatenate([collect(JOBS, m, ["noise", k, "matched", "cp", "0.1", "lac", "coverage"]) for k in keys])
    put(f"minMatched{a}", allm.min())
    put(f"meanMatched{a}", allm.mean())
for m in ("vqc", "vqc_noent"):
    a = MACRO_M[m]
    put(f"covDriftWorst{a}", np.mean(collect(JOBS, m, ["noise", "p=0.01|shots=64", "drift", "cp", "0.1", "lac", "coverage"])))
    put(f"covMatchedWorst{a}", np.mean(collect(JOBS, m, ["noise", "p=0.01|shots=64", "matched", "cp", "0.1", "lac", "coverage"])))
    for d in DS:
        b = MACRO_D[d]
        k = ["noise", "p=0.01|shots=None", "drift", "cp", "0.1", "lac"]
        put(f"covDepol{a}{b}", np.mean(collect(JOBS, m, k + ["coverage"], d)))
        put(f"worstDepol{a}{b}", np.mean(collect(JOBS, m, k + ["worst_class_coverage"], d)))
        put(f"sizeDepol{a}{b}", np.mean(collect(JOBS, m, k + ["mean_size"], d)), "{:.2f}")
        put(f"worstClean{a}{b}", np.mean(collect(JOBS, m, ["noise", "p=0.0|shots=None", "drift", "cp", "0.1", "lac", "worst_class_coverage"], d)))
        put(f"covShotLo{a}{b}", np.mean(collect(JOBS, m, ["noise", "p=0.0|shots=64", "drift", "cp", "0.1", "lac", "coverage"], d)))
put("nJobsVQCTotal", 2 * len(JOBS), "{:d}")

# sign test: direction of the coverage shift under p=0.01 drift vs (clean accuracy above or below 1-alpha)
agree = tot = 0
accs, dcov = [], []
for j in JOBS:
    for m in ("vqc", "vqc_noent"):
        c = j["models"][m]
        acc = c["clean"]["raw"]["acc"]
        d = (c["noise"]["p=0.01|shots=None"]["drift"]["cp"]["0.1"]["lac"]["coverage"]
             - c["noise"]["p=0.0|shots=None"]["drift"]["cp"]["0.1"]["lac"]["coverage"])
        accs.append(acc); dcov.append(d)
        if abs(d) > 0.01:
            tot += 1
            agree += int(np.sign(d) == np.sign(0.9 - acc))
put("signTot", tot, "{:d}")
put("signAgree", agree, "{:d}")
put("corrAccShift", float(np.corrcoef(accs, dcov)[0, 1]), "{:.2f}")

# mechanism diagnostics (seed 0, src/diagnose.py)
import json
dg = json.load(open(os.path.join(ROOT, "results", "diagnostics.json")))
for m in ("vqc", "vqc_noent"):
    a = MACRO_M[m]
    rows_m = [v for k, v in dg.items() if k.endswith("|" + m)]
    for key, nm, fmt in (("mean_abs_z", "AbsZ", "{:.2f}"), ("w_norm", "WNorm", "{:.1f}"),
                         ("shot_noise_to_signal", "NSR", "{:.2f}"), ("depol_contraction", "Contr", "{:.3f}")):
        vals = [r[key] for r in rows_m]
        put(f"dg{nm}Min{a}", min(vals), fmt)
        put(f"dg{nm}Max{a}", max(vals), fmt)
put("analyticContraction", (1 - 4 * 0.01 / 3) ** 6)

# ---------------- device-noise experiment (src/run_device.py) ----------------
import glob
DEV = sorted(glob.glob(os.path.join(ROOT, "results", "device", "*.json")))
if DEV:
    djobs = [json.load(open(f)) for f in DEV]
    by = lambda mk: [j for j in djobs if j["model"] == mk]
    POL = {"exact->FakeFez": "ExFez", "FakeFez->FakeFez": "FezFez", "exact->FakeMarrakesh": "ExMar",
           "FakeMarrakesh->FakeMarrakesh": "MarMar", "FakeFez->FakeMarrakesh": "FezMar",
           "FakeMarrakesh->FakeFez": "MarFez"}
    pol = lambda j, p, *path: get_path(j["policies"][p], path)

    def get_path(d, path):
        for k in path:
            d = d[k]
        return d

    for mk in ("vqc_noent", "vqc"):
        a = MACRO_M[mk]
        J = by(mk)
        if not J:
            continue
        put(f"devRuns{a}", len(J), "{:d}")
        for p, nm in POL.items():
            if p not in J[0]["policies"]:
                continue
            cov = np.array([pol(j, p, "cp", "0.1", "lac", "coverage") for j in J])
            put(f"devCov{a}{nm}", cov.mean())
            put(f"devCovMin{a}{nm}", cov.min())
            put(f"devLow{a}{nm}", int((cov < 0.85).sum()), "{:d}")
            put(f"devSize{a}{nm}", np.mean([pol(j, p, "cp", "0.1", "lac", "mean_size") for j in J]), "{:.2f}")
            put(f"devEce{a}{nm}", np.mean([pol(j, p, "ts", "ece") for j in J]))
            put(f"devAcc{a}{nm}", np.mean([pol(j, p, "raw", "acc") for j in J]))
            put(f"devCovFive{a}{nm}", np.mean([pol(j, p, "cp", "0.05", "lac", "coverage") for j in J]))
        c = [j["circuit"]["FakeFez"] for j in J]
        put(f"devTwoQ{a}", int(np.median([x["two_qubit_gates"] for x in c])), "{:d}")
        put(f"devDepth{a}", int(np.median([x["depth"] for x in c])), "{:d}")
        put(f"devQubits{a}", int(np.median([len(x["physical_qubits"]) for x in c])), "{:d}")
        put(f"devAbsZ{a}", np.mean([x["mean_abs_z_test"] for x in c]), "{:.3f}")
        put(f"devCleanAcc{a}", np.mean([j["clean_acc"] for j in J]))
        # same (dataset, seed) pairs from the main sweep, for an apples-to-apples comparison
        pairs = {(j["dataset"], j["seed"]) for j in J}
        ref = [jj for jj in JOBS if (jj["dataset"], jj["seed"]) in pairs]
        for nk, key in (("Shot", "p=0.0|shots=1024"), ("Depol", "p=0.01|shots=1024"), ("DepolMid", "p=0.003|shots=1024")):
            put(f"devRef{nk}{a}", np.mean([jj["models"][mk]["noise"][key]["drift"]["cp"]["0.1"]["lac"]["coverage"]
                                           for jj in ref]))
    put("devShots", djobs[0]["shots"], "{:d}")

    # per-dataset table: coverage at 90% (LAC), mean over seeds (VQC no-ent) / seed 0 (VQC)
    rows = []
    for d in DS:
        ne = [j for j in by("vqc_noent") if j["dataset"] == d]
        en = [j for j in by("vqc") if j["dataset"] == d]
        cells = [PRETTY[d]]
        for p in ("exact->FakeFez", "FakeFez->FakeFez", "FakeFez->FakeMarrakesh"):
            v = [pol(j, p, "cp", "0.1", "lac", "coverage") for j in ne]
            cells.append(f3(np.mean(v)) if v else "--")
        for p in ("exact->FakeFez", "FakeFez->FakeFez"):
            v = [pol(j, p, "cp", "0.1", "lac", "coverage") for j in en]
            s = [pol(j, p, "cp", "0.1", "lac", "mean_size") for j in en]
            cells.append(f"{np.mean(v):.3f} ({np.mean(s):.2f})" if v else "--")
        rows.append(" & ".join(cells) + " \\\\")
    tdev = (r"""\begin{tabular}{lccc|cc}
\toprule
 & \multicolumn{3}{c|}{VQC (no ent.), mean of 5 seeds} & \multicolumn{2}{c}{VQC, seed 0: coverage (set size)} \\
Dataset & exact$\to$Fez & Fez$\to$Fez & Fez$\to$Marrakesh & exact$\to$Fez & Fez$\to$Fez \\
\midrule
""" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")
    open(os.path.join(PAPER, "tab_device.tex"), "w").write(tdev)

with open(os.path.join(PAPER, "numbers.tex"), "w") as f:
    f.write("% AUTO-GENERATED by src/tables.py from results. Do not edit.\n")
    for k, v in sorted(macros.items()):
        f.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")
print(f"wrote tab_main.tex, tab_noise.tex, numbers.tex ({len(macros)} macros) from {len(JOBS)} jobs")
