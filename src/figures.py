"""Paper figures (PDF). Palette: validated categorical slots; quantum models also carry hatching."""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from analyze import MODELS, PRETTY_M, QUANTUM, ROOT, collect, datasets, load_jobs
from data import PRETTY

FIG = os.path.join(ROOT, "paper", "figs")
os.makedirs(FIG, exist_ok=True)
CFG, JOBS = load_jobs()
DS = datasets(JOBS)
BLUE, ORANGE, AQUA, YELLOW = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
plt.rcParams.update({
    "font.size": 8, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "axes.axisbelow": True, "legend.frameon": False, "pdf.fonttype": 42,
})


def save(fig, name):
    fig.savefig(os.path.join(FIG, name), bbox_inches="tight")
    fig.savefig(os.path.join(FIG, name.replace(".pdf", ".png")), bbox_inches="tight", dpi=160)
    plt.close(fig)


# ---- Fig 1: ECE before / after temperature scaling, per model (mean over all jobs, dots = dataset means) ----
fig, ax = plt.subplots(figsize=(6.6, 2.6))
x = np.arange(len(MODELS))
w = 0.36
for off, key, col, lab in ((-w / 2, "raw", BLUE, "Raw"), (w / 2, "ts", ORANGE, "After temperature scaling")):
    means = [np.mean(collect(JOBS, m, ["clean", key, "ece"])) for m in MODELS]
    bars = ax.bar(x + off, means, w * 0.92, color=col, label=lab, edgecolor="white", linewidth=0.8)
    for b, m in zip(bars, MODELS):
        if m in QUANTUM:
            b.set_hatch("////")
    for i, m in enumerate(MODELS):
        dm = [np.mean(collect(JOBS, m, ["clean", key, "ece"], d)) for d in DS]
        ax.scatter(np.full(len(dm), x[i] + off), dm, s=8, color=INK, zorder=3, linewidths=0)
ax.set_xticks(x, [PRETTY_M[m] for m in MODELS], rotation=20, ha="right")
ax.set_ylabel("ECE (lower is better)")
ax.legend(loc="lower left", bbox_to_anchor=(0, 1.08), ncol=2, fontsize=7)
ax.set_title("Hatched = quantum model; dots = per-dataset means", fontsize=7, color=INK2, loc="right")
save(fig, "fig_ece.pdf")

# ---- Fig 2: conformal set size at alpha=0.1, small multiples by dataset (dot + 1 sd; dashed line = all singletons) ----
fig, axes = plt.subplots(1, len(DS), figsize=(7.0, 2.3), sharey=True)
for ax, d in zip(np.atleast_1d(axes), DS):
    for i, m in enumerate(MODELS):
        v = collect(JOBS, m, ["clean", "cp", "0.1", "lac", "mean_size"], d)
        q = m in QUANTUM
        ax.errorbar(i, np.mean(v), yerr=np.std(v), fmt="s" if q else "o", ms=4.5,
                    color=ORANGE if q else BLUE, ecolor=INK2, elinewidth=0.8, capsize=1.5)
    ax.axhline(1.0, color=INK2, lw=0.8, ls=":")
    ax.set_title(PRETTY[d], fontsize=8)
    ax.set_xticks(np.arange(len(MODELS)), [PRETTY_M[m] for m in MODELS], rotation=70, fontsize=6.5)
    ax.set_xlim(-0.6, len(MODELS) - 0.4)
np.atleast_1d(axes)[0].set_ylabel("Mean set size at 90%")
save(fig, "fig_setsize.pdf")

# ---- Fig 3: depolarizing noise, coverage and set size, drift vs recalibrated ----
ps = CFG["noise_p"]
fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.3))
for m, col, mk in (("vqc", BLUE, "o"), ("vqc_noent", ORANGE, "s")):
    for sc, ls in (("drift", "-"), ("matched", "--")):
        cov = [collect(JOBS, m, ["noise", f"p={p}|shots=None", sc, "cp", "0.1", "lac", "coverage"]) for p in ps]
        size = [collect(JOBS, m, ["noise", f"p={p}|shots=None", sc, "cp", "0.1", "lac", "mean_size"]) for p in ps]
        ec = [collect(JOBS, m, ["noise", f"p={p}|shots=None", sc, "ts", "ece"]) for p in ps]
        lab = f"{PRETTY_M[m]}, {'calibrated on clean sim.' if sc == 'drift' else 'recalibrated under noise'}"
        for ax, v in zip(axes, (cov, size, ec)):
            ax.plot(range(len(ps)), [np.mean(a) for a in v], ls, color=col, marker=mk, ms=4, lw=1.6, label=lab)
for ax, t in zip(axes, ("Coverage (target 0.90)", "Mean set size", "ECE after TS")):
    ax.set_xticks(range(len(ps)), [f"{p:g}" for p in ps])
    ax.set_xlabel("Depolarizing p per gate")
    ax.set_title(t, fontsize=8, loc="left")
axes[0].axhline(0.9, color=INK2, lw=0.8, ls=":")
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=2, fontsize=6.5, bbox_to_anchor=(0.5, -0.12))
save(fig, "fig_noise.pdf")

# ---- Fig 4: shot noise, coverage under drift vs recalibration ----
shots = CFG["shots"]
lbl = ["exact" if s is None else str(s) for s in shots]
fig, axes = plt.subplots(1, 2, figsize=(6.2, 2.2))
for m, col, mk in (("vqc", BLUE, "o"), ("vqc_noent", ORANGE, "s"), ("qkernel", AQUA, "^")):
    for ax, sc in zip(axes, ("drift", "matched")):
        cov = [np.mean(collect(JOBS, m, ["noise", f"p=0.0|shots={s}", sc, "cp", "0.1", "lac", "coverage"])) for s in shots]
        ax.plot(range(len(shots)), cov, "-", color=col, marker=mk, ms=4, lw=1.6, label=PRETTY_M[m])
for ax, t in zip(axes, ("Calibrated with exact expectations", "Recalibrated with the same shot budget")):
    ax.axhline(0.9, color=INK2, lw=0.8, ls=":")
    ax.set_xticks(range(len(shots)), lbl)
    ax.set_xlabel("Shots per input")
    ax.set_title(t, fontsize=8, loc="left")
axes[0].set_ylabel("Coverage at 90%")
axes[0].legend(fontsize=6.5)
lo = min(a.get_ylim()[0] for a in axes)
for a in axes:
    a.set_ylim(lo, 1.0)
save(fig, "fig_shots.pdf")

# ---- Fig 5: pooled reliability diagrams (raw), all datasets and seeds ----
fig, axes = plt.subplots(1, len(MODELS), figsize=(7.0, 1.6), sharey=True)
for ax, m in zip(axes, MODELS):
    acc = {}
    for j in JOBS:
        for mid, conf, a, n in j["models"][m]["clean"]["reliability_raw"]:
            c = acc.setdefault(round(mid, 4), [0, 0, 0])
            c[0] += conf * n; c[1] += a * n; c[2] += n
    mids = sorted(acc)
    conf = [acc[k][0] / acc[k][2] for k in mids]
    accu = [acc[k][1] / acc[k][2] for k in mids]
    ax.plot([0.5, 1], [0.5, 1], ":", color=INK2, lw=0.8)
    ax.plot(conf, accu, "-o", color=ORANGE if m in QUANTUM else BLUE, ms=2.5, lw=1.4)
    ax.set_title(PRETTY_M[m], fontsize=7)
    ax.set_xlim(0.5, 1); ax.set_ylim(0.3, 1)
    ax.set_xticks([0.5, 0.75, 1.0], ["0.5", ".75", "1"], fontsize=6)
    ax.set_xlabel("Confidence", fontsize=6.5)
axes[0].set_ylabel("Accuracy")
save(fig, "fig_reliability.pdf")
print("figures written to", FIG)
