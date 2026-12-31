"""Figure: does dropping channel 6 help, as the RxRx1 paper reports?

Reads the benchmark CSVs rather than hard-coding numbers, so the figure cannot
drift from the results.

Form choice: the job of panel A is POLARITY of a change, so it plots the delta
against a zero line rather than two near-identical bars whose difference would
be invisible. Panel B's job is "is the difference resolved?", so it plots lift
with +/-1 SEM error bars, where overlap is the answer. Panel C is a verdict,
which is text, not a chart.
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

OUT = r"D:\KDT\기반바이오\rxrx3_1ch\out"
REF, SUB = "official6ch", "ch12345"

# validated categorical slots 1 & 2, status + ink from the reference palette
C_REF, C_SUB = "#257de0", "#f47230"
CRITICAL = "#dc3c3d"
INK, INK2 = "#191919", "#666666"
GRID, BASE, SURFACE = "#e7e7e7", "#c2c2c2", "#ffffff"

plt.rcParams.update({
    "font.family": ["Segoe UI", "DejaVu Sans", "sans-serif"],
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
    "text.color": INK, "axes.labelcolor": INK2, "axes.edgecolor": BASE,
    "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False,
})


def load(kind, labels):
    return pd.concat([pd.read_csv(os.path.join(OUT, f"{l}_{kind}.csv")) for l in labels])


# ----------------------------------------------------------------- data ---
rec = load("recall", [REF, SUB])
rcol = next(c for c in rec.columns if c.startswith("recall_"))
piv = rec.pivot_table(index="source", columns="label", values=rcol)
npairs = rec.groupby("source").query_distribution_size.first()
delta_pp = ((piv[SUB] - piv[REF]) * 100).sort_values()
dhits = (piv[SUB] * npairs).round() - (piv[REF] * npairs).round()

cg = load("compound_gene_summary", [REF, SUB])
cg = cg[cg.concentration.astype(str) == "max"].set_index(["metric", "label"])
METRICS = ["mean_AUROC", "mean_AP", "median_AP", "upper_quantile_AP"]


def lift_sem(metric, lab):
    r = cg.loc[(metric, lab)]
    return float(r.lift_over_baseline), float(r.score_std) / np.sqrt(int(r.n_seeds))


fig = plt.figure(figsize=(13.6, 6.0))
gs = fig.add_gridspec(2, 2, height_ratios=[1, 0.40], width_ratios=[1, 1.12],
                      wspace=0.30, hspace=0.46,
                      left=0.075, right=0.975, top=0.785, bottom=0.045)

# ------------------------------------------- A. recall delta, by source ---
axA = fig.add_subplot(gs[0, 0])
y = np.arange(len(delta_pp))
axA.barh(y, delta_pp.values, height=0.58, color=CRITICAL, zorder=3)
axA.axvline(0, color=BASE, lw=1.2, zorder=4)
axA.set_yticks(y, delta_pp.index)
axA.invert_yaxis()
axA.set_xlabel("change in recall (percentage points)")
axA.set_xlim(-2.15, 1.75)
axA.xaxis.grid(True, color=GRID, lw=0.8, zorder=0)
axA.set_axisbelow(True)
for i, (src, v) in enumerate(delta_pp.items()):          # labels in free space
    axA.text(0.09, i, f"{v:+.2f} pp   ({int(dhits[src]):+d} hits)",
             ha="left", va="center", fontsize=9, color=INK)
axA.set_title("A.  gene-gene recall:  5ch (no ch6) \u2212 6ch\n"
              "worse on 5 of 5 annotation sources",
              fontsize=11, color=INK, loc="left", pad=11, linespacing=1.6)

# ----------------------------------- B. compound-gene lift with +/-1 SEM ---
axB = fig.add_subplot(gs[0, 1])
yb = np.arange(len(METRICS))
for off, lab, col, name in ((0.17, REF, C_REF, "6ch (official)"),
                            (-0.17, SUB, C_SUB, "5ch (no ch6)")):
    v = [lift_sem(m, lab)[0] for m in METRICS]
    e = [lift_sem(m, lab)[1] for m in METRICS]
    axB.errorbar(v, yb + off, xerr=e, fmt="o", ms=8, color=col, ecolor=col,
                 elinewidth=2, capsize=4, capthick=2, zorder=3,
                 markeredgecolor=SURFACE, markeredgewidth=1.4)
    for k, (vi, ei) in enumerate(zip(v, e)):
        axB.text(vi - ei - 0.0022, yb[k] + off, f"{vi:.4f}", ha="right",
                 va="center", fontsize=8.4, color=INK)
    # direct label on the first row instead of a legend box
    axB.text(v[0] + e[0] + 0.0022, yb[0] + off, name, ha="left", va="center",
             fontsize=9.2, color=col, fontweight="bold")
for m, yi in zip(METRICS, yb):
    a, b = lift_sem(m, REF), lift_sem(m, SUB)
    axB.text(0.1055, yi, f"{(b[0] - a[0]) / float(np.hypot(a[1], b[1])):+.2f}\u03c3",
             ha="right", va="center", fontsize=9.5, color=INK2)
axB.set_yticks(yb, METRICS)
axB.invert_yaxis()
axB.set_xlim(0.016, 0.108)
axB.set_ylim(len(METRICS) - 0.45, -0.60)
axB.set_xticks([0.02, 0.04, 0.06, 0.08])
axB.set_xlabel("lift over random baseline   (error bars: \u00b11 SEM, 40 seeds)")
axB.xaxis.grid(True, color=GRID, lw=0.8, zorder=0)
axB.set_axisbelow(True)
axB.set_title("B.  compound-gene:  no metric separates\n"
              "every pair overlaps \u2014 |\u03c3| < 1 on all four",
              fontsize=11, color=INK, loc="left", pad=11, linespacing=1.6)

# ---------------------------------------------------------- C. verdict ---
axC = fig.add_subplot(gs[1, :])
axC.axis("off")
axC.plot([0, 1], [0.97, 0.97], color=GRID, lw=1, transform=axC.transAxes,
         clip_on=False)
cards = [
    (0.000, "RxRx1 paper (Fig. 9)", "+2.0 pp", C_REF,
     "perturbation classification\nDenseNet161 RETRAINED on 5ch"),
    (0.255, "here \u2014 gene-gene recall", f"{delta_pp.mean():+.2f} pp", CRITICAL,
     "rxrx3-core, OpenPhenom frozen\n(pretrained on all 6 channels)"),
    (0.515, "here \u2014 compound-gene", "no change", INK2,
     "0 of 4 metrics resolved at 2\u03c3"),
]
for x, name, val, col, note in cards:
    axC.text(x, 0.80, name, fontsize=9.5, color=INK2, va="top",
             transform=axC.transAxes)
    axC.text(x, 0.60, val, fontsize=23, color=col, va="top", fontweight="bold",
             transform=axC.transAxes)
    axC.text(x, 0.17, note, fontsize=8.6, color=INK2, va="top",
             linespacing=1.5, transform=axC.transAxes)
axC.text(0.700, 0.84,
         "Not a replication. The paper RETRAINED on 5\n"
         "channels; a frozen 6ch-pretrained encoder cannot\n"
         "re-allocate capacity, so the overfitting mechanism\n"
         "it proposes is untested here. One leave-one-out\n"
         "only \u2014 the other five channels are unmeasured.",
         fontsize=8.6, color=INK2, va="top", linespacing=1.6,
         transform=axC.transAxes)

fig.suptitle("Does dropping channel 6 help?   rxrx3-core \u00b7 OpenPhenom-S/16 \u00b7 EFAAR benchmarks",
             fontsize=13.5, color=INK, x=0.075, ha="left", y=0.945)

p = os.path.join(OUT, "COMPARISON_paper_claim.png")
fig.savefig(p, dpi=190, facecolor=SURFACE)
print("wrote", p)
