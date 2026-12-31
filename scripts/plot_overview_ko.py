"""One-glance overview: every channel configuration measured so far.

Left  : scorecard heatmap -- all 9 measures x 8 configurations, expressed as
        "% of the official 6-channel score retained". Diverging around 100,
        because the question each cell answers is "above or below baseline?".
        Arms are symmetric (100 +/- 60) so the colour cannot exaggerate one side.
Right : compound-gene mean_AP lift with +/-1 SEM, plus a +/-2 SEM band around the
        best single channel -- the honest answer to "can these be ranked?".

All numbers are read from the benchmark CSVs; nothing is hard-coded.
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

OUT = r"D:\KDT\기반바이오\rxrx3_1ch\out"
REF = "official6ch"
ORDER = [REF, "ch12345", "ch1", "ch2", "ch3", "ch4", "ch5", "ch6"]
PRETTY = {REF: "6채널 (공식) = 기준", "ch12345": "5채널 (ch6 제외)",
          **{f"ch{i}": f"ch{i} 단독" for i in range(1, 7)}}
RECALL_SRC = ["CORUM", "HuMAP", "Reactome", "SIGNOR", "StringDB"]
CG_METRICS = ["median_AP", "upper_quantile_AP", "mean_AP", "mean_AUROC"]

C_REF, C_SUB, C_SINGLE = "#257de0", "#f47230", "#6a4ce2"
INK, INK2 = "#191919", "#666666"
GRID, BASE, SURFACE = "#e7e7e7", "#c2c2c2", "#ffffff"

plt.rcParams.update({
    "font.family": ["Malgun Gothic", "Noto Sans KR", "sans-serif"],
    "axes.unicode_minus": False,
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
    "text.color": INK, "axes.labelcolor": INK2, "axes.edgecolor": BASE,
    "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False,
})


def load(kind):
    parts = []
    for l in ORDER:
        p = os.path.join(OUT, f"{l}_{kind}.csv")
        if os.path.exists(p):
            parts.append(pd.read_csv(p))
    return pd.concat(parts)


# ------------------------------------------------------------- assemble ---
rec = load("recall")
rcol = next(c for c in rec.columns if c.startswith("recall_"))
rpiv = rec.pivot_table(index="label", columns="source", values=rcol)
rret = (rpiv.div(rpiv.loc[REF], axis=1) * 100).reindex(ORDER)[RECALL_SRC]

cg = load("compound_gene_summary")
cg = cg[cg.concentration.astype(str) == "max"]
lift = cg.pivot_table(index="label", columns="metric", values="lift_over_baseline")
sem = (cg.assign(sem=cg.score_std / np.sqrt(cg.n_seeds))
         .pivot_table(index="label", columns="metric", values="sem"))
cret = (lift.div(lift.loc[REF], axis=1) * 100).reindex(ORDER)[CG_METRICS]

score = pd.concat([rret, cret], axis=1)
score["종합"] = (rret.mean(axis=1) + cret.mean(axis=1)) / 2

fig = plt.figure(figsize=(16.6, 6.8))
gs = fig.add_gridspec(1, 2, width_ratios=[1.62, 1], wspace=0.26,
                      left=0.105, right=0.975, top=0.755, bottom=0.215)

# ------------------------------------------------- A. scorecard heatmap ---
axA = fig.add_subplot(gs[0, 0])
cmap = LinearSegmentedColormap.from_list(
    "retain", ["#8f1b1c", "#dc3c3d", "#f3a9a9", "#efefef",
               "#a9c9f5", "#3f86dd", "#15529f"])
norm = TwoSlopeNorm(vmin=40, vcenter=100, vmax=160)
M = score.to_numpy(dtype=float)
axA.imshow(M, cmap=cmap, norm=norm, aspect="auto")

cols = RECALL_SRC + CG_METRICS + ["종합"]
axA.set_xticks(range(len(cols)), cols, rotation=32, ha="right", fontsize=9.5)
axA.set_yticks(range(len(ORDER)), [PRETTY[l] for l in ORDER], fontsize=10.5)
axA.tick_params(length=0)
for sp in axA.spines.values():
    sp.set_visible(False)

for i in range(M.shape[0]):
    for j in range(M.shape[1]):
        v = M[i, j]
        txt = f"{v:.1f}" if cols[j] == "종합" else f"{v:.0f}"
        axA.text(j, i, txt, ha="center", va="center", fontsize=10,
                 color="#ffffff" if abs(v - 100) > 38 else INK,
                 fontweight="bold" if cols[j] == "종합" else "normal")
# 2px surface gaps between cells
for j in range(M.shape[1] + 1):
    axA.axvline(j - 0.5, color=SURFACE, lw=2)
for i in range(M.shape[0] + 1):
    axA.axhline(i - 0.5, color=SURFACE, lw=2)
# block separators
for x in (4.5, 8.5):
    axA.axvline(x, color="#9c9c9c", lw=2.2)
axA.text(2.0, -1.03, "유전자-유전자 recall", ha="center", fontsize=10.5,
         color=INK2)
axA.text(6.5, -1.03, "화합물-유전자", ha="center", fontsize=10.5, color=INK2)
axA.set_xlim(-0.5, len(cols) - 0.5)

cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), ax=axA,
                  fraction=0.028, pad=0.015, ticks=[40, 70, 100, 130, 160])
cb.ax.tick_params(labelsize=9, length=0, colors=INK2)
cb.outline.set_visible(False)
cb.set_label("유지율 (%)", fontsize=9.5, color=INK2, labelpad=14)

axA.set_title("A.  6채널 기준 유지율 \u2014 모든 측정 한눈에\n"
              "빨강 = 6채널보다 나쁨,  회색 = 같음,  파랑 = 나음",
              fontsize=12, color=INK, loc="left", pad=30, linespacing=1.7)

# --------------------------- B. mean_AP lift, can these be ranked at all? ---
axB = fig.add_subplot(gs[0, 1])
order_b = list(ORDER)
yv = np.arange(len(order_b))
best_single = max([f"ch{i}" for i in range(1, 7)], key=lambda l: lift.loc[l, "mean_AP"])
bl, bs = lift.loc[best_single, "mean_AP"], sem.loc[best_single, "mean_AP"]
band = 2 * float(np.hypot(bs, sem["mean_AP"].drop(ORDER[:2]).mean()))
axB.axvspan(bl - band, bl + band, color="#f2a600", alpha=0.13, zorder=0)
axB.axvline(bl, color="#f2a600", lw=1.6, ls="--", zorder=1)

for k, lab in enumerate(order_b):
    col = C_REF if lab == REF else (C_SUB if lab == "ch12345" else C_SINGLE)
    v, e = lift.loc[lab, "mean_AP"], sem.loc[lab, "mean_AP"]
    axB.errorbar(v, k, xerr=e, fmt="o", ms=8.5, color=col, ecolor=col,
                 elinewidth=2, capsize=4, capthick=2, zorder=3,
                 markeredgecolor=SURFACE, markeredgewidth=1.4)
    axB.text(v + e + 0.0012, k, f"{v:.4f}", ha="left", va="center",
             fontsize=9, color=INK)

axB.set_yticks(yv, [PRETTY[l] for l in order_b], fontsize=10.5)
axB.set_xlim(0.021, 0.064)
axB.set_xlabel("화합물-유전자  mean_AP  랜덤 대비 상승폭\n(오차막대 ±1 SEM, 40 seed)",
               fontsize=10, linespacing=1.6)
axB.xaxis.grid(True, color=GRID, lw=0.8, zorder=0)
axB.set_axisbelow(True)
axB.tick_params(length=0)
axB.set_ylim(len(order_b) - 0.35, -0.80)
axB.text(bl, -0.58, f"{best_single} ±2σ 구간", ha="center", fontsize=9.5,
         color="#8a6400")
axB.set_title("B.  단독 채널끼리 순위를 매길 수 있는가?\n"
              f"노란 띠 안은 최고 단독 채널({best_single})과 구분 불가",
              fontsize=12, color=INK, loc="left", pad=30, linespacing=1.7)

fig.suptitle("채널 구성별 벤치마크 종합   ·   rxrx3-core 222,601 웰   ·   "
             "OpenPhenom-S/16   ·   EFAAR",
             fontsize=14.5, color=INK, x=0.105, ha="left", y=0.945)
fig.text(0.105, 0.030,
         "'종합' = 유전자-유전자 recall 5개 평균과 화합물-유전자 4개 평균의 "
         "산술평균.  recall에는 오차 추정이 없고(고정 seed 1회), "
         "화합물-유전자만 40 seed의 SEM을 갖는다.",
         fontsize=9, color=INK2)

p = os.path.join(OUT, "COMPARISON_overview_ko.png")
fig.savefig(p, dpi=185, facecolor=SURFACE)
print("wrote", p)
print(score.round(1).to_string())
