"""Figure (Korean labels): does dropping channel 6 help, as the RxRx1 paper says?

Same data and same form choices as plot_paper_claim.py, relabelled in Korean.
Numbers are read from the benchmark CSVs, never hard-coded, so the figure
cannot drift from the results.

Font: Malgun Gothic (the Windows UI sans). axes.unicode_minus is turned off
because that face has no U+2212 glyph -- without this, every negative tick
would render as a tofu box.
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

OUT = r"D:\KDT\기반바이오\rxrx3_1ch\out"
REF, SUB = "official6ch", "ch12345"

C_REF, C_SUB = "#257de0", "#f47230"      # validated categorical slots 1 & 2
CRITICAL = "#dc3c3d"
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


def load(kind, labels):
    return pd.concat([pd.read_csv(os.path.join(OUT, f"{l}_{kind}.csv")) for l in labels])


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


fig = plt.figure(figsize=(13.6, 6.2))
gs = fig.add_gridspec(2, 2, height_ratios=[1, 0.42], width_ratios=[1, 1.12],
                      wspace=0.30, hspace=0.48,
                      left=0.078, right=0.975, top=0.785, bottom=0.045)

# --------------------------------------------- A. 소스별 recall 변화량 ---
axA = fig.add_subplot(gs[0, 0])
y = np.arange(len(delta_pp))
axA.barh(y, delta_pp.values, height=0.58, color=CRITICAL, zorder=3)
axA.axvline(0, color=BASE, lw=1.2, zorder=4)
axA.set_yticks(y, delta_pp.index)
axA.invert_yaxis()
axA.set_xlabel("recall 변화량 (%p)")
axA.set_xlim(-2.15, 1.75)
axA.xaxis.grid(True, color=GRID, lw=0.8, zorder=0)
axA.set_axisbelow(True)
for i, (src, v) in enumerate(delta_pp.items()):
    axA.text(0.09, i, f"{v:+.2f} %p    (적중 {int(dhits[src]):+d}개)",
             ha="left", va="center", fontsize=9.5, color=INK)
axA.set_title("A.  유전자-유전자 recall :  5채널(ch6 제외) - 6채널\n"
              "5개 소스 전부에서 하락",
              fontsize=11.5, color=INK, loc="left", pad=11, linespacing=1.7)

# ------------------------------------ B. 화합물-유전자 lift, ±1 SEM ---
axB = fig.add_subplot(gs[0, 1])
yb = np.arange(len(METRICS))
for off, lab, col, name in ((0.17, REF, C_REF, "6채널 (공식)"),
                            (-0.17, SUB, C_SUB, "5채널 (ch6 제외)")):
    v = [lift_sem(m, lab)[0] for m in METRICS]
    e = [lift_sem(m, lab)[1] for m in METRICS]
    axB.errorbar(v, yb + off, xerr=e, fmt="o", ms=8, color=col, ecolor=col,
                 elinewidth=2, capsize=4, capthick=2, zorder=3,
                 markeredgecolor=SURFACE, markeredgewidth=1.4)
    for k, (vi, ei) in enumerate(zip(v, e)):
        axB.text(vi - ei - 0.0022, yb[k] + off, f"{vi:.4f}", ha="right",
                 va="center", fontsize=8.6, color=INK)
    # 범례 대신 첫 행에 직접 라벨
    axB.text(v[0] + e[0] + 0.0024, yb[0] + off, name, ha="left", va="center",
             fontsize=9.5, color=col, fontweight="bold")
for m, yi in zip(METRICS, yb):
    a, b = lift_sem(m, REF), lift_sem(m, SUB)
    axB.text(0.1065, yi, f"{(b[0] - a[0]) / float(np.hypot(a[1], b[1])):+.2f}σ",
             ha="right", va="center", fontsize=10, color=INK2)
axB.set_yticks(yb, METRICS)
axB.invert_yaxis()
axB.set_xlim(0.016, 0.109)
axB.set_ylim(len(METRICS) - 0.45, -0.60)
axB.set_xticks([0.02, 0.04, 0.06, 0.08])
axB.set_xlabel("랜덤 대비 상승폭   (오차막대: ±1 SEM, 40 seed)")
axB.xaxis.grid(True, color=GRID, lw=0.8, zorder=0)
axB.set_axisbelow(True)
axB.set_title("B.  화합물-유전자 :  구분되는 지표 없음\n"
              "네 쌍 모두 오차막대가 겹침 - |σ| < 1",
              fontsize=11.5, color=INK, loc="left", pad=11, linespacing=1.7)

# ------------------------------------------------------- C. 논문 대조 ---
axC = fig.add_subplot(gs[1, :])
axC.axis("off")
axC.plot([0, 1], [0.99, 0.99], color=GRID, lw=1, transform=axC.transAxes,
         clip_on=False)
cards = [
    (0.000, "RxRx1 논문 (Fig. 9)", "+2.0 %p", C_REF,
     "perturbation 분류 정확도\nDenseNet161을 5채널로 재학습"),
    (0.250, "이번 측정 - recall", f"{delta_pp.mean():+.2f} %p", CRITICAL,
     "rxrx3-core, OpenPhenom 고정\n(6채널로 사전학습된 모델)"),
    (0.495, "이번 측정 - 화합물-유전자", "차이 없음", INK2,
     "4개 지표 중 2σ를 넘긴 것 0개"),
]
for x, name, val, col, note in cards:
    axC.text(x, 0.82, name, fontsize=10, color=INK2, va="top",
             transform=axC.transAxes)
    axC.text(x, 0.61, val, fontsize=23, color=col, va="top", fontweight="bold",
             transform=axC.transAxes)
    axC.text(x, 0.15, note, fontsize=9, color=INK2, va="top",
             linespacing=1.6, transform=axC.transAxes)
axC.text(0.735, 0.86,
         "재현 실험이 아님. 논문은 5채널로 재학습했고,\n"
         "여기서는 6채널로 사전학습된 모델을 고정한 채\n"
         "입력만 줄였다. 용량을 재배분할 수 없으므로\n"
         "논문의 과적합 메커니즘은 검증되지 않았다.\n"
         "LOO 1개뿐 - 나머지 5개 채널은 미측정.",
         fontsize=9, color=INK2, va="top", linespacing=1.65,
         transform=axC.transAxes)

fig.suptitle("채널 6을 빼면 좋아지는가?    rxrx3-core · OpenPhenom-S/16 · EFAAR 벤치마크",
             fontsize=14, color=INK, x=0.078, ha="left", y=0.945)

p = os.path.join(OUT, "COMPARISON_paper_claim_ko.png")
fig.savefig(p, dpi=190, facecolor=SURFACE)
print("wrote", p)
