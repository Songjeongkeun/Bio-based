"""Render the DINO-BoC vs OpenPhenom comparison figures.

Every number is read from results/, never typed in here -- a figure that
disagrees with the results table is worse than no figure.
"""
import pathlib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import pandas as pd

OUT = pathlib.Path("results/figures"); OUT.mkdir(parents=True, exist_ok=True)

# --- design tokens (dataviz reference palette, light surface) -----------------
SURFACE   = "#ffffff"
INK       = "#191919"
INK2      = "#666666"
GRID      = "#e7e7e7"
AXIS      = "#c2c2c2"
C_OP      = "#f47230"   # categorical slot 2  -- OpenPhenom
C_B384    = "#6aabf1"   # blue step 300       -- BoC, 384 dims
C_B1024   = "#1b64be"   # blue step 550       -- BoC, 1024 dims
POS       = "#257de0"   # diverging cool pole -- BoC ahead
NEG       = "#ec4647"   # diverging warm pole -- BoC behind

plt.rcParams.update({
    "font.family": "Malgun Gothic",
    "axes.unicode_minus": False,
    "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE,
    "savefig.facecolor": SURFACE,
    "text.color": INK,
    "axes.labelcolor": INK2,
    "xtick.color": INK2,
    "ytick.color": INK2,
    "axes.edgecolor": AXIS,
    "font.size": 10,
})

LABEL = {"CORUM": "CORUM", "HuMAP": "hu.MAP", "Reactome": "Reactome",
         "SIGNOR": "SIGNOR", "StringDB": "StringDB"}
# rows ordered by the TVN-1024 effect: wins on top, losses at the bottom
ORDER = ["HuMAP", "CORUM", "StringDB", "Reactome", "SIGNOR"]
CP = {"CORUM": 0.361, "HuMAP": 0.444, "Reactome": 0.160, "StringDB": 0.330}

res = pd.read_csv("results/results.csv")
def point(model, config):
    s = res[(res.model == model) & (res.config == config)]
    return dict(zip(s.source, s["recall_0.05_0.95"]))

SERIES = [
    ("OpenPhenom-S/16", C_OP,    "OpenPhenom-S/16  (384차원)"),
    ("DINO-BoC (PCA-384)", C_B384, "DINO-BoC → PCA 384차원"),
    ("DINO-BoC", C_B1024,        "DINO-BoC  (1024차원)"),
]

# =============================================================================
# Figure 1 -- absolute recall, two alignments
# =============================================================================
fig, axes = plt.subplots(1, 2, figsize=(11.2, 5.6), sharey=True,
                         gridspec_kw={"wspace": 0.08})
fig.subplots_adjust(top=0.78, bottom=0.15, left=0.105, right=0.985)
for ax, (align, title) in zip(axes, [("pcacs+mean", "pcacs 정렬  (노트북 기본값)"),
                                     ("tvn+mean", "TVN 정렬")]):
    vals = {m: point(m, align) for m, _, _ in SERIES}
    for i, src in enumerate(ORDER):
        y = len(ORDER) - 1 - i
        xs = [vals[m][src] for m, _, _ in SERIES]
        ax.plot([min(xs), max(xs)], [y, y], color=GRID, lw=2,
                solid_capstyle="round", zorder=1)
        for (m, col, _), x in zip(SERIES, xs):
            ax.plot(x, y, "o", ms=9, color=col, mec=SURFACE, mew=2, zorder=3)
        if src in CP:
            ax.plot(CP[src], y, "|", ms=13, color=INK2, mew=1.6, zorder=2)
        # endpoints of the story get the number; the axis carries the rest
        lo_m = min(SERIES, key=lambda s: vals[s[0]][src])[0]
        ax.annotate(f"{vals['OpenPhenom-S/16'][src]:.3f}".lstrip("0"),
                    (vals["OpenPhenom-S/16"][src], y), textcoords="offset points",
                    xytext=(0, -17), ha="center", fontsize=8.5, color=INK2)
        ax.annotate(f"{vals['DINO-BoC'][src]:.3f}".lstrip("0"),
                    (vals["DINO-BoC"][src], y), textcoords="offset points",
                    xytext=(0, 11), ha="center", fontsize=9, color=INK,
                    fontweight="bold")
    ax.set_title(title, fontsize=11.5, color=INK, pad=12, loc="left")
    ax.set_xlim(0.09, 0.55)
    ax.set_ylim(-0.75, len(ORDER) - 0.25)
    ax.set_xticks([0.1, 0.2, 0.3, 0.4, 0.5])
    ax.xaxis.grid(True, color=GRID, lw=1)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(AXIS)
    ax.tick_params(length=0)

axes[0].set_yticks(range(len(ORDER)))
axes[0].set_yticklabels([LABEL[s] for s in reversed(ORDER)], fontsize=11, color=INK)

handles = [Line2D([], [], marker="o", ls="", ms=9, color=c, mec=SURFACE, mew=2, label=l)
           for _, c, l in SERIES]
handles.append(Line2D([], [], marker="|", ls="", ms=13, color=INK2, mew=1.6,
                      label="논문 CellProfiler 기준선"))
fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False,
           fontsize=9.5, bbox_to_anchor=(0.5, 0.0), labelcolor=INK2,
           handletextpad=0.5, columnspacing=1.8)
fig.text(0.062, 0.945, "RxRx3-core 알려진 관계 재현율  (recall 0.05–0.95, 222,601웰 전수)",
         fontsize=13.5, color=INK, ha="left", va="top")
fig.text(0.062, 0.878, "행은 TVN·1024차원에서의 DINO-BoC 우세 폭 순. 오른쪽일수록 좋다.",
         fontsize=9.5, color=INK2, ha="left", va="top")
fig.savefig(OUT / "fig1_recall.png", dpi=200)
print("wrote", OUT / "fig1_recall.png")
plt.close(fig)

# =============================================================================
# Figure 2 -- paired delta, alignment x dimension
# =============================================================================
PAIRS = [
    ("pcacs_boc384_vs_openphenom.csv",  "pcacs · 384차원"),
    ("pcacs_boc1024_vs_openphenom.csv", "pcacs · 1024차원"),
    ("tvn_boc384_vs_openphenom.csv",    "TVN · 384차원"),
    ("tvn_boc1024_vs_openphenom.csv",   "TVN · 1024차원"),
]
fig, axes = plt.subplots(2, 2, figsize=(11.2, 7.8), sharex=True, sharey=True,
                         gridspec_kw={"wspace": 0.10, "hspace": 0.30})
fig.subplots_adjust(top=0.835, bottom=0.10, left=0.105, right=0.985)
for ax, (fname, title) in zip(axes.ravel(), PAIRS):
    d = pd.read_csv(f"results/paired/{fname}").set_index("source")
    for i, src in enumerate(ORDER):
        y = len(ORDER) - 1 - i
        r = d.loc[src]
        delta, sd, win = r["delta"], r["sd_paired"], r["win_frac"]
        decisive = win >= 0.95 or win <= 0.05
        col = POS if delta > 0 else NEG
        ax.barh(y, delta, height=0.38, color=col,
                alpha=1.0 if decisive else 0.28, zorder=2)
        ax.errorbar(delta, y, xerr=sd, fmt="none", ecolor=INK2,
                    elinewidth=1.4, capsize=3.5, capthick=1.4, zorder=3)
        off = 7 if delta > 0 else -7
        ax.annotate(f"{delta:+.3f}".replace("0.", "."),
                    (delta + (sd + 0.001) * (1 if delta > 0 else -1), y),
                    textcoords="offset points", xytext=(off, 0),
                    ha="left" if delta > 0 else "right", va="center",
                    fontsize=9, color=INK if decisive else INK2,
                    fontweight="bold" if decisive else "normal")
    ax.axvline(0, color=AXIS, lw=1.2, zorder=4)
    ax.set_title(title, fontsize=11.5, color=INK, pad=10, loc="left")
    ax.set_xlim(-0.058, 0.082)
    ax.set_ylim(-0.7, len(ORDER) - 0.3)
    ax.set_xticks([-0.04, -0.02, 0, 0.02, 0.04, 0.06])
    ax.set_xticklabels([f"{v:+.2f}".replace("0.", ".") if v else "0"
                        for v in [-0.04, -0.02, 0, 0.02, 0.04, 0.06]])
    ax.xaxis.grid(True, color=GRID, lw=1)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left", "bottom"):
        ax.spines[side].set_visible(False)
    ax.tick_params(length=0)

for ax in axes[:, 0]:
    ax.set_yticks(range(len(ORDER)))
    ax.set_yticklabels([LABEL[s] for s in reversed(ORDER)], fontsize=11, color=INK)

handles = [
    plt.Rectangle((0, 0), 1, 1, color=POS, label="DINO-BoC 우세"),
    plt.Rectangle((0, 0), 1, 1, color=NEG, label="OpenPhenom 우세"),
    Line2D([], [], color=INK2, lw=1.4, label="±1 짝지은 sd"),
]
fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False,
           fontsize=9.5, bbox_to_anchor=(0.5, 0.0), labelcolor=INK2,
           handletextpad=0.6, columnspacing=2.2)
fig.text(0.062, 0.962, "같은 유전자 부분집합으로 짝지은 격차  (DINO-BoC - OpenPhenom)",
         fontsize=13.5, color=INK, ha="left", va="top")
fig.text(0.062, 0.915,
         "유전자 80%를 100번 재표집. 진한 색 = 100복제 중 95회 이상 한 방향으로 갈린 칸, 연한 색 = 판정 보류.",
         fontsize=9.5, color=INK2, ha="left", va="top")
fig.savefig(OUT / "fig2_delta.png", dpi=200)
print("wrote", OUT / "fig2_delta.png")
plt.close(fig)
