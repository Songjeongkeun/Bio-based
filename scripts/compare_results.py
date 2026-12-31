"""
Compare benchmark scores across single-channel embeddings and the official
6-channel baseline. Tolerates labels that have not finished yet.

    python scripts/compare_results.py
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

OUT = r"D:\KDT\기반바이오\rxrx3_1ch\out"
REF = "official6ch"
CHANNELS = [f"ch{i}" for i in range(1, 7)]
# Leave-one-out subsets (currently only the ch6-dropped one has been run).
# This is the configuration the RxRx1 paper's Figure 9 claims beats the full
# 6-channel baseline, so it sits next to the reference, not among the singles.
SUBSETS = ["ch12345"]
LABELS = [REF] + SUBSETS + CHANNELS
PRETTY = {
    REF: "6ch (official)",
    "ch12345": "5ch (no ch6)",
    **{f"ch{i}": f"ch{i}" for i in range(1, 7)},
}
# Columns drawn as bars: the leave-one-out subset first, then the singles.
PLOT_COLS = SUBSETS + CHANNELS

MAX_KEY = "max"          # compound_gene_benchmark's across-concentration aggregate


def load(kind):
    parts, missing = [], []
    for lab in LABELS:
        p = os.path.join(OUT, f"{lab}_{kind}.csv")
        if os.path.exists(p):
            parts.append(pd.read_csv(p))
        else:
            missing.append(lab)
    if missing:
        print(f"  (not yet available for {kind}: {', '.join(missing)})")
    return pd.concat(parts, ignore_index=True) if parts else None


def present(df):
    return [l for l in LABELS if l in set(df.label)]


def heatmap(ax, mat, row_labels, col_labels, title, fmt="{:.0f}", vmin=60, vmax=110):
    im = ax.imshow(mat, cmap="RdYlGn", vmin=vmin, vmax=vmax, aspect="auto")
    ax.set_xticks(range(len(col_labels)), col_labels)
    ax.set_yticks(range(len(row_labels)), row_labels)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            v = mat[i, j]
            if np.isfinite(v):
                ax.text(j, i, fmt.format(v), ha="center", va="center", fontsize=8.5,
                        color="black")
    ax.set_title(title, pad=10)
    return im


# ---------------------------------------------------- 1. gene-gene recall ---
print("=" * 78)
print("KNOWN-RELATIONSHIP RECALL -- CRISPR gene-gene")
print("=" * 78)
rec = load("recall")
if rec is not None:
    rcol = [c for c in rec.columns if c.startswith("recall_")][0]
    cols = present(rec)
    piv = rec.pivot_table(index="source", columns="label", values=rcol).reindex(columns=cols)
    print(f"\n--- raw recall ({rcol}) ---")
    print(piv.round(4).to_string())

    if REF in piv.columns:
        ret = piv[[c for c in PLOT_COLS if c in piv.columns]].div(piv[REF], axis=0) * 100
        print("\n--- % of 6-channel recall retained ---")
        print(ret.round(1).to_string())
        ret.to_csv(os.path.join(OUT, "COMPARISON_recall_retained.csv"))
    piv.to_csv(os.path.join(OUT, "COMPARISON_recall.csv"))

    chcols = [c for c in PLOT_COLS if c in piv.columns]
    fig, axes = plt.subplots(1, 2, figsize=(15, 4.6),
                             gridspec_kw={"width_ratios": [1.45, 1]})
    # left: grouped bars with the 6-channel reference drawn as a tick per group
    piv[chcols].plot.bar(ax=axes[0], rot=0, width=0.8, edgecolor="white", linewidth=0.6,
                         colormap="viridis")
    if REF in piv.columns:
        for i, src in enumerate(piv.index):
            axes[0].hlines(piv.loc[src, REF], i - 0.45, i + 0.45,
                           color="crimson", lw=2.2, zorder=5)
        axes[0].plot([], [], color="crimson", lw=2.2, label="6ch (official)")
    axes[0].set_ylabel(f"recall ({rcol})")
    axes[0].set_xlabel("")
    axes[0].axhline(0.10, ls=":", color="#555", lw=1.2)
    axes[0].text(0.01, 0.105, "random ≈ 0.10", fontsize=8, color="#555",
                 transform=axes[0].get_yaxis_transform())
    axes[0].legend(frameon=False, fontsize=8, ncol=4)
    axes[0].grid(axis="y", alpha=0.25)
    axes[0].set_axisbelow(True)
    axes[0].set_title("recall by source and channel", pad=10)
    # right: retention heatmap
    if REF in piv.columns and chcols:
        im = heatmap(axes[1], ret[chcols].values, list(ret.index), chcols,
                     "% of 6-channel recall retained")
        fig.colorbar(im, ax=axes[1], fraction=0.045)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, "COMPARISON_recall.png"), dpi=150, bbox_inches="tight")
    plt.close()

# ----------------------------------------------- 2. compound-gene metrics ---
print("\n" + "=" * 78)
print("COMPOUND-GENE BENCHMARK")
print("=" * 78)
cg = load("compound_gene_summary")
if cg is not None:
    cg["concentration"] = cg["concentration"].astype(str)
    cols = present(cg)
    nseed = sorted(cg.n_seeds.unique()) if "n_seeds" in cg.columns else ["?"]
    print(f"seeds per label: {nseed}")

    metrics = list(cg.metric.unique())
    rows = []
    for metric in metrics:
        sub = cg[(cg.metric == metric) & (cg.concentration == MAX_KEY)]
        if sub.empty:
            continue
        s = sub.set_index("label").reindex(cols)
        base = s.baseline_mean.mean()
        t = pd.DataFrame({
            "score": s.score_mean,
            "std": s.score_std,
            "baseline": s.baseline_mean,
            "lift": s.score_mean - s.baseline_mean,
        })
        if REF in t.index and np.isfinite(t.loc[REF, "lift"]) and t.loc[REF, "lift"] != 0:
            t["lift_retained_%"] = t["lift"] / t.loc[REF, "lift"] * 100
        t.insert(0, "metric", metric)
        rows.append(t)
        print(f"\n--- {metric} (concentration = '{MAX_KEY}') ---")
        print(t.round(4).to_string())
    if rows:
        allt = pd.concat(rows)
        allt.to_csv(os.path.join(OUT, "COMPARISON_cg_max.csv"))

        # lift over random baseline, per channel, one panel per metric
        chcols = [c for c in PLOT_COLS if c in cols]
        fig, axes = plt.subplots(1, len(rows), figsize=(4.2 * len(rows), 4.3), squeeze=False)
        for ax, t in zip(axes[0], rows):
            m = t["metric"].iloc[0]
            v = t.loc[chcols, "lift"] if chcols else pd.Series(dtype=float)
            ax.bar(range(len(v)), v.values, color="#4c78a8", edgecolor="white")
            ax.set_xticks(range(len(v)), list(v.index))
            if REF in t.index:
                ax.axhline(t.loc[REF, "lift"], color="crimson", lw=2,
                           label="6ch (official)")
                ax.legend(frameon=False, fontsize=8)
            ax.axhline(0, color="#555", lw=1)
            ax.set_title(m, fontsize=10)
            ax.grid(axis="y", alpha=0.25)
            ax.set_axisbelow(True)
        axes[0][0].set_ylabel("lift over random baseline")
        fig.suptitle(f"compound-gene: signal above random (concentration='{MAX_KEY}', "
                     f"{nseed[0]} seeds)", y=1.03)
        plt.tight_layout()
        plt.savefig(os.path.join(OUT, "COMPARISON_compound_gene.png"),
                    dpi=150, bbox_inches="tight")
        plt.close()
    cg.to_csv(os.path.join(OUT, "COMPARISON_compound_gene.csv"), index=False)

print(f"\nwrote comparison tables and PNGs to {OUT}")
