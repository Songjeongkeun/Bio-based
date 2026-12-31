"""Test the RxRx1 paper's Figure 9 claim on rxrx3-core.

Claim (arXiv 2301.05768, Sec. 5.6): dropping Channel 6 IMPROVES perturbation
classification -- "Using all but Channel 6 exceeds the baseline by 2 percentage
points" -- and Shapley values rank ch6 least important.

Here we score the same channel subset (ch1-5) against the full 6-channel
baseline, but on rxrx3-core with OpenPhenom and the EFAAR benchmarks.

Recall is a single deterministic number with no error bars, so we report the
integer hit counts behind it and run a two-sided sign test across the five
annotation sources. Compound-gene lift has 40 seeds, so we report SEM and the
difference in SEM units.
"""
import os

import numpy as np
import pandas as pd
from scipy import stats

OUT = r"D:\KDT\기반바이오\rxrx3_1ch\out"
REF, SUB = "official6ch", "ch12345"


def load(kind, labels):
    return pd.concat([pd.read_csv(os.path.join(OUT, f"{l}_{kind}.csv")) for l in labels])


print("=" * 72)
print("CLAIM 1 -- does dropping ch6 improve gene-gene recall?")
print("=" * 72)

rec = load("recall", [REF, SUB])
rcol = next(c for c in rec.columns if c.startswith("recall_"))
piv = rec.pivot_table(index="source", columns="label", values=rcol)
n = rec.groupby("source").query_distribution_size.first()

tab = pd.DataFrame({
    "pairs": n,
    "hits_6ch": (piv[REF] * n).round().astype(int),
    "hits_5ch": (piv[SUB] * n).round().astype(int),
})
tab["delta"] = tab.hits_5ch - tab.hits_6ch
tab["recall_6ch"] = piv[REF].round(4)
tab["recall_5ch"] = piv[SUB].round(4)
tab["pct_pt"] = ((piv[SUB] - piv[REF]) * 100).round(2)
print(tab.to_string())

wins = int((tab.delta > 0).sum())
losses = int((tab.delta < 0).sum())
p = stats.binomtest(wins, wins + losses, 0.5).pvalue
print(f"\n  5ch better on {wins}/{wins + losses} sources, worse on {losses}")
print(f"  two-sided sign test p = {p:.4f}")
print(f"  total hits: 6ch {tab.hits_6ch.sum()}, 5ch {tab.hits_5ch.sum()} "
      f"({tab.delta.sum():+d})")
print("  NOTE: sources share gene pairs, so they are not independent; the")
print("        sign test overstates confidence. Direction is the real signal.")

print()
print("=" * 72)
print("CLAIM 2 -- compound-gene, with seed-to-seed error")
print("=" * 72)

cg = load("compound_gene_summary", [REF, SUB])
cg = cg[cg.concentration.astype(str) == "max"]
rows = []
for m, g in cg.groupby("metric"):
    g = g.set_index("label")
    if REF not in g.index or SUB not in g.index:
        continue
    a, b = g.loc[REF], g.loc[SUB]
    nseed = int(a.get("n_seeds", 40))
    sem_a, sem_b = a["score_std"] / np.sqrt(nseed), b["score_std"] / np.sqrt(nseed)
    sem_d = float(np.hypot(sem_a, sem_b))
    d = float(b["lift_over_baseline"] - a["lift_over_baseline"])
    rows.append({
        "metric": m, "lift_6ch": a["lift_over_baseline"], "lift_5ch": b["lift_over_baseline"],
        "diff": d, "sem_diff": sem_d, "sigma": d / sem_d if sem_d else np.nan,
    })
res = pd.DataFrame(rows).set_index("metric")
print(res.round(5).to_string())
print("\n  |sigma| < 2  =>  difference is inside the noise; treat as a tie.")
sig = res[res.sigma.abs() >= 2]
print(f"  metrics resolved at >=2 sigma: {list(sig.index) if len(sig) else 'NONE'}")

print()
print("=" * 72)
print("VERDICT vs the paper")
print("=" * 72)
print(f"  paper (RxRx1, perturbation classification): drop ch6 -> +2 pct pt")
print(f"  here  (rxrx3-core, gene-gene recall)      : drop ch6 -> "
      f"{tab.pct_pt.mean():+.2f} pct pt mean, worse on {losses}/5 sources")
print(f"  here  (rxrx3-core, compound-gene)         : "
      f"{'tie, no metric resolved' if not len(sig) else 'see above'}")
