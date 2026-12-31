"""Condense the sweep into one headline table: average retention per channel."""
import os

import pandas as pd

OUT = r"D:\KDT\기반바이오\rxrx3_1ch\out"
CH = ["ch12345"] + [f"ch{i}" for i in range(1, 7)]

ret = pd.read_csv(os.path.join(OUT, "COMPARISON_recall_retained.csv"), index_col=0)
cg = pd.read_csv(os.path.join(OUT, "COMPARISON_cg_max.csv"), index_col=0)

recall_avg = ret[CH].mean().round(1)
recall_excl_reactome = ret.drop(index="Reactome")[CH].mean().round(1)

cgp = cg.pivot_table(index=cg.index, columns="metric", values="lift_retained_%")
cg_avg = cgp.loc[CH].mean(axis=1).round(1)

tbl = pd.DataFrame({
    "recall_avg_%": recall_avg,
    "recall_excl_Reactome_%": recall_excl_reactome,
    "compound_gene_avg_%": cg_avg,
})
tbl["overall_%"] = tbl[["recall_avg_%", "compound_gene_avg_%"]].mean(axis=1).round(1)
tbl = tbl.sort_values("overall_%", ascending=False)

print("=== average % of 6-channel performance retained, per single channel ===")
print(tbl.to_string())
tbl.to_csv(os.path.join(OUT, "COMPARISON_headline.csv"))

print("\n=== Reactome recall counts (recall x 569 relationships) ===")
raw = pd.read_csv(os.path.join(OUT, "COMPARISON_recall.csv"), index_col=0)
print((raw.loc["Reactome"] * 569).round(1).to_string())

print("\n=== seed-to-seed SEM (std / sqrt(40)) for compound-gene lift ===")
sem = (cg["std"] / (40 ** 0.5))
print(cg.assign(SEM=sem.round(4))[["metric", "lift", "SEM"]].to_string())
