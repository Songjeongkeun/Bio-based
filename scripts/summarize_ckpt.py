"""Build the compound-gene summary from the per-seed checkpoint CSV.

Lets us stop the 100-seed loop early and still produce a valid summary from
whatever seeds completed. Uses the same summarise() as run_benchmark.py.
"""
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run_benchmark import OUTDIR, summarise  # noqa: E402

for label in sys.argv[1:]:
    ckpt = os.path.join(OUTDIR, f"{label}_compound_gene_seeds.csv")
    if not os.path.exists(ckpt):
        print(f"[{label}] no checkpoint at {ckpt}")
        continue
    cg = pd.read_csv(ckpt)
    # a seed may be half-written if the process was killed mid-append: drop it
    counts = cg.groupby("seed").size()
    full = counts[counts == counts.max()].index
    dropped = sorted(set(counts.index) - set(full))
    cg = cg[cg.seed.isin(full)].copy()
    cg["concentration"] = cg["concentration"].astype(str)
    cg.insert(0, "label", label)

    n = cg.seed.nunique()
    print(f"\n[{label}] {n} complete seeds, {len(cg):,} rows"
          + (f" (dropped partial seed(s) {dropped})" if dropped else ""))

    summary = summarise(cg, label)
    summary["n_seeds"] = n
    out = os.path.join(OUTDIR, f"{label}_compound_gene_summary.csv")
    summary.to_csv(out, index=False)
    with pd.option_context("display.width", 220, "display.max_columns", 50):
        print(summary.to_string(index=False))
    print(f"-> {out}")
