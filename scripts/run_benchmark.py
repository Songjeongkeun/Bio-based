"""
Run the official EFAAR RxRx3-core benchmark on an arbitrary embeddings parquet.

Faithful port of EFAAR_benchmarking/RxRx3-core_benchmarks/rxrx3_core_benchmarks_openphenom.ipynb
(cells 2-13), parameterised so the same code path scores both the official
6-channel OpenPhenom embeddings and our channel-1-only embeddings.

    python scripts/run_benchmark.py --emb out/OpenPhenom_ch1_...parquet --label ch1
    python scripts/run_benchmark.py --emb data_raw/OpenPhenom_rxrx3_core_embeddings.parquet --label official6ch

Note: compound_gene_benchmark returns a `concentration` column holding both
floats and the string 'max' (the across-concentration aggregate row), so it is
written as string. Per-seed results are checkpointed to CSV as they are
produced -- a failure in the final write must never discard an hour of compute.
"""

import argparse
import os
import time

import numpy as np
import pandas as pd
from sklearn.utils import Bunch

from efaar_benchmarking.benchmarking import (
    BenchmarkConfig,
    compound_gene_benchmark,
    known_relationship_benchmark,
)
from efaar_benchmarking.constants import COMPOUND_CONCENTRATIONS
from efaar_benchmarking.efaar import pca_centerscale_on_controls

ROOT = r"D:\KDT\기반바이오\rxrx3_1ch"
METADATA_CSV = os.path.join(ROOT, "data_raw", "metadata_rxrx3_core.csv")
OUTDIR = os.path.join(ROOT, "out")

PERT_COL = "perturbation"
BATCH_COL = "experiment_name"
CONTROL_KEY = "EMPTY_control"
RECALL_THR_PAIRS = [(0.05, 0.95)]


def build_map_data(emb_path: str):
    """metadata + embeddings -> perturbation-level map_data (notebook cells 2-9)."""
    meta = pd.read_csv(METADATA_CSV, low_memory=False)
    emb = pd.read_parquet(emb_path)

    # keep only the join key and the feature columns (our parquet also has `site`)
    fcols = [c for c in emb.columns if c.startswith("feature_")]
    if not fcols:
        raise SystemExit(f"no feature_* columns in {emb_path}")
    emb = emb[["well_id"] + fcols]
    print(f"  embeddings: {len(emb):,} rows x {len(fcols)} features, "
          f"{emb.well_id.nunique():,} unique wells")

    # cell 3: perturbation label
    meta[PERT_COL] = (
        meta["treatment"].fillna("").apply(lambda x: x.split("_")[0] if "_control" not in x else x)
    )

    # cell 6: average replicate rows (sites) per well, then join on well_id
    merged = meta.merge(emb.groupby("well_id").mean(), left_on="well_id", right_index=True)
    print(f"  merged: {len(merged):,} wells "
          f"({len(merged) / len(meta) * 100:.1f}% of {len(meta):,} metadata rows)")
    n_ctrl = int((merged[PERT_COL] == CONTROL_KEY).sum())
    print(f"  {CONTROL_KEY} wells for PCA/center-scale fit: {n_ctrl:,}")
    if n_ctrl == 0:
        raise SystemExit("no control wells after merge -- cannot fit the aligner")

    feature_columns = [c for c in merged.columns if c.startswith("feature_")]
    metadata_columns = [c for c in merged.columns if not c.startswith("feature_")]

    # cell 8: PCA + center-scale fit on controls, per experiment
    print("  fitting aligner (pca_centerscale_on_controls)...", flush=True)
    X = merged[feature_columns].astype(float).values
    Xa = pca_centerscale_on_controls(
        X, merged[metadata_columns], pert_col=PERT_COL, batch_col=BATCH_COL, control_key=CONTROL_KEY
    )
    assert merged[metadata_columns].shape[0] == Xa.shape[0]
    print(f"  aligned embeddings: {Xa.shape}")

    aligned = pd.concat(
        [
            merged[metadata_columns].copy().reset_index(),
            pd.DataFrame(Xa, columns=[f"feature_{i}" for i in range(Xa.shape[1])]),
        ],
        axis=1,
    )
    assert aligned.feature_0.isna().sum() == 0

    # cell 9: drop compound controls, aggregate to perturbation x concentration
    kept = aligned[
        ~((aligned["perturbation_type"] == "COMPOUND") & (aligned[PERT_COL].str.contains("_control")))
    ]
    agg = {c: "mean" for c in kept.columns if c.startswith("feature_")}
    map_data = (
        kept.groupby(["perturbation_type", PERT_COL, "concentration"], dropna=False)
        .agg(agg)
        .reset_index()
    )
    map_data = map_data[
        map_data.concentration.isin(COMPOUND_CONCENTRATIONS) | map_data.concentration.isna()
    ]
    assert map_data.feature_0.isna().sum() == 0

    fcols = [c for c in map_data.columns if c.startswith("feature_")]
    mcols = [c for c in map_data.columns if c not in fcols]
    print(f"  map_data: {len(map_data):,} perturbation rows "
          f"(CRISPR={int((map_data.perturbation_type == 'CRISPR').sum()):,}, "
          f"COMPOUND={int((map_data.perturbation_type == 'COMPOUND').sum()):,})")
    return map_data, fcols, mcols


def summarise(cg: pd.DataFrame, label: str) -> pd.DataFrame:
    """Notebook cell 13: mean/std per concentration for each headline metric."""
    specs = [
        ("ap_quantile_0.5", "median_AP"),
        ("ap_quantile_0.75", "upper_quantile_AP"),
        ("average_precision", "mean_AP"),
        ("auc_roc", "mean_AUROC"),
    ]
    parts = []
    for col, name in specs:
        if col not in cg.columns:
            print(f"  (skipping missing column {col})")
            continue
        base = f"{col}_baseline"
        aggs = {"score_mean": (col, "mean"), "score_std": (col, "std")}
        if base in cg.columns:
            aggs["baseline_mean"] = (base, "mean")
            aggs["baseline_std"] = (base, "std")
        g = cg.groupby("concentration", dropna=False).agg(**aggs).reset_index()
        if base not in cg.columns:
            g["baseline_mean"] = np.nan
            g["baseline_std"] = np.nan
        g.insert(0, "metric", name)
        parts.append(g)
    if not parts:
        raise SystemExit(f"no known metric columns found; got {list(cg.columns)}")
    summary = pd.concat(parts, ignore_index=True)
    summary.insert(0, "label", label)
    summary["lift_over_baseline"] = summary.score_mean - summary.baseline_mean
    summary["n_seeds"] = cg.seed.nunique()
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--emb", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--seeds", type=int, default=100)
    ap.add_argument("--skip-recall", action="store_true")
    args = ap.parse_args()

    os.makedirs(OUTDIR, exist_ok=True)
    t0 = time.time()
    print(f"[{args.label}] {args.emb}", flush=True)
    map_data, fcols, mcols = build_map_data(args.emb)

    # ---- cell 10: gene-gene known relationship recall (CRISPR only) ----
    recall_csv = os.path.join(OUTDIR, f"{args.label}_recall.csv")
    if args.skip_recall and os.path.exists(recall_csv):
        print(f"\n(reusing existing {os.path.basename(recall_csv)})")
        print(pd.read_csv(recall_csv).to_string(index=False))
    else:
        gene_only = map_data.query("perturbation_type == 'CRISPR'")
        print("\nComputing recall (known_relationship_benchmark, CRISPR only)...", flush=True)
        recall = known_relationship_benchmark(
            Bunch(metadata=gene_only[mcols], features=gene_only[fcols]),
            recall_thr_pairs=RECALL_THR_PAIRS,
            pert_col=PERT_COL,
            log_stats=True,
        ).copy()
        recall.insert(0, "label", args.label)
        recall.to_csv(recall_csv, index=False)
        print("\n=== KNOWN RELATIONSHIP RECALL ===")
        print(recall.to_string(index=False))

    # ---- cell 11: compound-gene zero-shot benchmark, checkpointed per seed ----
    ckpt = os.path.join(OUTDIR, f"{args.label}_compound_gene_seeds.csv")
    print(f"\nComputing compound-gene benchmark over {args.seeds} seeds...", flush=True)
    print(f"  checkpointing to {os.path.basename(ckpt)}", flush=True)
    if os.path.exists(ckpt):
        os.remove(ckpt)
    rows = []
    for seed in range(args.seeds):
        r = compound_gene_benchmark(
            Bunch(metadata=map_data[mcols], features=map_data[fcols]),
            check_random=False,
            config=BenchmarkConfig(random_seed=seed, quantiles=[0.5, 0.75, 0.95]),
        )
        r = r.copy()
        r["seed"] = seed
        r["concentration"] = r["concentration"].astype(str)   # mixed float / 'max'
        rows.append(r)
        r.to_csv(ckpt, mode="a", header=(seed == 0), index=False)   # crash-proof
        if (seed + 1) % 10 == 0:
            print(f"  seed {seed + 1}/{args.seeds}  ({(time.time() - t0) / 60:.1f} min)", flush=True)
    cg = pd.concat(rows, ignore_index=True)
    cg.insert(0, "label", args.label)
    print(f"  raw results: {cg.shape}, columns: {list(cg.columns)}")

    # ---- cell 13: summarise FIRST, so a raw-write hiccup cannot lose the run ----
    summary = summarise(cg, args.label)
    summary.to_csv(os.path.join(OUTDIR, f"{args.label}_compound_gene_summary.csv"), index=False)
    print("\n=== COMPOUND-GENE BENCHMARK (per concentration) ===")
    with pd.option_context("display.width", 200, "display.max_columns", 50):
        print(summary.to_string(index=False))

    try:
        cg.to_parquet(os.path.join(OUTDIR, f"{args.label}_compound_gene_raw.parquet"), index=False)
    except Exception as e:                                   # never fatal
        print(f"  (parquet write skipped: {e}; per-seed CSV checkpoint is intact)")

    print(f"\n[{args.label}] done in {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
