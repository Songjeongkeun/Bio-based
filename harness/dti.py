"""Compound-gene (drug-target interaction) benchmark, the second scoring axis.

The known-relationship recall in `run.py` asks one question: do two genes that
are annotated as related land near each other? This asks a different one: does
a compound land near the gene it is known to target? A model can be good at one
and not the other, and the RxRx3-core paper reports both, so a comparison that
reports only recall is reporting half the benchmark.

Same frozen path as everything else -- the embeddings parquet goes through the
identical merge, alignment and aggregation, and only the scoring function
changes. `build_full_map` is the aggregation `build_gene_map` already uses; it
just keeps the COMPOUND rows instead of dropping them, so a DTI row and a
recall row on the same embeddings cannot disagree about the map.

Why seeds, and why many of them
-------------------------------
Unlike `known_relationship_benchmark`, this one really is stochastic:
`BenchmarkConfig.random_seed` drives the negative sampling and the baseline
simulations, so one call is one draw. The prior channel sweep in `out/` used 40
seeds and resolved nothing at 2 sigma between two close arms. 100 seeds cuts
the standard error to 0.63x of that.

Checkpointing
-------------
One parquet shard per seed, written to a temp name and renamed, so an
interrupted run loses at most the seed in flight. A restart skips the shards
that are already there. The full inference run earlier in this project died at
hour two with nothing on disk; that is not repeated here.

    python -m harness.dti --emb data_raw/OpenPhenom_rxrx3_core_embeddings.parquet \
        --name OpenPhenom-S/16 --align tvn
    python -m harness.dti --emb ... --name ... --align tvn --seeds 20   # shorter
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import pandas as pd
from sklearn.utils import Bunch

from efaar_benchmarking.benchmarking import BenchmarkConfig, compound_gene_benchmark

from . import config as cfg
from .contract import feature_cols, load_embeddings, load_metadata, merge
from .pipeline import align, build_full_map

# The quantile set the prior sweep in out/ reported, kept so the new numbers
# sit in the same table as the old ones.
QUANTILES = [0.5, 0.75, 0.95]
N_SEEDS = 100

OUT_DIR = cfg.RESULTS_DIR / "dti"

# average_precision -> the name the prior sweep used, so the two are comparable
METRIC_NAMES = {
    "average_precision": "mean_AP",
    "auc_roc": "mean_AUROC",
    "ap_quantile_0.5": "median_AP",
    "ap_quantile_0.75": "upper_quantile_AP",
    "ap_quantile_0.95": "top_quantile_AP",
}


def _tag(name: str, alignment: str, agg: str) -> str:
    safe = "".join(c if c.isalnum() or c in "-_" else "_" for c in name)
    return f"{safe}__{alignment}__{agg}"


def _done_seeds(shard_dir: Path) -> set[int]:
    return {int(p.stem.split("_")[1]) for p in shard_dir.glob("seed_*.parquet")}


def run_seeds(map_data: Bunch, shard_dir: Path, n_seeds: int) -> None:
    shard_dir.mkdir(parents=True, exist_ok=True)
    done = _done_seeds(shard_dir)
    todo = [s for s in range(n_seeds) if s not in done]
    if done:
        print(f"  resuming: {len(done)} seeds already on disk, {len(todo)} to go")
    if not todo:
        return

    t0 = time.time()
    for i, seed in enumerate(todo, 1):
        res = compound_gene_benchmark(
            map_data,
            pert_col=cfg.PERT_COL,
            config=BenchmarkConfig(random_seed=seed, quantiles=QUANTILES),
        )
        # concentration mixes floats (0.0025 ...) with the string 'max', which
        # pyarrow refuses to infer a type for. Store it as text throughout.
        res = res.assign(seed=seed, concentration=res["concentration"].astype(str))
        tmp = shard_dir / f".tmp_seed_{seed:04d}.parquet"
        res.to_parquet(tmp, index=False)
        tmp.replace(shard_dir / f"seed_{seed:04d}.parquet")

        if i == 1 or i % 10 == 0 or i == len(todo):
            el = time.time() - t0
            rate = el / i
            print(f"  seed {i}/{len(todo)}  ({el/60:.1f} min, {rate:.1f} s/seed, "
                  f"ETA {(len(todo)-i)*rate/60:.0f} min)", flush=True)


def summarize(raw: pd.DataFrame) -> pd.DataFrame:
    """Per (metric, concentration): score and baseline across seeds, and the lift.

    The lift is the per-seed difference averaged, not the difference of the two
    averages -- score and baseline share a seed, so the pairing is real and
    throwing it away would widen the error for no reason.
    """
    rows = []
    for col, label in METRIC_NAMES.items():
        if col not in raw.columns:
            continue
        base = f"{col}_baseline"
        for conc, g in raw.groupby("concentration", dropna=False):
            d = g[col] - g[base]
            rows.append({
                "metric": label,
                "concentration": conc,
                "score_mean": g[col].mean(),
                "score_std": g[col].std(ddof=1),
                "baseline_mean": g[base].mean(),
                "lift": d.mean(),
                "lift_sem": d.std(ddof=1) / len(d) ** 0.5,
                "lift_over_sem": d.mean() / (d.std(ddof=1) / len(d) ** 0.5),
                "n_seeds": len(g),
            })
    return pd.DataFrame(rows)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="harness.dti", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--emb", required=True)
    p.add_argument("--name", required=True)
    p.add_argument("--align", default="tvn")
    p.add_argument("--agg", default=cfg.PRIMARY_AGG)
    p.add_argument("--seeds", type=int, default=N_SEEDS)
    args = p.parse_args(argv)

    tag = _tag(args.name, args.align, args.agg)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"model={args.name}  align={args.align}  agg={args.agg}  seeds={args.seeds}")

    t0 = time.time()
    merged = merge(load_metadata(), load_embeddings(args.emb, name=args.name), name=args.name)
    aligned, notes = align(merged, args.align)
    for n in notes:
        print(f"  note: {n}")
    full = build_full_map(aligned, args.agg)
    counts = full.perturbation_type.value_counts().to_dict()
    print(f"  map: {len(full):,} rows  {counts}  dim {len(feature_cols(full))}"
          f"   (align+map {(time.time()-t0)/60:.1f} min)", flush=True)

    fcols = feature_cols(full)
    mcols = [c for c in full.columns if c not in fcols]
    map_data = Bunch(
        metadata=full[mcols].reset_index(drop=True),
        features=full[fcols].reset_index(drop=True),
    )

    run_seeds(map_data, OUT_DIR / f"{tag}.seeds", args.seeds)

    shards = sorted((OUT_DIR / f"{tag}.seeds").glob("seed_*.parquet"))
    raw = pd.concat([pd.read_parquet(s) for s in shards], ignore_index=True)
    raw.insert(0, "model", args.name)
    raw.to_parquet(OUT_DIR / f"{tag}_seeds.parquet", index=False)

    summary = summarize(raw).assign(model=args.name, align=args.align, agg=args.agg)
    summary.to_csv(OUT_DIR / f"{tag}_summary.csv", index=False)

    (OUT_DIR / f"{tag}.json").write_text(json.dumps({
        "model": args.name, "align": args.align, "agg": args.agg,
        "seeds": args.seeds, "map_rows": int(len(full)),
        "perturbation_types": {k: int(v) for k, v in counts.items()},
        "dim": len(fcols), "quantiles": QUANTILES,
        "minutes": round((time.time() - t0) / 60, 1),
        "notes": notes,
    }, indent=2), encoding="utf-8")

    head = summary[summary.concentration == "max"].set_index("metric")
    print(f"\n=== {args.name} / {args.align} -- concentration 'max' ===")
    with pd.option_context("display.float_format", lambda v: f"{v:9.4f}", "display.width", 200):
        print(head[["score_mean", "baseline_mean", "lift", "lift_sem", "lift_over_sem"]].to_string())
    print(f"\ntotal {(time.time()-t0)/60:.1f} min -> {OUT_DIR / f'{tag}_summary.csv'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
