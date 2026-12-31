"""Paired comparison of two models on the SAME gene subsets.

Why this exists
---------------
`bootstrap.summarize` reports a *marginal* spread: how much one model's recall
moves when you resample the gene set. Comparing two models by asking whether
their gap exceeds those marginal sds is the wrong test, and it is wrong in the
conservative direction -- both models are scored on one and the same gene map,
so a subset that happens to be easy is easy for both, and that shared component
cancels in the difference. The marginal sd keeps it.

`subsample_recall` draws its subsets from `default_rng(BOOTSTRAP_SEED)` and
`rng.choice(len(gene_map), ...)`, so for two models with the same number of
genes in the same order, replicate *i* is literally the same gene set. That
makes the per-replicate recalls paired, and the honest statistic is the spread
of the *difference* across replicates.

The gene order is asserted, not assumed: if the two maps ever disagree the
pairing is meaningless, and this refuses rather than printing a tighter number.

Per-replicate recalls are cached under results/boot/, because the alignment
step in front of them costs minutes (TVN on 1024 dims costs more than ten).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from . import config as cfg
from .bootstrap import subsample_recall
from .contract import load_embeddings, load_metadata, merge
from .pipeline import align, build_gene_map, recall_dict, score

CACHE_DIR = cfg.RESULTS_DIR / "boot"


def _tag(name: str, alignment: str, agg: str) -> str:
    safe = "".join(c if c.isalnum() or c in "-_" else "_" for c in name)
    return f"{safe}__{alignment}__{agg}"


def per_replicate(
    emb: str | Path,
    name: str,
    alignment: str = cfg.PRIMARY_ALIGN,
    agg: str = cfg.PRIMARY_AGG,
    *,
    refresh: bool = False,
) -> tuple[pd.DataFrame, list[str], float]:
    """Recall per (replicate, source), the gene order, and the full-map recall.

    Cached. Returns the point estimate too, so the caller never has to re-derive
    it from a different code path than the replicates came from.
    """
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    tag = _tag(name, alignment, agg)
    boot_path = CACHE_DIR / f"{tag}.parquet"
    side_path = CACHE_DIR / f"{tag}.json"

    if not refresh and boot_path.exists() and side_path.exists():
        side = json.loads(side_path.read_text(encoding="utf-8"))
        print(f"  cache hit: {boot_path.name}")
        return pd.read_parquet(boot_path), side["genes"], side["point"]

    print(f"  computing {tag} ...", flush=True)
    merged = merge(load_metadata(), load_embeddings(emb, name=name), name=name)
    aligned, notes = align(merged, alignment)
    for n in notes:
        print(f"    note: {n}")
    gene_map = build_gene_map(aligned, agg)
    genes = gene_map[cfg.PERT_COL].tolist()
    point = recall_dict(score(gene_map))
    boot = subsample_recall(gene_map, progress=True)

    boot.to_parquet(boot_path, index=False)
    side_path.write_text(
        json.dumps({"genes": genes, "point": point, "notes": notes}, indent=2),
        encoding="utf-8",
    )
    return boot, genes, point


def paired(
    a: tuple[pd.DataFrame, list[str], dict],
    b: tuple[pd.DataFrame, list[str], dict],
    label_a: str,
    label_b: str,
) -> pd.DataFrame:
    """Per-source delta with the spread of the paired difference."""
    boot_a, genes_a, point_a = a
    boot_b, genes_b, point_b = b
    if genes_a != genes_b:
        raise SystemExit(
            f"gene maps differ between {label_a} and {label_b} "
            f"({len(genes_a)} vs {len(genes_b)} rows); the replicates are not "
            "paired and no difference computed from them would mean anything."
        )

    m = boot_a.merge(boot_b, on=["replicate", "source"], suffixes=("_a", "_b"))
    ma, mb = f"{cfg.PRIMARY_METRIC}_a", f"{cfg.PRIMARY_METRIC}_b"
    m["delta"] = m[ma] - m[mb]

    rows = []
    for src, g in m.groupby("source"):
        d = g["delta"].to_numpy()
        sd = d.std(ddof=1)
        pt = point_a[src] - point_b[src]
        rows.append({
            "source": src,
            label_a: point_a[src],
            label_b: point_b[src],
            "delta": pt,
            "sd_paired": sd,
            "sd_marg_a": g[ma].std(ddof=1),
            "sd_marg_b": g[mb].std(ddof=1),
            "delta_over_sd": pt / sd if sd > 0 else float("nan"),
            "win_frac": float((d > 0).mean()),
            "n_rep": len(d),
        })
    order = {s: i for i, s in enumerate(cfg.ALL_SOURCES)}
    return pd.DataFrame(rows).sort_values("source", key=lambda c: c.map(order)).reset_index(drop=True)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="harness.paired", description=__doc__,
                               formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--a-emb", required=True)
    p.add_argument("--a-name", required=True)
    p.add_argument("--b-emb", required=True)
    p.add_argument("--b-name", required=True)
    p.add_argument("--align", default=cfg.PRIMARY_ALIGN)
    p.add_argument("--agg", default=cfg.PRIMARY_AGG)
    p.add_argument("--refresh", action="store_true", help="ignore the cache")
    p.add_argument("--csv", help="also write the table here")
    args = p.parse_args(argv)

    a = per_replicate(args.a_emb, args.a_name, args.align, args.agg, refresh=args.refresh)
    b = per_replicate(args.b_emb, args.b_name, args.align, args.agg, refresh=args.refresh)
    table = paired(a, b, args.a_name, args.b_name)

    print(f"\npaired on {len(a[1])} genes, {cfg.BOOTSTRAP_N} subsets at "
          f"{cfg.BOOTSTRAP_FRAC:.0%}  ({args.align} + {args.agg})")
    with pd.option_context("display.float_format", lambda v: f"{v:8.3f}", "display.width", 200):
        print(table.to_string(index=False))
    if args.csv:
        table.to_csv(args.csv, index=False)
        print(f"\nwrote {args.csv}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
