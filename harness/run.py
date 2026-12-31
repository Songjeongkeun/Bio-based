"""CLI for the frozen harness.

    python -m harness.run gates
    python -m harness.run score --emb data_raw/DINOBoC_rxrx3_core_embeddings.parquet --name DINO-BoC
    python -m harness.run score --emb ... --bootstrap
    python -m harness.run score --emb ... --align tvn --agg median --label "tvn+median"

Results are appended to results/results.csv so every row in the comparison
table can be traced back to a run.
"""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
from datetime import datetime, timezone

import pandas as pd

from . import config as cfg
from .bootstrap import subsample_recall, summarize
from .contract import describe, load_embeddings, load_metadata, merge
from .gates import check_all, gate_g0, gate_g1
from .pipeline import ALIGNERS, AGGREGATORS, run


RESULT_COLUMNS = [
    "model", "config", "align", "agg", "dim", "source", cfg.PRIMARY_METRIC,
    "sd", "lo2.5", "hi97.5", "in_paper_table", "openphenom_reference",
    "paper_cellprofiler", "timestamp", "efaar_commit", "python", "notes",
]


def _efaar_commit() -> str:
    try:
        out = subprocess.run(
            ["git", "-C", str(cfg.PROJECT_ROOT / "EFAAR_benchmarking"), "rev-parse", "--short", "HEAD"],
            capture_output=True, text=True, timeout=10,
        )
        return out.stdout.strip() or "unknown"
    except Exception:
        return "unknown"


def cmd_gates(args: argparse.Namespace) -> int:
    if args.only == "g0":
        ok, _ = gate_g0()
    elif args.only == "g1":
        ok, _ = gate_g1()
    else:
        check_all()
        ok = True
    return 0 if ok else 1


def cmd_score(args: argparse.Namespace) -> int:
    label = args.label or f"{args.align}+{args.agg}"
    print(f"model={args.name}  config={label}")

    md = load_metadata()
    emb = load_embeddings(args.emb, name=args.name)
    info = describe(emb)
    print(f"  {info['n_wells']} wells, dim {info['dim']}, mean L2 norm {info['mean_norm']:.3f}")

    merged = merge(md, emb, name=args.name)
    rec, gene_map, notes = run(merged, align_method=args.align, agg=args.agg)
    for n in notes:
        print(f"  note: {n}")

    rows = []
    for src in cfg.ALL_SOURCES:
        if src not in rec:
            continue
        rows.append({
            "source": src,
            cfg.PRIMARY_METRIC: rec[src],
            "in_paper_table": src in cfg.PAPER_SOURCES,
            "openphenom_reference": cfg.G1_REFERENCE.get(src),
            "paper_cellprofiler": cfg.PAPER_CELLPROFILER.get(src),
        })
    table = pd.DataFrame(rows)

    if args.bootstrap:
        print(f"  bootstrap: {cfg.BOOTSTRAP_N} subsets at {cfg.BOOTSTRAP_FRAC:.0%} of genes")
        boot = summarize(subsample_recall(gene_map, progress=True))
        table = table.merge(
            boot[["source", "sd", "lo2.5", "hi97.5"]], on="source", how="left"
        )

    print()
    with pd.option_context("display.float_format", lambda v: f"{v:7.3f}", "display.width", 160):
        print(table.to_string(index=False))

    cfg.RESULTS_DIR.mkdir(exist_ok=True)
    record = table.assign(
        model=args.name,
        config=label,
        align=args.align,
        agg=args.agg,
        dim=info["dim"],
        timestamp=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        efaar_commit=_efaar_commit(),
        python=platform.python_version(),
        notes="; ".join(notes),
    )
    # Fixed column order, always. Appending frames with different columns
    # (--bootstrap vs not) silently shifts values into the wrong fields.
    record = record.reindex(columns=RESULT_COLUMNS)
    out = cfg.RESULTS_DIR / "results.csv"
    if out.exists():
        existing = pd.read_csv(out, nrows=0).columns.tolist()
        if existing != RESULT_COLUMNS:
            raise SystemExit(
                f"{out} has columns {existing}, expected {RESULT_COLUMNS}. "
                "Move it aside rather than appending misaligned rows."
            )
    record.to_csv(out, mode="a", header=not out.exists(), index=False)
    print(f"\nappended {len(record)} rows to {out}")

    if args.json:
        print(json.dumps({"model": args.name, "config": label, "recall": rec}, indent=2))
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="harness.run", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    g = sub.add_parser("gates", help="run the G0/G1 validation gates")
    g.add_argument("--only", choices=["g0", "g1"], help="run just one gate")
    g.set_defaults(func=cmd_gates)

    s = sub.add_parser("score", help="score an embeddings parquet")
    s.add_argument("--emb", required=True, help="path to the embeddings parquet")
    s.add_argument("--name", required=True, help="model name for the results table")
    s.add_argument("--align", default=cfg.PRIMARY_ALIGN, choices=list(ALIGNERS))
    s.add_argument("--agg", default=cfg.PRIMARY_AGG, choices=list(AGGREGATORS))
    s.add_argument("--label", help="label for this configuration (default: align+agg)")
    s.add_argument("--bootstrap", action="store_true", help="add gene-subsampling error bars")
    s.add_argument("--json", action="store_true")
    s.set_defaults(func=cmd_score)

    args = p.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
