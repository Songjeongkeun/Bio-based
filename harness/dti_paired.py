"""Paired comparison of two models on the compound-gene (DTI) benchmark.

Same argument as `paired.py` makes for recall. `dti.py` reports each model
against its own shuffled baseline, which answers "does this model carry DTI
signal" and not "is this model better than that one". For the second question
the two models' per-seed scores are paired: both runs sweep
`BenchmarkConfig(random_seed=0..N-1)` over a map with the same perturbations,
so seed *i* is the same draw for both and the shared component cancels in the
difference. Comparing the two marginal spreads instead would keep it.

The seed sets are asserted, not assumed.

A caution that belongs next to every number here: these spreads are across
sampling seeds with the embeddings and the map held fixed. They say how
reproducible a difference is under resampling, not how it would move on another
dataset. `win` -- how many of the N seeds went one way -- is the honest summary.

    python -m harness.dti_paired --a "DINO-BoC" --b "OpenPhenom-S/16"
    python -m harness.dti_paired --a "DINO-BoC" --b "DINO-BoC (PCA-384)" --csv out.csv
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from . import config as cfg
from .dti import METRIC_NAMES, OUT_DIR, _tag

CONC_ORDER = ["0.0025", "0.01", "0.025", "0.1", "0.25", "1.0", "2.5", "10.0", "max"]


def load_seeds(name: str, alignment: str, agg: str) -> pd.DataFrame:
    path = OUT_DIR / f"{_tag(name, alignment, agg)}_seeds.parquet"
    if not path.exists():
        raise SystemExit(f"no DTI run for {name!r} / {alignment} / {agg}: {path} missing.\n"
                         f"  run: python -m harness.dti --emb <parquet> --name {name!r} "
                         f"--align {alignment}")
    return pd.read_parquet(path)


def paired(a: pd.DataFrame, b: pd.DataFrame, label_a: str, label_b: str) -> pd.DataFrame:
    sa, sb = sorted(a.seed.unique()), sorted(b.seed.unique())
    if sa != sb:
        raise SystemExit(
            f"seed sets differ between {label_a} ({len(sa)}) and {label_b} ({len(sb)}); "
            "the draws are not paired and no difference computed from them would mean anything."
        )

    rows = []
    for conc in [c for c in CONC_ORDER if c in set(a.concentration)]:
        ga = a[a.concentration == conc].set_index("seed").sort_index()
        gb = b[b.concentration == conc].set_index("seed").sort_index()
        for col, metric in METRIC_NAMES.items():
            if col not in ga.columns:
                continue
            d = (ga[col] - gb[col]).to_numpy()
            sem = d.std(ddof=1) / np.sqrt(len(d))
            rows.append({
                "concentration": conc,
                "metric": metric,
                label_a: ga[col].mean(),
                label_b: gb[col].mean(),
                "diff": d.mean(),
                "sem_paired": sem,
                "sem_marg_a": ga[col].std(ddof=1) / np.sqrt(len(d)),
                "sem_marg_b": gb[col].std(ddof=1) / np.sqrt(len(d)),
                "diff_over_sem": d.mean() / sem if sem > 0 else float("nan"),
                "win_frac": float((d > 0).mean()),
                "n_seeds": len(d),
            })
    return pd.DataFrame(rows)


def across_concentrations(table: pd.DataFrame, label_a: str, label_b: str) -> pd.DataFrame:
    """Treat the concentration, not the seed, as the unit of replication.

    The per-seed `sem_paired` is tiny -- the embeddings and the map are fixed
    and only the sampling draw moves -- so it routinely reports 30 sigma for a
    difference that reverses one concentration over. A property of the model
    should survive a change of dose. This counts how many of the doses go each
    way and spreads the difference over them, which is the weaker claim the
    data actually supports.

    Doses are not independent (largely the same compounds at different
    concentrations), so this is a consistency check, not a test.
    """
    rows = []
    for metric, g in table.groupby("metric"):
        d = g["diff"].to_numpy()
        sem = d.std(ddof=1) / np.sqrt(len(d))
        rows.append({
            "metric": metric,
            label_a: g[label_a].mean(),
            label_b: g[label_b].mean(),
            "mean_diff": d.mean(),
            "sem_across_conc": sem,
            "diff_over_sem": d.mean() / sem if sem > 0 else float("nan"),
            "conc_favouring_a": f"{int((d > 0).sum())}/{len(d)}",
            "conc_decisive_a": int(((g.win_frac >= 0.95)).sum()),
            "conc_decisive_b": int(((g.win_frac <= 0.05)).sum()),
        })
    return pd.DataFrame(rows)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="harness.dti_paired", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--a", required=True, help="model name, as passed to harness.dti --name")
    p.add_argument("--b", required=True)
    p.add_argument("--align", default="tvn")
    p.add_argument("--agg", default=cfg.PRIMARY_AGG)
    p.add_argument("--metric", help="show only this metric (e.g. mean_AP)")
    p.add_argument("--csv")
    args = p.parse_args(argv)

    a = load_seeds(args.a, args.align, args.agg)
    b = load_seeds(args.b, args.align, args.agg)
    table = paired(a, b, args.a, args.b)

    print(f"{args.a}  vs  {args.b}   ({args.align} + {args.agg}, "
          f"{table.n_seeds.iloc[0]} paired seeds)")
    show = table if not args.metric else table[table.metric == args.metric]
    cols = ["concentration", "metric", args.a, args.b, "diff", "sem_paired",
            "diff_over_sem", "win_frac"]
    with pd.option_context("display.float_format", lambda v: f"{v:9.4f}",
                           "display.width", 220, "display.max_rows", 100):
        print(show[cols].to_string(index=False))

    summary = across_concentrations(table, args.a, args.b)
    print(f"\n--- across the {table.concentration.nunique()} concentrations "
          f"(dose as the unit, not the seed) ---")
    with pd.option_context("display.float_format", lambda v: f"{v:9.4f}", "display.width", 220):
        print(summary.to_string(index=False))

    if args.csv:
        out = Path(args.csv)
        out.parent.mkdir(parents=True, exist_ok=True)
        table.to_csv(out, index=False)
        summary.to_csv(out.with_name(out.stem + "_byconc.csv"), index=False)
        print(f"\nwrote {out}\nwrote {out.with_name(out.stem + '_byconc.csv')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
