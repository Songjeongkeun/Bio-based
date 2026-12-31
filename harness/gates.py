"""Validation gates. Both must pass before any model's number is believable.

G0 -- random vectors must score at the null expectation (~0.10). Catches a
      pipeline that is scoring something other than what it thinks it is.
G1 -- the public OpenPhenom embeddings must reproduce this project's reference
      values. Catches changes to the harness, to efaar, or to the data.

G1 is checked against measured values, not the paper. The reference notebook
does not reproduce the paper's Table 6 -- see REFERENCE.md.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as cfg
from .contract import ContractError, load_embeddings, load_metadata, merge
from .pipeline import run


def _fmt(ok: bool) -> str:
    return "PASS" if ok else "FAIL"


def gate_g0(md: pd.DataFrame | None = None, *, verbose: bool = True) -> tuple[bool, pd.DataFrame]:
    """Random embeddings through the real pipeline."""
    md = load_metadata() if md is None else md
    rows = []
    for seed in cfg.G0_SEEDS:
        rng = np.random.default_rng(seed)
        fake = pd.DataFrame(
            rng.standard_normal((cfg.N_WELLS, cfg.G0_DIM), dtype=np.float32),
            columns=[f"{cfg.FEATURE_PREFIX}{i}" for i in range(cfg.G0_DIM)],
            index=md[cfg.WELL_COL].values,
        )
        rec, _, _ = run(merge(md, fake, name=f"G0 seed {seed}"))
        for src, val in rec.items():
            rows.append({"seed": seed, "source": src, cfg.PRIMARY_METRIC: val})
        if verbose:
            print(f"  seed {seed}: " + "  ".join(f"{s} {v:.3f}" for s, v in sorted(rec.items())))

    df = pd.DataFrame(rows)

    # Gate on the across-seed mean per source. Single runs swing widely on the
    # small sources; that spread is the noise floor, not a pipeline fault.
    per_source = df.groupby("source")[cfg.PRIMARY_METRIC].agg(["mean", "std", "min", "max"])
    worst_mean = (per_source["mean"] - cfg.G0_EXPECTED).abs().max()
    ok = bool(worst_mean <= cfg.G0_TOLERANCE)

    if verbose:
        print()
        with pd.option_context("display.float_format", lambda v: f"{v:7.3f}"):
            print(per_source.to_string())
        print(
            f"G0 {_fmt(ok)} -- largest deviation of the mean from "
            f"{cfg.G0_EXPECTED:.2f} is {worst_mean:.3f} (tolerance {cfg.G0_TOLERANCE})"
        )
        noisy = per_source[(per_source[["min", "max"]] - cfg.G0_EXPECTED).abs().max(axis=1)
                           > cfg.G0_SPREAD_WARN]
        for src, r in noisy.iterrows():
            print(f"  noise floor: {src} spans {r['min']:.3f}-{r['max']:.3f} on random input; "
                  f"treat gaps below ~{max(abs(r['min'] - cfg.G0_EXPECTED), abs(r['max'] - cfg.G0_EXPECTED)):.2f} "
                  "on this source as noise")
    return ok, df


def gate_g1(md: pd.DataFrame | None = None, *, verbose: bool = True) -> tuple[bool, pd.DataFrame]:
    """Public OpenPhenom embeddings against the project reference values."""
    md = load_metadata() if md is None else md
    emb = load_embeddings(cfg.OPENPHENOM_EMB_PATH, name="OpenPhenom (public)")
    rec, _, notes = run(merge(md, emb, name="OpenPhenom (public)"))

    rows = []
    for src, val in sorted(rec.items()):
        ref = cfg.G1_REFERENCE.get(src)
        paper = cfg.PAPER_OPENPHENOM.get(src)
        rows.append(
            {
                "source": src,
                "measured": val,
                "reference": ref,
                "delta_vs_reference": (val - ref) if ref is not None else np.nan,
                "paper": paper,
                "delta_vs_paper": (val - paper) if paper is not None else np.nan,
            }
        )
    df = pd.DataFrame(rows)
    worst = df["delta_vs_reference"].abs().max()
    ok = bool(worst <= cfg.G1_TOLERANCE)

    if verbose:
        with pd.option_context("display.float_format", lambda v: f"{v:7.3f}"):
            print(df.to_string(index=False))
        print(
            f"G1 {_fmt(ok)} -- largest deviation from reference is "
            f"{worst:.4f} (tolerance {cfg.G1_TOLERANCE})"
        )
        if notes:
            for n in notes:
                print(f"  note: {n}")
    return ok, df


def check_all(*, verbose: bool = True) -> bool:
    md = load_metadata()
    if verbose:
        print("=== G0: random vectors ===")
    g0, _ = gate_g0(md, verbose=verbose)
    if verbose:
        print("\n=== G1: public OpenPhenom embeddings ===")
    g1, _ = gate_g1(md, verbose=verbose)
    if verbose:
        print(f"\nG0 {_fmt(g0)} | G1 {_fmt(g1)}")
    if not (g0 and g1):
        raise ContractError("validation gates failed -- do not trust any model's number")
    return True
