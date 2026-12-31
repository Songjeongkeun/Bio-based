"""The locked scoring pipeline: wells -> aligned wells -> gene map -> recall.

The primary configuration (config.PRIMARY_ALIGN / PRIMARY_AGG) reproduces the
reference notebook. The other `align` / `agg` options exist so a comparison
table can move exactly one axis at a time; they are never the default.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from sklearn.utils import Bunch

from efaar_benchmarking.benchmarking import known_relationship_benchmark
from efaar_benchmarking.constants import COMPOUND_CONCENTRATIONS
from efaar_benchmarking.efaar import (
    centerscale_on_controls,
    pca_centerscale_on_controls,
    tvn_on_controls,
)

from . import config as cfg
from .contract import ContractError, feature_cols, meta_cols

ALIGNERS = {
    "pcacs": pca_centerscale_on_controls,
    "tvn": tvn_on_controls,
    "centerscale": centerscale_on_controls,
    "none": None,
}
AGGREGATORS = ("mean", "median", "2step")


def align(merged: pd.DataFrame, method: str = cfg.PRIMARY_ALIGN) -> tuple[pd.DataFrame, list[str]]:
    """Batch-align well embeddings on the controls.

    Returns the aligned frame and any numerical warnings raised, which are
    recorded with the result -- `tvn_on_controls` emits a ComplexWarning from
    `fractional_matrix_power` when a batch covariance is not positive definite,
    and the imaginary part is silently discarded.
    """
    if method not in ALIGNERS:
        raise ValueError(f"unknown align method {method!r}; pick from {list(ALIGNERS)}")

    fcols, mcols = feature_cols(merged), meta_cols(merged)
    X = merged[fcols].to_numpy(dtype=np.float64)
    notes: list[str] = []

    fn = ALIGNERS[method]
    if fn is not None:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            X = fn(
                X,
                merged[mcols],
                pert_col=cfg.PERT_COL,
                control_key=cfg.CONTROL_KEY,
                batch_col=cfg.BATCH_COL,
            )
        notes = sorted({f"{w.category.__name__}: {w.message}" for w in caught})

    if not np.isfinite(X).all():
        raise ContractError(f"align({method}) produced non-finite values")

    aligned = pd.concat(
        [
            merged[mcols].reset_index(drop=True),
            pd.DataFrame(X, columns=[f"{cfg.FEATURE_PREFIX}{i}" for i in range(X.shape[1])]),
        ],
        axis=1,
    )
    return aligned, notes


def build_full_map(aligned: pd.DataFrame, agg: str = cfg.PRIMARY_AGG) -> pd.DataFrame:
    """Aggregate aligned wells to one row per (type, perturbation, concentration).

    This is the map the compound-gene (DTI) benchmark needs: it keeps the
    COMPOUND rows that `build_gene_map` drops. Both benchmarks therefore come
    off one aggregation, so a DTI row and a recall row on the same embeddings
    can never disagree about what the map was.
    """
    if agg == "2step":
        raise ValueError("agg='2step' aggregates guides to genes and has no compound path")
    if agg not in AGGREGATORS:
        raise ValueError(f"unknown agg {agg!r}; pick from {AGGREGATORS}")
    fcols = feature_cols(aligned)

    # drop compound controls, keep CRISPR controls (the notebook's order)
    keep = ~(
        (aligned["perturbation_type"] == "COMPOUND")
        & (aligned[cfg.PERT_COL].str.contains("_control"))
    )
    full = (
        aligned[keep]
        .groupby(["perturbation_type", cfg.PERT_COL, "concentration"], dropna=False)
        .agg({c: agg for c in fcols})
        .reset_index()
    )
    # metadata lists 12 concentrations; 4 of them are off-grid control values
    return full[full.concentration.isin(COMPOUND_CONCENTRATIONS) | full.concentration.isna()]


def build_gene_map(aligned: pd.DataFrame, agg: str = cfg.PRIMARY_AGG) -> pd.DataFrame:
    """Aggregate aligned wells down to one row per gene.

    'mean' / 'median': one step, well -> gene, as the reference notebook does.
    '2step': well -> guide (mean) -> gene (median).
    """
    if agg not in AGGREGATORS:
        raise ValueError(f"unknown agg {agg!r}; pick from {AGGREGATORS}")

    if agg == "2step":
        fcols = feature_cols(aligned)
        crispr = aligned[aligned["perturbation_type"] == "CRISPR"]
        guide = crispr.groupby([cfg.PERT_COL, "treatment"], dropna=False)[fcols].mean()
        gene_map = guide.groupby(cfg.PERT_COL)[fcols].median().reset_index()
    else:
        full = build_full_map(aligned, agg)
        gene_map = full.query("perturbation_type == 'CRISPR'").reset_index(drop=True)

    _assert_map_valid(gene_map)
    return gene_map


def _assert_map_valid(gene_map: pd.DataFrame) -> None:
    """The checks efaar builds but never raises."""
    perts = gene_map[cfg.PERT_COL]
    if perts.duplicated().any():
        dupes = perts[perts.duplicated()].unique()[:5].tolist()
        raise ContractError(
            f"gene map has duplicate perturbation labels (e.g. {dupes}). "
            "Aggregation was skipped or grouped on the wrong columns."
        )
    if len(gene_map) != cfg.N_GENE_MAP_ROWS:
        raise ContractError(
            f"gene map has {len(gene_map)} rows, expected {cfg.N_GENE_MAP_ROWS} "
            f"(735 genes + {cfg.CONTROL_KEY})"
        )


def score(
    gene_map: pd.DataFrame,
    sources: list[str] | None = None,
    thr_pairs: list[tuple[float, float]] | None = None,
) -> pd.DataFrame:
    """Known-relationship recall. Deterministic: the null is every map pair."""
    fcols = feature_cols(gene_map)
    mcols = [c for c in gene_map.columns if c not in fcols]
    return known_relationship_benchmark(
        Bunch(
            metadata=gene_map[mcols].reset_index(drop=True),
            features=gene_map[fcols].reset_index(drop=True),
        ),
        pert_col=cfg.PERT_COL,
        benchmark_sources=sources or cfg.ALL_SOURCES,
        recall_thr_pairs=thr_pairs or cfg.RECALL_THR_PAIRS,
    )


def recall_dict(result: pd.DataFrame) -> dict[str, float]:
    return dict(zip(result["source"], result[cfg.PRIMARY_METRIC]))


def run(
    merged: pd.DataFrame,
    *,
    align_method: str = cfg.PRIMARY_ALIGN,
    agg: str = cfg.PRIMARY_AGG,
    sources: list[str] | None = None,
) -> tuple[dict[str, float], pd.DataFrame, list[str]]:
    """Full locked path. Returns (recall by source, gene map, numerical notes)."""
    aligned, notes = align(merged, align_method)
    gene_map = build_gene_map(aligned, agg)
    return recall_dict(score(gene_map, sources)), gene_map, notes
