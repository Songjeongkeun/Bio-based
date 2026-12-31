"""The embedding contract.

Every model in the comparison hands over exactly one artefact: a parquet with

    well_id | feature_0 | feature_1 | ... | feature_{d-1}

one row per well, 222,601 rows, raw encoder output. No PCA, no centering, no
standardisation, no aggregation -- the harness does all of that identically for
every model. A model that pre-processes its own embeddings is not comparable.

`load_embeddings` refuses anything that breaks the contract, loudly. This
matters because efaar's own guards are inert: `known_relationship_benchmark`
constructs ValueError without raising it (benchmarking.py, trunk 2935f21), so a
map that was never aggregated scores silently and wrongly.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from . import config as cfg


class ContractError(AssertionError):
    """An embeddings file violated the comparison contract."""


def feature_cols(df: pd.DataFrame) -> list[str]:
    """Feature columns, ordered by their numeric suffix (not lexicographically)."""
    cols = [c for c in df.columns if c.startswith(cfg.FEATURE_PREFIX)]
    return sorted(cols, key=lambda c: int(c[len(cfg.FEATURE_PREFIX):]))


def meta_cols(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if not c.startswith(cfg.FEATURE_PREFIX)]


def load_metadata(path: Path | str | None = None) -> pd.DataFrame:
    """Load RxRx3-core metadata and derive the perturbation column.

    `treatment` -> `perturbation` exactly as the reference notebook does:
    'CENPC_guide_3' -> 'CENPC', 'EMPTY_control' -> 'EMPTY_control'.
    """
    md = pd.read_csv(path or cfg.METADATA_PATH, low_memory=False)
    if len(md) != cfg.N_WELLS:
        raise ContractError(f"metadata has {len(md)} rows, expected {cfg.N_WELLS}")
    md[cfg.PERT_COL] = md["treatment"].apply(
        lambda x: x.split("_")[0] if "_control" not in x else x
    )
    return md


def load_embeddings(path: Path | str, *, name: str | None = None) -> pd.DataFrame:
    """Load an embeddings parquet and enforce the contract.

    Returns a frame indexed by well_id with feature columns only.
    """
    path = Path(path)
    label = name or path.name
    if not path.exists():
        raise ContractError(f"[{label}] not found: {path}")

    df = pd.read_parquet(path)

    if cfg.WELL_COL not in df.columns:
        raise ContractError(f"[{label}] missing '{cfg.WELL_COL}' column; got {list(df.columns)[:5]}")

    fcols = feature_cols(df)
    if not fcols:
        raise ContractError(f"[{label}] no '{cfg.FEATURE_PREFIX}*' columns")

    expected = [f"{cfg.FEATURE_PREFIX}{i}" for i in range(len(fcols))]
    if fcols != expected:
        missing = sorted(set(expected) - set(fcols))[:5]
        raise ContractError(
            f"[{label}] feature columns are not a contiguous 0..{len(fcols)-1} run; "
            f"missing e.g. {missing}"
        )

    extra = [c for c in df.columns if c != cfg.WELL_COL and not c.startswith(cfg.FEATURE_PREFIX)]
    if extra:
        raise ContractError(f"[{label}] unexpected non-feature columns: {extra}")

    # one row per well -- the reference notebook groupby-means duplicates away,
    # which would hide a broken inference run. We refuse instead.
    if df[cfg.WELL_COL].duplicated().any():
        n = int(df[cfg.WELL_COL].duplicated().sum())
        raise ContractError(f"[{label}] {n} duplicate well_id rows")

    if len(df) != cfg.N_WELLS:
        raise ContractError(
            f"[{label}] has {len(df)} wells, expected {cfg.N_WELLS}. "
            "Partial coverage changes the gene map and breaks comparability."
        )

    feats = df[fcols]
    if not np.isfinite(feats.to_numpy(dtype=np.float64, copy=False)).all():
        bad = int((~np.isfinite(feats.to_numpy(dtype=np.float64, copy=False))).sum())
        raise ContractError(f"[{label}] {bad} non-finite feature values (NaN/inf)")

    return df.set_index(cfg.WELL_COL)[fcols]


def merge(md: pd.DataFrame, emb: pd.DataFrame, *, name: str = "embeddings") -> pd.DataFrame:
    """Join metadata to embeddings, refusing to lose a single well.

    The reference notebook uses a default (inner) merge, which drops wells
    without embeddings silently. That would quietly change the map.
    """
    out = md.merge(emb, left_on=cfg.WELL_COL, right_index=True, how="left")
    missing = out[feature_cols(out)[0]].isna().sum()
    if missing:
        raise ContractError(f"[{name}] {missing} metadata wells have no embedding row")
    if len(out) != cfg.N_WELLS:
        raise ContractError(f"[{name}] merge produced {len(out)} rows, expected {cfg.N_WELLS}")
    return out.reset_index(drop=True)


def describe(emb: pd.DataFrame) -> dict:
    """Summary to record alongside results, so a table row can be traced back."""
    return {
        "n_wells": int(len(emb)),
        "dim": int(emb.shape[1]),
        "dtype": str(emb.dtypes.iloc[0]),
        "mean_norm": float(np.linalg.norm(emb.to_numpy(dtype=np.float64), axis=1).mean()),
    }
