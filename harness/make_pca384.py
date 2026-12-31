"""Project the DINO-BoC embeddings down to OpenPhenom's dimension.

Why this arm exists
-------------------
BoC emits 1024 dims, OpenPhenom-S/16 emits 384. Without this arm a win for BoC
cannot be split into "better model" and "longer vector". Scoring a 384-d
projection of the same embeddings as a separate row fixes the dimension axis so
the model axis can be read on its own.

What it does NOT control for: parameter count. BoC is a ViT-L/16 at 302.8M
parameters against OpenPhenom's ~25M ViT-S/16 encoder (model card). This arm equalises the output
length, not the model.

Why it is not batch correction
------------------------------
The PCA is fit on ALL wells with no per-batch statistics whatsoever, so it
belongs to the encoder's output head, not to the alignment stage. Fitting it
per batch would smuggle an extra batch correction into one arm only, and the
comparison would stop meaning anything. The harness's own alignment (pcacs /
tvn) then does exactly the same job here as it does for OpenPhenom.

Determinism
-----------
Exact eigendecomposition of the 1024x1024 covariance -- no randomized solver,
so there is no seed to record. Re-running must reproduce the parquet bit for
bit; `--check` asserts that against an existing file instead of writing.

    python -m harness.make_pca384
    python -m harness.make_pca384 --check          # verify, write nothing
    python -m harness.make_pca384 --out /tmp/x.parquet --k 256
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from . import config as cfg
from .contract import ContractError, load_embeddings

DEFAULT_SRC = cfg.DATA_DIR / "DINOBoC_rxrx3_core_embeddings.parquet"
DEFAULT_OUT = cfg.DATA_DIR / "DINOBoC384_rxrx3_core_embeddings.parquet"
DEFAULT_K = 384

# Covariance is accumulated in row blocks: float32 accumulation over 222k rows
# loses the small trailing eigenvalues, and a float64 copy of the whole matrix
# would be 3.6 GB.
BLOCK = 20_000


def fit_project(X: np.ndarray, k: int) -> tuple[np.ndarray, float, float]:
    """Return (projected, explained variance of top-k, of top-10)."""
    d = X.shape[1]
    if k > d:
        raise ContractError(f"k={k} exceeds the input dimension {d}")

    mu32 = X.mean(0, dtype=np.float64).astype(np.float32)

    C = np.zeros((d, d), dtype=np.float64)
    for i in range(0, len(X), BLOCK):
        b = (X[i:i + BLOCK] - mu32).astype(np.float64)
        C += b.T @ b
    C /= len(X) - 1
    C = (C + C.T) / 2.0                      # kill asymmetry from rounding

    w, V = np.linalg.eigh(C)                 # ascending
    w, V = w[::-1], V[:, ::-1]
    total = w.sum()
    evr_k, evr_10 = w[:k].sum() / total, w[:10].sum() / total

    # LAPACK's eigenvector sign is arbitrary. Pin it: the largest-magnitude
    # loading of each component is positive, so two runs agree bit for bit.
    V = V * np.sign(V[np.abs(V).argmax(0), np.arange(V.shape[1])])

    P = V[:, :k].astype(np.float32)
    Z = np.empty((len(X), k), dtype=np.float32)
    for i in range(0, len(X), BLOCK):
        Z[i:i + BLOCK] = (X[i:i + BLOCK] - mu32) @ P
    return Z, float(evr_k), float(evr_10)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="harness.make_pca384", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--src", default=str(DEFAULT_SRC))
    p.add_argument("--out", default=str(DEFAULT_OUT))
    p.add_argument("--k", type=int, default=DEFAULT_K)
    p.add_argument("--check", action="store_true",
                   help="compare against the existing --out and write nothing")
    args = p.parse_args(argv)

    src, out = Path(args.src), Path(args.out)

    # Validate the INPUT through the same contract every model's parquet meets,
    # so a broken 1024-d file is caught here and not three steps downstream.
    emb = load_embeddings(src, name=src.name)
    ids = emb.index.to_numpy()
    X = emb.to_numpy(np.float32)
    del emb
    print(f"in : {X.shape}  from {src.name}")

    Z, evr_k, evr_10 = fit_project(X, args.k)
    del X
    n_nan, n_inf = int(np.isnan(Z).sum()), int(np.isinf(Z).sum())
    dead = int((Z.std(0) == 0).sum())
    print(f"top-{args.k} explained variance: {evr_k:.4f}   (top-10 {evr_10:.4f})")
    print(f"out: {Z.shape} | NaN {n_nan} | inf {n_inf} | dead dims {dead}/{args.k}")
    if n_nan or n_inf:
        raise ContractError(f"projection produced {n_nan} NaN / {n_inf} inf")

    if args.check:
        if not out.exists():
            raise SystemExit(f"--check: {out} does not exist")
        old = load_embeddings(out, name=out.name)
        if old.shape[1] != args.k:
            raise SystemExit(f"--check: {out.name} has dim {old.shape[1]}, recomputed {args.k}")
        if not np.array_equal(old.index.to_numpy(), ids):
            raise SystemExit(f"--check: well_id order differs between {out.name} and {src.name}")
        diff = float(np.abs(old.to_numpy(np.float32) - Z).max())
        print(f"--check: max abs diff vs {out.name} = {diff:g}")
        if diff != 0.0:
            raise SystemExit("--check FAILED: the projection is not reproducible")
        print("--check PASSED: bit-identical")
        # The sidecar is metadata about numbers we have just recomputed, so it
        # is safe to refresh without rewriting half a gigabyte of parquet.
        write_sidecar(out, src, args.k, ids, evr_k, evr_10, n_nan, n_inf, dead)
        return 0

    frame = pd.DataFrame(Z, columns=[f"{cfg.FEATURE_PREFIX}{i}" for i in range(args.k)])
    frame.insert(0, cfg.WELL_COL, ids)
    frame.to_parquet(out, index=False)
    print(f"wrote {out}")
    write_sidecar(out, src, args.k, ids, evr_k, evr_10, n_nan, n_inf, dead)
    return 0


def write_sidecar(out, src, k, ids, evr_k, evr_10, n_nan, n_inf, dead) -> None:
    side = {
        "made_by": "harness/make_pca384.py",
        "source": src.name,
        "k": k,
        "n_wells": int(len(ids)),
        "explained_variance_topk": round(evr_k, 6),
        "explained_variance_top10": round(evr_10, 6),
        "nan": n_nan,
        "inf": n_inf,
        "dead_dims": dead,
        "fit_on": "all wells, no per-batch statistics",
        "solver": "numpy.linalg.eigh (exact); sign pinned by largest-magnitude loading",
        "deterministic": True,
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    out.with_suffix(".json").write_text(json.dumps(side, indent=2), encoding="utf-8")
    print(f"wrote {out.with_suffix('.json')}")


if __name__ == "__main__":
    sys.exit(main())
