"""Error bars for recall.

`known_relationship_benchmark` is deterministic. Its null distribution is every
pairwise cosine similarity in the gene map -- C(736,2) = 270,480 values -- not a
sample, and `constants.N_NULL_SAMPLES` is unused on that code path. Changing
`RANDOM_SEED` moves nothing. So the paper's "mean over 3 null seeds, sigma
<= 0.001" cannot be produced here, and a comparison table that prints it would
be reporting a number this code cannot generate.

What we report instead: recall under repeated random subsampling of the gene
set. This measures how much a recall value depends on which genes happen to be
in the map. It is a stability estimate, NOT a sampling confidence interval --
describe it that way in the report.

Note that resampling *with* replacement is wrong here: duplicated genes put
cosine similarity 1.0 pairs into the null and inflate the thresholds. We
subsample without replacement at BOOTSTRAP_FRAC instead.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as cfg
from .pipeline import recall_dict, score


def subsample_recall(
    gene_map: pd.DataFrame,
    *,
    n: int = cfg.BOOTSTRAP_N,
    frac: float = cfg.BOOTSTRAP_FRAC,
    seed: int = cfg.BOOTSTRAP_SEED,
    sources: list[str] | None = None,
    progress: bool = False,
) -> pd.DataFrame:
    """Recall over `n` random gene subsets of size `frac * len(gene_map)`.

    Returns one row per (replicate, source).
    """
    if not 0 < frac <= 1:
        raise ValueError(f"frac must be in (0, 1], got {frac}")
    rng = np.random.default_rng(seed)
    k = int(round(frac * len(gene_map)))
    rows = []
    for i in range(n):
        idx = rng.choice(len(gene_map), size=k, replace=False)
        sub = gene_map.iloc[np.sort(idx)].reset_index(drop=True)
        try:
            rec = recall_dict(score(sub, sources))
        except ValueError:
            # a subset can leave a source with zero usable relationships
            continue
        for src, val in rec.items():
            rows.append({"replicate": i, "source": src, cfg.PRIMARY_METRIC: val})
        if progress and (i + 1) % 10 == 0:
            print(f"  bootstrap {i + 1}/{n}", flush=True)
    return pd.DataFrame(rows)


def summarize(boot: pd.DataFrame) -> pd.DataFrame:
    """mean / sd / 2.5-97.5 percentile band per source."""
    g = boot.groupby("source")[cfg.PRIMARY_METRIC]
    out = pd.DataFrame(
        {
            "mean": g.mean(),
            "sd": g.std(ddof=1),
            "lo2.5": g.quantile(0.025),
            "hi97.5": g.quantile(0.975),
            "n": g.size(),
        }
    ).reset_index()
    return out


def compare(a: dict[str, float], b: dict[str, float], sd: dict[str, float]) -> pd.DataFrame:
    """Difference between two models in units of the subsampling spread.

    `sd` should be the pooled subsampling sd. This is a rough effect-size guide
    for deciding whether a gap is worth claiming -- not a hypothesis test.
    """
    rows = []
    for src in sorted(set(a) & set(b)):
        delta = a[src] - b[src]
        s = sd.get(src, float("nan"))
        rows.append(
            {
                "source": src,
                "model_a": a[src],
                "model_b": b[src],
                "delta": delta,
                "delta_over_sd": delta / s if s and np.isfinite(s) and s > 0 else float("nan"),
            }
        )
    return pd.DataFrame(rows)
