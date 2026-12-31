"""Put error bars on gene-gene recall, which EFAAR itself does not provide.

known_relationship_benchmark takes no seed and PCA() uses full SVD, so for a
fixed embedding the recall is a single deterministic number. Re-running it with
"3 seeds" returns the same value three times. That means a comparison plan whose
error bars come from seed repeats cannot put error bars on recall at all.

The uncertainty that DOES exist is sampling uncertainty over which gene pairs
happen to be annotated in the database. Two ways to quantify it:

  * unpaired : binomial SE on one recall value,  sqrt(p(1-p)/n)
  * PAIRED   : bootstrap the SAME pair list for two configurations and take the
               difference each time. The configurations are scored on identical
               pairs, so most of the sampling noise cancels and the paired CI is
               far tighter than the unpaired one. This is the correct error bar
               for "config A vs config B".

Also reports McNemar's test on the discordant pairs, which is the exact
conditional test for a paired binary outcome.

Usage:
    python scripts/recall_errorbars.py official6ch ch12345
"""
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics.pairwise import cosine_similarity

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run_benchmark import PERT_COL, build_map_data  # noqa: E402

from efaar_benchmarking.benchmarking import get_benchmark_relationships  # noqa: E402
from efaar_benchmarking.constants import BENCHMARK_DATA_DIR, BENCHMARK_SOURCES  # noqa: E402

OUT = r"D:\KDT\기반바이오\rxrx3_1ch\out"
EMB = {
    "official6ch": os.path.join(r"D:\KDT\기반바이오\rxrx3_1ch\data_raw",
                                "OpenPhenom_rxrx3_core_embeddings.parquet"),
}
for i in list(range(1, 7)):
    EMB[f"ch{i}"] = os.path.join(OUT, f"OpenPhenom_ch{i}_rxrx3_core_embeddings.parquet")
EMB["ch12345"] = os.path.join(OUT, "OpenPhenom_ch12345_rxrx3_core_embeddings.parquet")

LO, HI = 0.05, 0.95
N_BOOT = 4000
RNG = np.random.default_rng(0)


def pair_hits(label):
    """-> {source: boolean array over that source's pairs}, in a fixed pair order."""
    map_data, fcols, _ = build_map_data(EMB[label])
    md = map_data[map_data.perturbation_type == "CRISPR"]
    feats = md[fcols].set_index(md[PERT_COL]).rename_axis(index=None)

    cs = pd.DataFrame(cosine_similarity(feats, feats),
                      index=feats.index, columns=feats.index)
    null = np.sort(cs.values[np.triu_indices(cs.shape[0], k=1)])
    n = len(null)

    out, pairs = {}, {}
    for s in BENCHMARK_SOURCES:
        rels = get_benchmark_relationships(BENCHMARK_DATA_DIR, s)
        rels = rels[rels.entity1.isin(feats.index) & rels.entity2.isin(feats.index)]
        rels = rels.sort_values(["entity1", "entity2"]).reset_index(drop=True)
        q = np.array([cs.loc[a, b] for a, b in rels.itertuples(index=False)])
        left = np.searchsorted(null, q, side="left") / n
        right = np.searchsorted(null, q, side="right") / n
        out[s] = (right <= LO) | (left >= HI)
        pairs[s] = list(zip(rels.entity1, rels.entity2))
    return out, pairs


def main():
    a_lab, b_lab = (sys.argv[1], sys.argv[2]) if len(sys.argv) > 2 else ("official6ch", "ch12345")
    print(f"=== {a_lab}  vs  {b_lab} ===\n")
    print(f"[{a_lab}]")
    A, pa = pair_hits(a_lab)
    print(f"\n[{b_lab}]")
    B, pb = pair_hits(b_lab)

    rows = []
    for s in BENCHMARK_SOURCES:
        assert pa[s] == pb[s], f"{s}: pair lists differ between configs"
        a, b = A[s], B[s]
        n = len(a)
        ra, rb = a.mean(), b.mean()

        # unpaired binomial SE -- what you get WITHOUT pairing
        se_un = float(np.hypot(np.sqrt(ra * (1 - ra) / n), np.sqrt(rb * (1 - rb) / n)))

        # paired bootstrap over pairs
        idx = RNG.integers(0, n, size=(N_BOOT, n))
        d = b[idx].mean(axis=1) - a[idx].mean(axis=1)
        se_p = float(d.std(ddof=1))
        lo, hi = np.percentile(d, [2.5, 97.5])

        # McNemar on discordant pairs
        b01 = int((~a & b).sum())    # miss -> hit
        b10 = int((a & ~b).sum())    # hit  -> miss
        p_mc = stats.binomtest(b01, b01 + b10, 0.5).pvalue if (b01 + b10) else 1.0

        rows.append(dict(
            source=s, pairs=n,
            recall_A=round(ra, 4), recall_B=round(rb, 4),
            delta_pp=round((rb - ra) * 100, 2),
            se_unpaired_pp=round(se_un * 100, 2),
            se_paired_pp=round(se_p * 100, 2),
            ci95_pp=f"[{lo*100:+.2f}, {hi*100:+.2f}]",
            flips=f"{b10}\u2193/{b01}\u2191", p_mcnemar=f"{p_mc:.3f}",
        ))

    df = pd.DataFrame(rows)
    print("\n" + "=" * 100)
    print(df.to_string(index=False))
    print("=" * 100)

    sig = df[~df.ci95_pp.str.contains(r"\[-.*, \+")]
    print(f"\n95% CI가 0을 포함하지 않는 소스: "
          f"{list(sig.source) if len(sig) else '없음 (전부 0 포함)'}")
    print(f"unpaired SE 평균 {df.se_unpaired_pp.mean():.2f}%p  vs  "
          f"paired SE 평균 {df.se_paired_pp.mean():.2f}%p  "
          f"({df.se_unpaired_pp.mean() / df.se_paired_pp.mean():.1f}배 차이)")
    df.to_csv(os.path.join(OUT, f"RECALL_ERRORBARS_{a_lab}_vs_{b_lab}.csv"), index=False)


if __name__ == "__main__":
    main()
