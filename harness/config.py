"""Frozen configuration for the RxRx3-core comparison harness.

Nothing in this file may change once the comparison runs start. Every model
being compared goes through the identical settings below; the only thing that
differs between runs is the embeddings parquet handed in.

Values were fixed by reading the reference implementation at
EFAAR_benchmarking/RxRx3-core_benchmarks/rxrx3_core_benchmarks_openphenom.ipynb
(trunk commit 2935f21), not from the paper text.
"""

from pathlib import Path

# --------------------------------------------------------------------------
# paths
# --------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data_raw"
RESULTS_DIR = PROJECT_ROOT / "results"

METADATA_PATH = DATA_DIR / "metadata_rxrx3_core.csv"
OPENPHENOM_EMB_PATH = DATA_DIR / "OpenPhenom_rxrx3_core_embeddings.parquet"

# --------------------------------------------------------------------------
# column / key names -- these come from the reference notebook, cell [7]
# --------------------------------------------------------------------------
PERT_COL = "perturbation"        # derived from `treatment`, see contract.add_perturbation_col
BATCH_COL = "experiment_name"    # batch == experiment (180), NOT plate
CONTROL_KEY = "EMPTY_control"
WELL_COL = "well_id"
FEATURE_PREFIX = "feature_"

N_WELLS = 222_601                # every well must survive the merge
N_GENE_MAP_ROWS = 736            # 735 real genes + EMPTY_control

# --------------------------------------------------------------------------
# benchmark settings
# --------------------------------------------------------------------------
# efaar's default BENCHMARK_SOURCES is 5 (adds SIGNOR). The paper reports 4.
# We compute all 5 and report the paper's 4 as primary.
PAPER_SOURCES = ["CORUM", "HuMAP", "Reactome", "StringDB"]
ALL_SOURCES = ["CORUM", "HuMAP", "Reactome", "SIGNOR", "StringDB"]

RECALL_THR_PAIRS = [(0.05, 0.95)]
PRIMARY_METRIC = "recall_0.05_0.95"

# Primary (locked) pipeline. Anything else is an experiment arm and must be
# labelled as such in the results table.
PRIMARY_ALIGN = "pcacs"
PRIMARY_AGG = "mean"

# --------------------------------------------------------------------------
# gate thresholds
# --------------------------------------------------------------------------
# G1: measured on 2026-12-30 by running the reference notebook's steps on the
# public OpenPhenom embeddings. These are the project's reference values --
# NOT the paper's table, which this code does not reproduce (see REFERENCE.md).
G1_REFERENCE = {
    "CORUM": 0.325889,
    "HuMAP": 0.388309,
    "Reactome": 0.170475,
    "SIGNOR": 0.155556,
    "StringDB": 0.297064,
}
G1_TOLERANCE = 0.002  # recall is deterministic; this only absorbs BLAS jitter

# Paper Table 6, OpenPhenom-S/16 row. Kept for reporting the gap, never as a gate.
PAPER_OPENPHENOM = {"CORUM": 0.300, "HuMAP": 0.352, "Reactome": 0.158, "StringDB": 0.281}
PAPER_CELLPROFILER = {"CORUM": 0.361, "HuMAP": 0.444, "Reactome": 0.160, "StringDB": 0.330}
PAPER_RANDOM = {"CORUM": 0.107, "HuMAP": 0.111, "Reactome": 0.107, "StringDB": 0.115}

# G0: random vectors must land on the ~0.10 null expectation.
#
# Gated on the MEAN across seeds, not on any single value. A single random run
# swings a lot on the small sources -- recall is a proportion over that source's
# relationship count (SIGNOR 495, Reactome 569), and the pairs are not
# independent because they share genes. Measured on 2026-12-30, SIGNOR ran
# 0.097 / 0.109 / 0.139 across three seeds on pure noise.
#
# That spread is the benchmark's noise floor and belongs in the report: on
# SIGNOR and Reactome, a recall gap under ~0.04 is not evidence of anything.
G0_EXPECTED = 0.10
G0_TOLERANCE = 0.02        # applied to the across-seed mean per source
G0_SPREAD_WARN = 0.03      # warn if a single seed deviates more than this
G0_SEEDS = [0, 1, 2, 3, 4]
G0_DIM = 384

# --------------------------------------------------------------------------
# bootstrap
# --------------------------------------------------------------------------
# known_relationship_benchmark is fully deterministic: its null is every
# pairwise cosine similarity in the map (C(736,2) = 270,480), not a sample.
# cst.N_NULL_SAMPLES is unused on this code path. So error bars have to be
# produced here, by perturbing the gene set.
BOOTSTRAP_N = 100
BOOTSTRAP_FRAC = 0.8
BOOTSTRAP_SEED = 42
