"""Download rxrx3-core: image shards + metadata + official 6-channel OpenPhenom embeddings."""
import os
import sys
import time

os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")

from huggingface_hub import snapshot_download

ROOT = r"D:\KDT\기반바이오\rxrx3_1ch"
LOCAL = os.path.join(ROOT, "data_raw")

PATTERNS = [
    "data/*.parquet",                              # 35 image shards, 17.4 GB
    "metadata_rxrx3_core.csv",                     # 24.9 MB
    "OpenPhenom_rxrx3_core_embeddings.parquet",    # 532 MB, official 6-channel baseline
    "README.md",
]

if __name__ == "__main__":
    t0 = time.time()
    path = snapshot_download(
        repo_id="recursionpharma/rxrx3-core",
        repo_type="dataset",
        local_dir=LOCAL,
        allow_patterns=PATTERNS,
        max_workers=8,
    )
    print(f"\nDONE in {(time.time() - t0) / 60:.1f} min -> {path}", flush=True)
    total = 0
    for dirpath, _, names in os.walk(LOCAL):
        for n in names:
            total += os.path.getsize(os.path.join(dirpath, n))
    print(f"Total on disk: {total / 1e9:.2f} GB", flush=True)
