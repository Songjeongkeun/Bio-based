"""Measure OpenPhenom forward throughput vs channel count, and jp2 decode cost.

Used to project the cost of embedding all 63 non-empty channel subsets.
"""
import glob
import itertools
import math
import time

import numpy as np
import pyarrow.parquet as pq
import torch
from transformers import AutoModel

import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from embed_ch1 import _decode_jp2  # noqa: E402

N_SITES = 222_601
N_CROPS = 4

model = AutoModel.from_pretrained("recursionpharma/OpenPhenom", trust_remote_code=True)
model.return_channelwise_embeddings = False
model.eval().cuda()

print("=== GPU forward throughput vs channel count ===")
print(f"{'C':>2} {'batch':>6} {'ms/fwd':>8} {'crops/s':>9} {'sites/s':>9} {'VRAM GB':>8}")
gpu_sites_per_s = {}
for C in range(1, 7):
    # keep token count per batch roughly constant so 8 GB VRAM holds
    crops = max(32, 512 // C)
    x = torch.randint(0, 256, (crops, C, 256, 256), dtype=torch.uint8).cuda()
    torch.cuda.reset_peak_memory_stats()
    with torch.no_grad(), torch.amp.autocast("cuda"):
        model.predict(x)
        torch.cuda.synchronize()
        t0 = time.time()
        reps = 3
        for _ in range(reps):
            model.predict(x)
        torch.cuda.synchronize()
    el = (time.time() - t0) / reps
    cps = crops / el
    sps = cps / N_CROPS
    gpu_sites_per_s[C] = sps
    print(f"{C:>2} {crops:>6} {el*1000:>8.0f} {cps:>9,.0f} {sps:>9,.1f} "
          f"{torch.cuda.max_memory_allocated()/1e9:>8.2f}")
    del x
    torch.cuda.empty_cache()

print("\n=== jp2 decode cost (single core, CPU is contended right now) ===")
shard = sorted(glob.glob(r"D:\KDT\기반바이오\rxrx3_1ch\data_raw\data\train-*.parquet"))[0]
batch = next(pq.ParquetFile(shard).iter_batches(batch_size=240, columns=["jp2"]))
blobs = batch.column("jp2").to_pylist()
_decode_jp2(blobs[0])
t0 = time.time()
for b in blobs:
    _decode_jp2(b)
el = time.time() - t0
dec_per_img = el / len(blobs)
print(f"{len(blobs)} images in {el:.2f}s -> {dec_per_img*1000:.1f} ms/image, "
      f"{1/dec_per_img:,.0f} img/s/core")

# Observed real pipeline rate at C=1 with 5 workers was 229 sites/s (16.2 min run).
# Derive the effective parallel decode capacity from that measurement instead of
# assuming perfect scaling.
OBS_SITES_PER_S_C1 = N_SITES / (16.2 * 60)
decode_cap_img_s = max(OBS_SITES_PER_S_C1, 1 / dec_per_img)
print(f"observed C=1 pipeline: {OBS_SITES_PER_S_C1:.0f} sites/s "
      f"-> decode capacity >= {decode_cap_img_s:,.0f} img/s (5 workers)")

print("\n=== projected wall-clock per full 222,601-well pass ===")
print(f"{'C':>2} {'gpu s/s':>9} {'dec s/s':>9} {'min s/s':>9} {'minutes':>9}")
per_C_minutes = {}
for C in range(1, 7):
    dec_sps = decode_cap_img_s / C          # must decode C images per site
    eff = min(gpu_sites_per_s[C], dec_sps)
    mins = N_SITES / eff / 60
    per_C_minutes[C] = mins
    print(f"{C:>2} {gpu_sites_per_s[C]:>9,.1f} {dec_sps:>9,.1f} {eff:>9,.1f} {mins:>9.1f}")

print("\n=== all 63 subsets ===")
naive = 0.0
for C in range(1, 7):
    k = math.comb(6, C)
    naive += k * per_C_minutes[C]
    print(f"  size {C}: {k:>2} subsets x {per_C_minutes[C]:6.1f} min = {k*per_C_minutes[C]:7.1f} min")
print(f"NAIVE (re-decode every subset): {naive:,.0f} min = {naive/60:.1f} h")

# Smart: decode each site's 6 channels ONCE, run all 63 subsets on it.
# GPU work is then sum over subsets of gpu_time(|subset|); decode is paid once (C=6).
gpu_min_total = sum(math.comb(6, C) * N_SITES / gpu_sites_per_s[C] / 60 for C in range(1, 7))
decode_min_once = N_SITES / (decode_cap_img_s / 6) / 60
print(f"SMART  (decode once, 63 forwards): GPU {gpu_min_total:,.0f} min "
      f"| decode {decode_min_once:,.0f} min -> {max(gpu_min_total, decode_min_once):,.0f} min "
      f"= {max(gpu_min_total, decode_min_once)/60:.1f} h")
