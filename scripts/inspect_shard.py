"""Inspect one downloaded image shard: schema, key format, channel layout, decoded pixels."""
import glob
import os
import sys

import numpy as np
import pyarrow.parquet as pq

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from embed_ch1 import _decode_jp2, parse_key  # noqa: E402

shards = sorted(glob.glob(r"D:\KDT\기반바이오\rxrx3_1ch\data_raw\data\train-*.parquet"))
print(f"{len(shards)} shards present")
pf = pq.ParquetFile(shards[0])
print(f"\nfile: {os.path.basename(shards[0])}")
print(f"rows: {pf.metadata.num_rows:,} | row_groups: {pf.metadata.num_row_groups}")
print("\nschema:")
print(pf.schema_arrow)

batch = next(pf.iter_batches(batch_size=14))
keys = batch.column("__key__").to_pylist()
imgs = batch.column("jp2").to_pylist()

print("\nfirst 14 keys -> parsed (well_id, site, channel):")
for k in keys:
    print(f"  {k!r:45s} -> {parse_key(k)}")

print("\njp2 cell type:", type(imgs[0]),
      (f"keys={list(imgs[0].keys())}" if isinstance(imgs[0], dict) else
       f"len={len(imgs[0])} head={bytes(imgs[0])[:12].hex()}"))

print("\ndecoded channel-1 images:")
for k, blob in list(zip(keys, imgs))[:8]:
    _, _, ch = parse_key(k)
    a = _decode_jp2(blob)
    print(f"  ch{ch}: shape={a.shape} dtype={a.dtype} "
          f"min={a.min()} max={a.max()} mean={a.mean():.1f} nonzero={np.count_nonzero(a)/a.size:.2%}")

# channel ordering check across the whole shard header
scan = next(pf.iter_batches(batch_size=600)).column("__key__").to_pylist()
chans = [parse_key(k)[2] for k in scan]
wells = [parse_key(k)[0] for k in scan]
print(f"\nchannel values seen: {sorted(set(chans))}")
print(f"first 24 channel sequence: {chans[:24]}")
print(f"rows per well in first 600: "
      f"{np.unique([wells.count(w) for w in dict.fromkeys(wells)][:-1], return_counts=True)}")
print(f"channel-1 rows in first 600: {chans.count(1)}  (expect 100)")
