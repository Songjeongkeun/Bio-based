"""
OpenPhenom-S/16 embedding of rxrx3-core using ONE chosen fluorescence channel.

Mirrors Recursion's official RxRx3-core_inference.ipynb exactly, except that the
6-channel stack is replaced by a single channel:

  * 512x512 image -> 4 non-overlapping 256x256 crops (no resize, no center crop)
  * raw uint8 0-255 fed to model.predict (the model's own Normalizer does /255
    plus per-image per-channel InstanceNorm)
  * the 4 crop embeddings are averaged -> one 384-d vector per site
  * well_id = key.split('_')[0].replace('/','_').replace('Plate','')
      "compound-001/Plate1/AA15_s1_1" -> "compound-001_1_AA15"

Unlike the official notebook, channel selection is done by *parsing* the key
suffix (_s{site}_{channel}) rather than by relying on row position, so a shard
whose rows are not in strict channel order cannot silently corrupt the result.

Usage:
    python scripts/embed_ch1.py --channel 1
    python scripts/embed_ch1.py --channel 3 --batch-sites 128 --workers 5
"""

import argparse
import glob
import io
import os
import sys
import time

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
from torch.utils.data import DataLoader, IterableDataset, get_worker_info

ROOT = r"D:\KDT\기반바이오\rxrx3_1ch"
SHARD_GLOB = os.path.join(ROOT, "data_raw", "data", "train-*.parquet")
OUT_TMPL = os.path.join(ROOT, "out", "OpenPhenom_ch{ch}_rxrx3_core_embeddings.parquet")

PATCH = 256
N_CROPS = 4
NUM_FEATURES = 384


# ---------------------------------------------------------------- decoding ---

def _decode_jp2(blob) -> np.ndarray:
    """Decode one JPEG-2000 cell into a 2-D uint8 array."""
    if isinstance(blob, dict):                 # datasets Image feature struct
        blob = blob.get("bytes") or blob.get("path")
    if isinstance(blob, str):                  # a path, not bytes
        with open(blob, "rb") as fh:
            blob = fh.read()
    if not isinstance(blob, (bytes, bytearray, memoryview)):
        raise TypeError(f"unexpected jp2 cell type: {type(blob)}")

    try:
        import imagecodecs
        arr = imagecodecs.jpeg2k_decode(bytes(blob))
    except Exception:
        from PIL import Image
        arr = np.array(Image.open(io.BytesIO(bytes(blob))))

    arr = np.asarray(arr)
    if arr.ndim == 3:                          # (H, W, 1) -> (H, W)
        arr = arr[..., 0]
    if arr.dtype != np.uint8:                  # 16-bit source -> scale to 8-bit
        arr = arr.astype(np.float32)
        hi = float(arr.max()) or 1.0
        arr = (arr / hi * 255.0).astype(np.uint8)
    return arr


def parse_key(key: str):
    """'compound-001/Plate1/AA15_s1_1' -> (well_id, site, channel)."""
    tail = key.rsplit("/", 1)[-1]              # 'AA15_s1_1'
    parts = tail.split("_")
    channel = int(parts[-1])
    site = parts[-2]
    well_id = key.split("_")[0].replace("/", "_").replace("Plate", "")
    return well_id, site, channel


def four_crops(img: np.ndarray) -> np.ndarray:
    """512x512 -> (4, 1, 256, 256) uint8, matching iter_border_patches order."""
    out = np.empty((N_CROPS, 1, PATCH, PATCH), dtype=np.uint8)
    i = 0
    for x in (0, PATCH):
        for y in (0, PATCH):
            out[i, 0] = img[y:y + PATCH, x:x + PATCH]
            i += 1
    return out


# ----------------------------------------------------------------- dataset ---

class ChannelShards(IterableDataset):
    """Streams one channel's sites out of the parquet shards, one shard per worker."""

    def __init__(self, shards, channel, row_batch=256):
        self.shards = shards
        self.channel = channel
        self.row_batch = row_batch

    def __iter__(self):
        info = get_worker_info()
        shards = self.shards
        if info is not None:
            shards = shards[info.id::info.num_workers]
        for shard in shards:
            pf = pq.ParquetFile(shard)
            cols = set(pf.schema_arrow.names)
            keycol = "__key__" if "__key__" in cols else next(c for c in cols if "key" in c.lower())
            imgcol = "jp2" if "jp2" in cols else next(c for c in cols if c != keycol)
            for tbl in pf.iter_batches(batch_size=self.row_batch, columns=[keycol, imgcol]):
                keys = tbl.column(keycol).to_pylist()
                imgs = tbl.column(imgcol).to_pylist()
                for key, blob in zip(keys, imgs):
                    well_id, site, channel = parse_key(key)
                    if channel != self.channel:
                        continue
                    yield four_crops(_decode_jp2(blob)), well_id, site


def collate(batch):
    crops = np.concatenate([b[0] for b in batch], axis=0)   # (B*4, 1, 256, 256)
    return torch.from_numpy(crops), [b[1] for b in batch], [b[2] for b in batch]


# -------------------------------------------------------------------- main ---

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--channel", type=int, required=True, choices=range(1, 7),
                    help="1=Hoechst/DNA, 2..6 = the other Cell Painting stains")
    ap.add_argument("--limit-shards", type=int, default=0)
    ap.add_argument("--batch-sites", type=int, default=128)
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    out_path = args.out or OUT_TMPL.format(ch=args.channel)
    if os.path.exists(out_path):
        print(f"[ch{args.channel}] already exists, skipping: {out_path}", flush=True)
        return

    shards = sorted(glob.glob(SHARD_GLOB))
    if args.limit_shards:
        shards = shards[: args.limit_shards]
    if not shards:
        sys.exit(f"no shards matched {SHARD_GLOB}")
    print(f"[ch{args.channel}] {len(shards)} shards", flush=True)

    from transformers import AutoModel

    model = AutoModel.from_pretrained("recursionpharma/OpenPhenom", trust_remote_code=True)
    model.return_channelwise_embeddings = False
    model.eval()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(dev)
    print(f"[ch{args.channel}] model on {dev}", flush=True)

    loader = DataLoader(
        ChannelShards(shards, args.channel),
        batch_size=args.batch_sites,
        shuffle=False,
        num_workers=args.workers,
        collate_fn=collate,
        prefetch_factor=4 if args.workers else None,
        persistent_workers=False,
    )

    feats, well_ids, sites = [], [], []
    n, t0 = 0, time.time()
    for crops, wids, sts in loader:
        crops = crops.to(dev, non_blocking=True)
        with torch.no_grad():
            if dev == "cuda":
                with torch.amp.autocast("cuda"):
                    latent = model.predict(crops)
            else:
                latent = model.predict(crops)
        latent = latent.float().view(-1, N_CROPS, NUM_FEATURES).mean(dim=1)
        feats.append(latent.cpu().numpy())
        well_ids.extend(wids)
        sites.extend(sts)
        n += len(wids)
        if n % (args.batch_sites * 50) < args.batch_sites:
            el = time.time() - t0
            print(f"  [ch{args.channel}] {n:,} sites | {n / el:.1f} sites/s | {el / 60:.1f} min",
                  flush=True)

    X = np.concatenate(feats, axis=0)
    df = pd.DataFrame(X, columns=[f"feature_{i}" for i in range(NUM_FEATURES)])
    df.insert(0, "well_id", well_ids)
    df.insert(1, "site", sites)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    df.to_parquet(out_path, index=False)

    print(f"[ch{args.channel}] {len(df):,} rows, {df.well_id.nunique():,} unique wells", flush=True)
    print(f"[ch{args.channel}] wrote {out_path}  ({(time.time() - t0) / 60:.1f} min)", flush=True)


if __name__ == "__main__":
    main()
