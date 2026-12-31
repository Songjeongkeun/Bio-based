"""
OpenPhenom-S/16 embedding of rxrx3-core using an ARBITRARY SUBSET of the 6
Cell Painting channels.

Generalises scripts/embed_ch1.py from one channel to any subset, so that
leave-one-out experiments (e.g. "all channels except ch6") can be run without
retraining -- OpenPhenom is channel-agnostic and accepts any C.

Same pipeline as Recursion's official RxRx3-core_inference.ipynb:

  * 512x512 image -> 4 non-overlapping 256x256 crops (no resize, no center crop)
  * raw uint8 0-255 fed to model.predict (the model's Normalizer does /255 plus
    per-image per-channel InstanceNorm)
  * the 4 crop embeddings are averaged -> one 384-d vector per site
  * well_id = key.split('_')[0].replace('/','_').replace('Plate','')

Channels are selected by *parsing* the key suffix (_s{site}_{channel}) and the
requested channels for one (well_id, site) are buffered until all are present,
then stacked in ascending channel order. Row order in the shard therefore
cannot corrupt the stack -- unlike the official notebook's positional reshape.

Usage:
    python scripts/embed_subset.py --channels 1,2,3,4,5
    python scripts/embed_subset.py --channels 1,2,3,4,5 --limit-shards 2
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
OUT_TMPL = os.path.join(ROOT, "out", "OpenPhenom_{label}_rxrx3_core_embeddings.parquet")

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


def four_crops_multi(per_channel: dict, channels) -> np.ndarray:
    """{ch: 512x512} -> (4, C, 256, 256) uint8, crops in iter_border_patches order."""
    out = np.empty((N_CROPS, len(channels), PATCH, PATCH), dtype=np.uint8)
    for ci, ch in enumerate(channels):         # ascending channel order
        img = per_channel[ch]
        i = 0
        for x in (0, PATCH):
            for y in (0, PATCH):
                out[i, ci] = img[y:y + PATCH, x:x + PATCH]
                i += 1
    return out


# ----------------------------------------------------------------- dataset ---

class SubsetShards(IterableDataset):
    """Streams (4, C, 256, 256) stacks for the requested channel subset."""

    def __init__(self, shards, channels, row_batch=256):
        self.shards = shards
        self.channels = sorted(channels)
        self.cset = set(self.channels)
        self.row_batch = row_batch

    @staticmethod
    def _rows(shard, row_batch, max_batches=None):
        """Yield (well_id, site, channel, blob) from one shard."""
        pf = pq.ParquetFile(shard)
        cols = set(pf.schema_arrow.names)
        keycol = "__key__" if "__key__" in cols else next(c for c in cols if "key" in c.lower())
        imgcol = "jp2" if "jp2" in cols else next(c for c in cols if c != keycol)
        for i, tbl in enumerate(pf.iter_batches(batch_size=row_batch, columns=[keycol, imgcol])):
            if max_batches is not None and i >= max_batches:
                return
            keys = tbl.column(keycol).to_pylist()
            imgs = tbl.column(imgcol).to_pylist()
            for key, blob in zip(keys, imgs):
                well_id, site, channel = parse_key(key)
                yield well_id, site, channel, blob

    def __iter__(self):
        info = get_worker_info()
        # Contiguous blocks, NOT strided: a well whose channels straddle a shard
        # boundary can then still be reassembled, because both shards land in
        # the same worker. (rxrx3-core really does split wells this way -- e.g.
        # compound-001/Plate2/B36 has only channel 1 at the end of shard 0.)
        idx = list(range(len(self.shards)))
        if info is not None:
            idx = [b.tolist() for b in np.array_split(idx, info.num_workers)][info.id]
        if not idx:
            return
        shards = [self.shards[i] for i in idx]
        need = len(self.channels)

        buf = {}                                # (well_id, site) -> {ch: img}
        for shard in shards:                    # buffer carries across shards
            for well_id, site, channel, blob in self._rows(shard, self.row_batch):
                if channel not in self.cset:
                    continue
                slot = buf.setdefault((well_id, site), {})
                slot[channel] = _decode_jp2(blob)
                if len(slot) == need:
                    del buf[(well_id, site)]
                    yield four_crops_multi(slot, self.channels), well_id, site

        # Groups still open at the end of this worker's block have their
        # remaining channels at the start of the NEXT shard, which belongs to
        # another worker. Read just that shard's first batches to finish them.
        nxt = idx[-1] + 1
        if buf and nxt < len(self.shards):
            for well_id, site, channel, blob in self._rows(
                    self.shards[nxt], self.row_batch, max_batches=2):
                key = (well_id, site)
                if channel not in self.cset or key not in buf:
                    continue
                slot = buf[key]
                slot[channel] = _decode_jp2(blob)
                if len(slot) == need:
                    del buf[key]
                    yield four_crops_multi(slot, self.channels), well_id, site

        if buf:
            # A site genuinely missing a channel is dropped, not padded -- it
            # would otherwise produce a wrong-shaped stack.
            print(f"  WARNING worker {getattr(info, 'id', 0)}: {len(buf)} incomplete "
                  f"sites dropped, e.g. {list(buf)[:3]}", flush=True)


def collate(batch):
    crops = np.concatenate([b[0] for b in batch], axis=0)   # (B*4, C, 256, 256)
    return torch.from_numpy(crops), [b[1] for b in batch], [b[2] for b in batch]


# -------------------------------------------------------------------- main ---

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--channels", required=True,
                    help="comma-separated, e.g. 1,2,3,4,5 for everything but ch6")
    ap.add_argument("--label", default=None,
                    help="output label; default ch<digits>, e.g. ch12345")
    ap.add_argument("--limit-shards", type=int, default=0)
    ap.add_argument("--batch-sites", type=int, default=32)
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    channels = sorted({int(c) for c in args.channels.split(",") if c.strip()})
    if not channels or not all(1 <= c <= 6 for c in channels):
        sys.exit(f"bad --channels {args.channels!r}; want digits 1..6")
    label = args.label or "ch" + "".join(str(c) for c in channels)

    out_path = args.out or OUT_TMPL.format(label=label)
    if os.path.exists(out_path):
        print(f"[{label}] already exists, skipping: {out_path}", flush=True)
        return

    shards = sorted(glob.glob(SHARD_GLOB))
    if args.limit_shards:
        shards = shards[: args.limit_shards]
    if not shards:
        sys.exit(f"no shards matched {SHARD_GLOB}")
    print(f"[{label}] channels={channels}  {len(shards)} shards  "
          f"batch_sites={args.batch_sites}", flush=True)

    from transformers import AutoModel

    model = AutoModel.from_pretrained("recursionpharma/OpenPhenom", trust_remote_code=True)
    model.return_channelwise_embeddings = False
    model.eval()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(dev)
    print(f"[{label}] model on {dev}", flush=True)

    loader = DataLoader(
        SubsetShards(shards, channels),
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
        if n % (args.batch_sites * 100) < args.batch_sites:
            el = time.time() - t0
            eta = (222601 - n) / (n / el) / 60 if n else 0
            print(f"  [{label}] {n:,} sites | {n / el:.1f} sites/s | "
                  f"{el / 60:.1f} min | ETA {eta:.0f} min", flush=True)
            if dev == "cuda":
                print(f"      VRAM peak {torch.cuda.max_memory_allocated() / 2**30:.2f} GB",
                      flush=True)

    X = np.concatenate(feats, axis=0)
    df = pd.DataFrame(X, columns=[f"feature_{i}" for i in range(NUM_FEATURES)])
    df.insert(0, "well_id", well_ids)
    df.insert(1, "site", sites)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    df.to_parquet(out_path, index=False)

    print(f"[{label}] {len(df):,} rows, {df.well_id.nunique():,} unique wells", flush=True)
    print(f"[{label}] wrote {out_path}  ({(time.time() - t0) / 60:.1f} min)", flush=True)


if __name__ == "__main__":
    main()
