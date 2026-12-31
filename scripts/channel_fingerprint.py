"""Empirically fingerprint each of the 6 channels from the raw images.

The channel -> stain mapping is not documented per-index anywhere official,
so instead we measure image statistics that differ characteristically between
Cell Painting stains:

  - nuclear DNA (Hoechst): few, round, well-separated bright objects;
    object count ~= cell count; LOW foreground area fraction
  - actin / ER / plasma-membrane stains: diffuse whole-cell coverage;
    HIGH foreground area fraction, few separable objects
  - nucleoli (Syto14): small puncta INSIDE nuclei -> high spatial overlap
    with the nuclear channel, but smaller objects
  - mitochondria: fine filamentous texture -> high high-frequency energy

Usage:
    python scripts/channel_fingerprint.py data_raw --n-wells 40
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

try:
    from imagecodecs import jpeg2k_decode
except ImportError:  # pragma: no cover
    jpeg2k_decode = None
    from io import BytesIO

    from PIL import Image


def decode(buf):
    if jpeg2k_decode is not None:
        return jpeg2k_decode(buf)
    return np.array(Image.open(BytesIO(buf)))


def parse_key(key: str):
    tail = key.rsplit("/", 1)[-1]
    parts = tail.split("_")
    return int(parts[-1])  # channel


def otsu(img):
    """Otsu threshold on a uint8 image."""
    hist = np.bincount(img.ravel(), minlength=256).astype(np.float64)
    total = hist.sum()
    omega = np.cumsum(hist) / total
    mu = np.cumsum(hist * np.arange(256)) / total
    mu_t = mu[-1]
    denom = omega * (1.0 - omega)
    with np.errstate(divide="ignore", invalid="ignore"):
        sigma_b = (mu_t * omega - mu) ** 2 / denom
    sigma_b[~np.isfinite(sigma_b)] = -1
    return int(np.argmax(sigma_b))


def count_objects(mask, min_px=30):
    """Connected components via iterative flood fill on a downsampled mask."""
    # downsample 4x for speed; nuclei are ~40-60 px across at 512x512
    m = mask[::2, ::2].copy()
    h, w = m.shape
    n = 0
    sizes = []
    stack = []
    for sy in range(h):
        for sx in range(w):
            if not m[sy, sx]:
                continue
            size = 0
            stack.append((sy, sx))
            m[sy, sx] = False
            while stack:
                y, x = stack.pop()
                size += 1
                for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    ny, nx = y + dy, x + dx
                    if 0 <= ny < h and 0 <= nx < w and m[ny, nx]:
                        m[ny, nx] = False
                        stack.append((ny, nx))
            if size * 4 >= min_px:
                n += 1
                sizes.append(size * 4)
    return n, (float(np.median(sizes)) if sizes else 0.0)


def hf_energy(img):
    """High-frequency energy: mean |laplacian| normalised by image std."""
    f = img.astype(np.float32)
    lap = (
        -4 * f[1:-1, 1:-1]
        + f[:-2, 1:-1] + f[2:, 1:-1] + f[1:-1, :-2] + f[1:-1, 2:]
    )
    s = f.std()
    return float(np.abs(lap).mean() / s) if s > 0 else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data_dir")
    ap.add_argument("--n-wells", type=int, default=40)
    args = ap.parse_args()

    shards = sorted(Path(args.data_dir).glob("data/*.parquet"))
    if not shards:
        print(f"no parquet shards under {args.data_dir}/data", file=sys.stderr)
        return 1
    print(f"reading {shards[0].name}")

    pf = pq.ParquetFile(shards[0])
    need = args.n_wells * 6
    imgs = {c: [] for c in range(1, 7)}
    got = 0
    for batch in pf.iter_batches(batch_size=96, columns=["__key__", "jp2"]):
        keys = batch.column("__key__").to_pylist()
        blobs = batch.column("jp2").to_pylist()
        for k, b in zip(keys, blobs):
            ch = parse_key(k)
            imgs[ch].append(decode(b["bytes"]))
            got += 1
        if got >= need:
            break

    n = min(len(v) for v in imgs.values())
    print(f"decoded {n} images per channel\n")

    stats = {}
    for ch in range(1, 7):
        fg, cnt, sz, hfe, mean = [], [], [], [], []
        for img in imgs[ch][:n]:
            t = otsu(img)
            mask = img > t
            fg.append(mask.mean())
            c, s = count_objects(mask)
            cnt.append(c)
            sz.append(s)
            hfe.append(hf_energy(img))
            mean.append(img.mean())
        stats[ch] = dict(
            fg=np.mean(fg), cnt=np.mean(cnt), sz=np.mean(sz),
            hf=np.mean(hfe), mean=np.mean(mean),
        )

    print(f"{'ch':>3} {'mean_int':>9} {'fg_area%':>9} {'n_obj':>7} "
          f"{'obj_px':>8} {'hi_freq':>8}")
    print("-" * 50)
    for ch in range(1, 7):
        s = stats[ch]
        print(f"{ch:>3} {s['mean']:>9.1f} {100*s['fg']:>9.1f} "
              f"{s['cnt']:>7.1f} {s['sz']:>8.0f} {s['hf']:>8.3f}")

    # spatial overlap of each channel's foreground with each other channel's
    print("\nforeground overlap (Jaccard) between channels, same well:")
    J = np.zeros((6, 6))
    for i in range(6):
        for j in range(6):
            vals = []
            for w in range(n):
                a = imgs[i + 1][w] > otsu(imgs[i + 1][w])
                b = imgs[j + 1][w] > otsu(imgs[j + 1][w])
                u = (a | b).sum()
                vals.append(((a & b).sum() / u) if u else 0.0)
            J[i, j] = np.mean(vals)
    print("     " + "".join(f"{c:>7}" for c in range(1, 7)))
    for i in range(6):
        print(f"ch{i+1:<3}" + "".join(f"{J[i, j]:>7.2f}" for j in range(6)))

    return 0


if __name__ == "__main__":
    sys.exit(main())
