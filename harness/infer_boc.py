"""DINO-BoC (Channel-Adaptive DINO) inference over RxRx3-core.

Produces a contract-compliant embeddings parquet that `harness.run score` eats
directly. Nothing here touches the scoring path -- preprocessing, tiling and
pooling are inference-side decisions and get recorded in the sidecar JSON so a
results row can be traced to them.

Weights are not on a public CDN. Request them (FAIR Noncommercial Research
License) at
    https://ai.meta.com/resources/models-and-libraries/cell-dino-downloads/
and pass the emailed URL with --weights-url, or a downloaded file with
--weights-path. Use wget, not a browser, as the repo instructs.

    # validate the whole path before the weights arrive (random init)
    python -m harness.infer_boc --random-init --limit 64 --out data_raw/_smoke.parquet

    # measure throughput, then estimate the full run
    python -m harness.infer_boc --random-init --estimate

    # the real thing
    python -m harness.infer_boc --weights-url "<URL from the email>" \
        --out data_raw/DINOBoC_rxrx3_core_embeddings.parquet

Why the defaults are what they are:

* `--n-blocks 1`  The paper's evaluation concatenates the last 4 blocks' CLS
  tokens. After channel-mean pooling that is 4 x 1024 = 4096 dims, over the
  task's 2048 cap, and it is a *tuned* choice -- using it for BoC while
  OpenPhenom gets a plain final-layer embedding biases the comparison. Final
  layer only is the honest primary; run 4 as a labelled arm.
* `--pool channel_mean`  `get_intermediate_layers` returns CLS as (B, C*D),
  channels concatenated in channel order. Concatenation makes the length depend
  on the channel count (6 x 1024 = 6144) and makes the vector order-dependent.
  Averaging over the channel axis fixes both.
* `--crop tile4`  Matches what the RxRx3-core paper does for OpenPhenom: four
  256x256 tiles of the 512x512 image, embeddings averaged.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F

from . import config as cfg

KEY_RE = re.compile(r"^(?P<exp>.+)/Plate(?P<plate>\d+)/(?P<addr>[A-Z]+\d+)_s(?P<site>\d+)_(?P<ch>\d+)$")
N_CHANNELS = 6
RAW_SIZE = 512


# --------------------------------------------------------------------------
# data
# --------------------------------------------------------------------------
def _decode(raw: bytes) -> np.ndarray:
    import imagecodecs

    return imagecodecs.imread(raw)


def _iter_raw_wells(shard_dir: Path, limit: int | None = None,
                    skip: set[str] | None = None):
    """Yield (well_id, [6 undecoded blobs]) in channel order.

    Rows arrive as one channel per row, six consecutive rows per well, but we
    group explicitly rather than trusting that order -- and buffer across shard
    boundaries, since a well can straddle two files.

    `skip` drops wells a checkpoint already holds. The drop happens here, before
    any JP2 is decoded, so resuming costs a parquet scan and nothing more. The
    well is popped from the buffer either way, or it would later trip the
    "never reached 6 channels" check. `limit` counts wells actually yielded,
    so on a resume it means "this many more".
    """
    shards = sorted(shard_dir.glob("train-*.parquet"))
    if not shards:
        raise FileNotFoundError(f"no image shards under {shard_dir}")

    buf: dict[str, dict[int, bytes]] = {}
    produced = 0
    for shard in shards:
        pf = pq.ParquetFile(shard)
        for batch in pf.iter_batches(batch_size=512, columns=["__key__", "jp2"]):
            d = batch.to_pydict()
            for key, blob in zip(d["__key__"], d["jp2"]):
                m = KEY_RE.match(key)
                if not m:
                    raise ValueError(f"unparseable image key: {key!r}")
                well = f"{m['exp']}_{m['plate']}_{m['addr']}"
                buf.setdefault(well, {})[int(m["ch"])] = blob["bytes"]
                if len(buf[well]) == N_CHANNELS:
                    chans = buf.pop(well)
                    if skip and well in skip:
                        continue
                    yield well, [chans[c] for c in range(1, N_CHANNELS + 1)]
                    produced += 1
                    if limit and produced >= limit:
                        return
    if buf:
        incomplete = {w: sorted(c) for w, c in list(buf.items())[:5]}
        raise ValueError(f"{len(buf)} wells never reached 6 channels, e.g. {incomplete}")


def iter_well_batches(
    shard_dir: Path,
    batch_wells: int,
    *,
    limit: int | None = None,
    workers: int = 8,
    prefetch: int = 3,
    skip: set[str] | None = None,
):
    """Yield (ids, uint8 array (B, 6, 512, 512)), decoding ahead of the GPU.

    JP2 decode is the CPU-side bottleneck: measured ~25 ms per well against
    ~23 ms per GPU view. `imagecodecs` releases the GIL, so threads scale (480
    images: 246 img/s on one thread, 1329 on eight) and there is no reason to
    pay for processes and blob pickling.

    A producer thread does the parquet read and grouping, hands each batch's 36
    blobs to a thread pool, and parks finished batches on a bounded queue so
    decoding of batch N+1 overlaps the forward pass of batch N. Well order is
    unchanged from the sequential path.

    workers=0 decodes inline on the consumer thread (debugging / parity checks).
    """
    raw = _iter_raw_wells(shard_dir, limit, skip)

    def batches_of_raw():
        ids, blobs = [], []
        for well, chans in raw:
            ids.append(well)
            blobs.extend(chans)
            if len(ids) >= batch_wells:
                yield ids, blobs
                ids, blobs = [], []
        if ids:
            yield ids, blobs

    def assemble(ids: list[str], flat: list[np.ndarray]) -> tuple[list[str], np.ndarray]:
        arr = np.stack(flat).reshape(len(ids), N_CHANNELS, RAW_SIZE, RAW_SIZE)
        if arr.dtype != np.uint8:
            raise ValueError(f"expected uint8 images, got {arr.dtype}")
        return ids, arr

    if workers <= 0:
        for ids, blobs in batches_of_raw():
            yield assemble(ids, [_decode(b) for b in blobs])
        return

    import queue
    import threading
    from concurrent.futures import ThreadPoolExecutor

    out: queue.Queue = queue.Queue(maxsize=max(1, prefetch))
    DONE = object()

    def produce(pool: ThreadPoolExecutor):
        try:
            for ids, blobs in batches_of_raw():
                out.put(assemble(ids, list(pool.map(_decode, blobs))))
        except BaseException as exc:  # surface it on the consumer thread
            out.put(exc)
        else:
            out.put(DONE)

    with ThreadPoolExecutor(workers, thread_name_prefix="jp2") as pool:
        t = threading.Thread(target=produce, args=(pool,), daemon=True)
        t.start()
        while True:
            item = out.get()
            if item is DONE:
                break
            if isinstance(item, BaseException):
                raise item
            yield item
        t.join()


# --------------------------------------------------------------------------
# preprocessing -- must match notebooks/cell_dino/inference.ipynb
# --------------------------------------------------------------------------
def self_normalize(x: torch.Tensor) -> torch.Tensor:
    """Per-image, per-channel standardisation, exactly as Cell-DINO trains with.

    OpenPhenom's per-channel self-standardisation is the same operation, so both
    models in the comparison can share this.
    """
    x = x / 255.0
    m = x.mean((-2, -1), keepdim=True)
    s = x.std((-2, -1), unbiased=False, keepdim=True)
    return (x - m) / (s + 1e-7)


def to_views(batch: torch.Tensor, crop: str, size: int) -> torch.Tensor:
    """(B, C, 512, 512) -> (B, V, C, size, size); V views per well."""
    b, c, h, w = batch.shape
    if crop == "tile4":
        half = h // 2
        tiles = [
            batch[:, :, :half, :half], batch[:, :, :half, half:],
            batch[:, :, half:, :half], batch[:, :, half:, half:],
        ]
        views = torch.stack(tiles, dim=1)                      # B, 4, C, 256, 256
    elif crop == "resize":
        views = batch.unsqueeze(1)                             # B, 1, C, 512, 512
    elif crop == "center":
        o = (h - 2 * (h // 4)) // 2
        views = batch[:, :, o:o + h // 2, o:o + w // 2].unsqueeze(1)
    else:
        raise ValueError(f"unknown crop {crop!r}")

    v = views.shape[1]
    flat = views.reshape(b * v, c, views.shape[-2], views.shape[-1])
    if flat.shape[-1] != size:
        flat = F.interpolate(flat, size=(size, size), mode="bilinear",
                             align_corners=False, antialias=True)
    return flat.reshape(b, v, c, size, size)


# --------------------------------------------------------------------------
# model
# --------------------------------------------------------------------------
def load_model(repo_dir: Path, *, url: str | None, path: str | None, random_init: bool):
    kwargs = dict(source="local", channel_adaptive=True)
    if random_init:
        kwargs["pretrained"] = False
    elif url:
        kwargs["pretrained_url"] = url
    elif path:
        kwargs["pretrained_path"] = path
    else:
        raise SystemExit(
            "need --weights-url, --weights-path or --random-init.\n"
            "Request weights at "
            "https://ai.meta.com/resources/models-and-libraries/cell-dino-downloads/"
        )
    return torch.hub.load(str(repo_dir), "channel_adaptive_dino_vitl16", **kwargs)


@torch.inference_mode()
def embed_batch(model, views: torch.Tensor, *, n_blocks: int, pool: str, avgpool: bool) -> torch.Tensor:
    """(B, V, C, S, S) -> (B, D_out), averaged over views."""
    b, v, c, s, _ = views.shape
    x = views.reshape(b * v, c, s, s)

    # BoC lives only in get_intermediate_layers: forward_features has no
    # channel branch and would push 6 channels into an in_chans=1 patch_embed.
    out = model.get_intermediate_layers(x, n=n_blocks, return_class_token=True)

    feats = []
    for patch_tokens, cls_tokens in out:
        # cls_tokens: (B*V, C*D) -- channels concatenated in channel order
        d = cls_tokens.shape[-1] // c
        cls = cls_tokens.reshape(b * v, c, d)
        feats.append(cls.mean(1) if pool == "channel_mean" else cls.reshape(b * v, -1))
        if avgpool:
            # patch_tokens: (B*V, C, N, D) -> mean over patches, then channels
            p = patch_tokens.mean(-2)
            feats.append(p.mean(1) if pool == "channel_mean" else p.reshape(b * v, -1))

    z = torch.cat(feats, dim=-1).reshape(b, v, -1)
    return z.mean(1).float()


# --------------------------------------------------------------------------
# checkpointing
# --------------------------------------------------------------------------
# The full run is hours long and accumulated everything in memory until the
# final write, so any interruption cost the whole job. Shards are flushed as we
# go and a restart skips what they already hold.
SHARD_GLOB = "part-*.parquet"
RUN_META = "run.json"


def _weights_tag(args) -> str:
    """Identify the weights without the signed URL's query string, which is
    freshly generated per download request and would differ on every resume."""
    if args.random_init:
        return "RANDOM_INIT"
    src = args.weights_url or args.weights_path or ""
    return src.split("?")[0].replace("\\", "/").rsplit("/", 1)[-1]


def _fingerprint(args, n_params: int) -> dict:
    """What must not change between a run and its resume. Mixing shards from
    two configurations would silently produce a parquet that is neither."""
    return {
        "model": "channel_adaptive_dino_vitl16",
        "weights": _weights_tag(args),
        "n_params": n_params,
        "crop": args.crop,
        "size": args.size,
        "n_blocks": args.n_blocks,
        "pool": args.pool,
        "avgpool": args.avgpool,
    }


def _load_done(ckpt_dir: Path, fingerprint: dict) -> list[str]:
    """Well ids the shards already hold, after proving it is the same run."""
    meta = ckpt_dir / RUN_META
    if meta.exists():
        stored = json.loads(meta.read_text(encoding="utf-8"))
        if stored != fingerprint:
            diff = {k: f"{stored.get(k)!r} -> {fingerprint.get(k)!r}"
                    for k in sorted(set(stored) | set(fingerprint))
                    if stored.get(k) != fingerprint.get(k)}
            raise SystemExit(
                f"checkpoint at {ckpt_dir} came from a different configuration:\n"
                + "".join(f"    {k}: {v}\n" for k, v in diff.items())
                + "  delete that directory to start over, or pass --checkpoint-dir elsewhere"
            )

    done: list[str] = []
    for shard in sorted(ckpt_dir.glob(SHARD_GLOB)):
        done.extend(pq.read_table(shard, columns=[cfg.WELL_COL])[cfg.WELL_COL].to_pylist())
    if len(set(done)) != len(done):
        raise SystemExit(
            f"duplicate well ids across the shards in {ckpt_dir} -- "
            "delete the directory and start over"
        )
    return done


def _frame(ids: list[str], feats: np.ndarray) -> pd.DataFrame:
    df = pd.DataFrame(feats.astype(np.float32),
                      columns=[f"{cfg.FEATURE_PREFIX}{i}" for i in range(feats.shape[1])])
    df.insert(0, cfg.WELL_COL, ids)
    return df


def _write_shard(ckpt_dir: Path, index: int, ids: list[str], feats: np.ndarray) -> Path:
    """Write one shard via a temp name, so a kill mid-write cannot leave a
    truncated file that a later resume would read as complete."""
    final = ckpt_dir / f"part-{index:05d}.parquet"
    tmp = final.with_name(final.name + ".tmp")
    _frame(ids, feats).to_parquet(tmp, index=False)
    tmp.replace(final)
    return final


def _merge_shards(ckpt_dir: Path) -> tuple[list[str], np.ndarray]:
    shards = sorted(ckpt_dir.glob(SHARD_GLOB))
    if not shards:
        return [], np.empty((0, 0), np.float32)
    df = pd.concat([pd.read_parquet(s) for s in shards], ignore_index=True)
    feat_cols = sorted((c for c in df.columns if c.startswith(cfg.FEATURE_PREFIX)),
                       key=lambda c: int(c.rsplit("_", 1)[1]))
    return df[cfg.WELL_COL].tolist(), df[feat_cols].to_numpy(np.float32)


# --------------------------------------------------------------------------
# driver
# --------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="harness.infer_boc", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--repo-dir", default=str(cfg.PROJECT_ROOT / "dinov2"),
                   help="local clone of facebookresearch/dinov2")
    w = p.add_mutually_exclusive_group()
    w.add_argument("--weights-url", help="URL from the cell-dino-downloads email")
    w.add_argument("--weights-path", help="downloaded checkpoint")
    w.add_argument("--random-init", action="store_true",
                   help="untrained weights -- validates the path, scores nothing")
    p.add_argument("--out", help="output parquet (required unless --estimate)")
    p.add_argument("--crop", default="tile4", choices=["tile4", "resize", "center"])
    p.add_argument("--size", type=int, default=224, help="model input size")
    p.add_argument("--n-blocks", type=int, default=1, help="last N blocks' CLS tokens")
    p.add_argument("--pool", default="channel_mean", choices=["channel_mean", "cls_concat"])
    p.add_argument("--avgpool", action="store_true", help="also use channel-avgpooled patch tokens")
    p.add_argument("--batch-wells", type=int, default=4)
    p.add_argument("--workers", type=int, default=8,
                   help="JP2 decode threads; 0 decodes inline on the main thread")
    p.add_argument("--prefetch", type=int, default=3, help="batches queued ahead of the GPU")
    p.add_argument("--checkpoint-dir",
                   help="shard directory for crash recovery; defaults to <out>.shards")
    p.add_argument("--checkpoint-every", type=int, default=10_000,
                   help="flush a shard every N wells; 0 keeps everything in memory "
                        "and loses the whole run if it dies")
    p.add_argument("--limit", type=int,
                   help="stop after N wells (smoke test); on a resume, N *more* wells")
    p.add_argument("--estimate", action="store_true", help="measure throughput, project the full run, exit")
    p.add_argument("--seed", type=int, default=0,
                   help="seeds --random-init weights, so two runs are comparable")
    p.add_argument("--fp16", action="store_true", default=True)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args(argv)

    if args.estimate and not args.limit:
        args.limit = 32
    if not args.estimate and not args.out:
        p.error("--out is required unless --estimate")

    repo_dir = Path(args.repo_dir)
    if not (repo_dir / "hubconf.py").exists():
        raise SystemExit(
            f"no dinov2 clone at {repo_dir}\n"
            "  git clone https://github.com/facebookresearch/dinov2 "
            f"{repo_dir}"
        )

    print(f"device={args.device}  crop={args.crop}@{args.size}  n_blocks={args.n_blocks}  "
          f"pool={args.pool}  avgpool={args.avgpool}  workers={args.workers}")
    torch.manual_seed(args.seed)  # only matters for --random-init
    model = load_model(repo_dir, url=args.weights_url, path=args.weights_path,
                       random_init=args.random_init)
    model.eval().to(args.device)
    if args.fp16 and args.device.startswith("cuda"):
        model.half()
    n_params = sum(q.numel() for q in model.parameters())
    print(f"  {n_params/1e6:.1f}M parameters")
    if args.random_init:
        print("  !! RANDOM INIT -- output is for path validation only, never for a results row")

    ckpt_dir: Path | None = None
    if not args.estimate and args.checkpoint_every > 0:
        ckpt_dir = Path(args.checkpoint_dir) if args.checkpoint_dir \
            else Path(args.out).with_suffix(".shards")

    done: list[str] = []
    shard_i = 0
    if ckpt_dir is not None:
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        fingerprint = _fingerprint(args, n_params)
        done = _load_done(ckpt_dir, fingerprint)
        (ckpt_dir / RUN_META).write_text(json.dumps(fingerprint, indent=2), encoding="utf-8")
        shard_i = len(list(ckpt_dir.glob(SHARD_GLOB)))
        print(f"  checkpoints in {ckpt_dir} every {args.checkpoint_every:,} wells")
        if done:
            print(f"  resuming: {len(done):,} wells already done, "
                  f"{cfg.N_WELLS - len(done):,} to go")

    skip = set(done)
    pending_ids: list[str] = []
    pending_rows: list[np.ndarray] = []
    n_new = 0
    t0 = time.time()
    dtype = torch.float16 if (args.fp16 and args.device.startswith("cuda")) else torch.float32

    batches = iter_well_batches(
        cfg.DATA_DIR / "data", args.batch_wells,
        limit=args.limit, workers=args.workers, prefetch=args.prefetch,
        skip=skip or None,
    )
    for batch_ids, imgs in batches:
        x = torch.from_numpy(imgs).to(args.device)
        # normalise and resample in fp32 -- a per-image std in fp16 loses
        # meaningful precision on 512x512 -- then cast for the forward pass
        x = self_normalize(x.float())
        views = to_views(x, args.crop, args.size).to(dtype)
        z = embed_batch(model, views, n_blocks=args.n_blocks, pool=args.pool,
                        avgpool=args.avgpool)
        pending_rows.append(z.cpu().numpy())
        pending_ids.extend(batch_ids)
        n_new += len(batch_ids)

        if ckpt_dir is not None and len(pending_ids) >= args.checkpoint_every:
            path = _write_shard(ckpt_dir, shard_i, pending_ids,
                                np.concatenate(pending_rows))
            shard_i += 1
            pending_ids, pending_rows = [], []
            print(f"  checkpoint -> {path.name}  ({len(done) + n_new:,} wells safe)",
                  flush=True)

        if n_new % (args.batch_wells * 25) == 0:
            rate = n_new / (time.time() - t0)
            eta = (cfg.N_WELLS - len(done) - n_new) / rate / 3600 if rate else 0
            print(f"  {len(done) + n_new:,} wells  {rate:.1f} wells/s  eta {eta:.1f} h",
                  flush=True)

    elapsed = time.time() - t0
    rate = n_new / elapsed if elapsed else 0.0

    if ckpt_dir is not None:
        if pending_ids:
            _write_shard(ckpt_dir, shard_i, pending_ids, np.concatenate(pending_rows))
            shard_i += 1
        ids, feats = _merge_shards(ckpt_dir)
    else:
        ids = pending_ids
        feats = np.concatenate(pending_rows) if pending_rows \
            else np.empty((0, 0), np.float32)

    print(f"\n{n_new} wells in {elapsed:.1f}s  ({rate:.2f} wells/s)  dim={feats.shape[1]}")
    if done:
        print(f"  {len(ids)} wells total with the {len(done)} carried from checkpoints")

    if args.estimate:
        total = cfg.N_WELLS / rate if rate else float("inf")
        print(f"\nfull run projection for {cfg.N_WELLS:,} wells:")
        print(f"  {total/3600:.1f} h at this rate")
        print(f"  forward passes: {cfg.N_WELLS * N_CHANNELS * views_per(args.crop):,} "
              f"({N_CHANNELS} channels x {views_per(args.crop)} views per well)")
        if feats.shape[1] > 2048:
            print(f"  !! dim {feats.shape[1]} exceeds the 2048 cap")
        return 0

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    _frame(ids, feats).to_parquet(out, index=False)

    sidecar = out.with_suffix(".json")
    sidecar.write_text(json.dumps({
        "model": "channel_adaptive_dino_vitl16",
        "weights": "RANDOM_INIT" if args.random_init else (args.weights_url or args.weights_path),
        "n_params": n_params,
        "crop": args.crop, "size": args.size, "n_blocks": args.n_blocks,
        "pool": args.pool, "avgpool": args.avgpool,
        "dim": int(feats.shape[1]), "n_wells": len(ids),
        "batch_wells": args.batch_wells, "workers": args.workers, "prefetch": args.prefetch,
        # timings cover only the wells computed by this invocation; a resumed
        # run carries the rest in from shards and never recomputes them
        "wells_this_run": n_new, "wells_resumed": len(done),
        "seconds": round(elapsed, 1), "wells_per_s": round(rate, 3),
        "checkpoint_every": args.checkpoint_every,
        "checkpoint_shards": shard_i,
        "preprocess": "self_normalize (x/255, per-image per-channel standardise)",
    }, indent=2), encoding="utf-8")

    print(f"wrote {out}")
    print(f"       {sidecar}")
    if len(ids) != cfg.N_WELLS:
        print(f"\n!! {len(ids)} of {cfg.N_WELLS} wells -- harness.run score will reject this file")
    if feats.shape[1] > 2048:
        print(f"!! dim {feats.shape[1]} exceeds the 2048 cap; use --pool channel_mean "
              "and/or fewer blocks")
    return 0


def views_per(crop: str) -> int:
    return 4 if crop == "tile4" else 1


if __name__ == "__main__":
    sys.exit(main())
