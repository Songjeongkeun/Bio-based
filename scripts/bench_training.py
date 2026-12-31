"""Measure the real cost of CONTINUED MAE pretraining from the OpenPhenom checkpoint.

The comparison plan budgets "학습 N회" without a measured step cost. This times an
actual forward+backward+optimizer step on this machine so the 2군 experiments can
be scheduled against a real number instead of a guess.

Uses random pixel tensors: the step cost depends on shape and masking, not on the
image content, and this keeps the measurement independent of disk speed.

Usage:
    python scripts/bench_training.py --channels 6 --batch 4 8 16
"""
import argparse
import time

import torch

N_WELLS = 222_601
CROPS_PER_SITE = 4
PATCH = 256


def bench(model, dev, C, B, steps=12, warmup=4, amp=True):
    """-> (crops/s, peak GB) for one optimizer step of batch B crops."""
    opt = torch.optim.AdamW(model.parameters(), lr=1e-5)
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    torch.cuda.reset_peak_memory_stats()
    t0 = None
    for i in range(warmup + steps):
        imgs = torch.randint(0, 255, (B, C, PATCH, PATCH), dtype=torch.uint8, device=dev)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", enabled=amp):
            latent, recon, mask = model(imgs.clone())
            loss, _ = model.compute_MAE_loss(recon, imgs.float(), mask)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        if i == warmup - 1:
            torch.cuda.synchronize()
            t0 = time.time()
    torch.cuda.synchronize()
    el = time.time() - t0
    return steps * B / el, torch.cuda.max_memory_allocated() / 2**30


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--channels", type=int, default=6)
    ap.add_argument("--batch", type=int, nargs="+", default=[4, 8, 16])
    ap.add_argument("--mask-ratio", type=float, default=None,
                    help="released ckpt ships mask_ratio=0.0 (inference); "
                         "MAE pretraining needs 0.75")
    args = ap.parse_args()

    from transformers import AutoModel
    model = AutoModel.from_pretrained("recursionpharma/OpenPhenom", trust_remote_code=True)
    dev = "cuda"
    if args.mask_ratio is not None:
        model.mask_ratio = args.mask_ratio
    model.to(dev).train()
    n = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"OpenPhenom-S/16  {n:.1f}M params   mask_ratio={model.mask_ratio}   "
          f"fourier_weight={model.fourier_loss_weight}")
    print(f"GPU: {torch.cuda.get_device_name(0)}  "
          f"{torch.cuda.get_device_properties(0).total_memory / 2**30:.1f} GB\n")

    crops_total = N_WELLS * CROPS_PER_SITE
    print(f"{'C':>2} {'batch':>6} {'crops/s':>9} {'VRAM GB':>8} {'1 epoch':>10}")
    print("-" * 42)
    best = {}
    for B in args.batch:
        try:
            cps, gb = bench(model, dev, args.channels, B)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            print(f"{args.channels:>2} {B:>6} {'OOM':>9}")
            continue
        hrs = crops_total / cps / 3600
        print(f"{args.channels:>2} {B:>6} {cps:>9.1f} {gb:>8.2f} {hrs:>9.1f}h")
        if not best or cps > best["cps"]:
            best = dict(B=B, cps=cps, gb=gb, hrs=hrs)
        torch.cuda.empty_cache()

    if best:
        print(f"\nbest: batch {best['B']}, {best['cps']:.1f} crops/s, "
              f"{best['gb']:.2f} GB, {best['hrs']:.1f} h/epoch")
        print(f"  ({crops_total:,} crops = {N_WELLS:,} wells x {CROPS_PER_SITE} crops)")
        for ep in (1, 5, 10, 20):
            print(f"  {ep:>2} epoch(s): {best['hrs'] * ep:6.1f} h  "
                  f"= {best['hrs'] * ep / 24:4.1f} days")


if __name__ == "__main__":
    main()
