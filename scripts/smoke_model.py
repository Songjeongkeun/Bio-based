"""Verify OpenPhenom accepts 1-channel 256x256 uint8 input and returns 384-d embeddings."""
import time

import numpy as np
import torch
from transformers import AutoModel

model = AutoModel.from_pretrained("recursionpharma/OpenPhenom", trust_remote_code=True)
model.return_channelwise_embeddings = False
model.eval()
dev = "cuda" if torch.cuda.is_available() else "cpu"
model.to(dev)
nparam = sum(p.numel() for p in model.parameters())
print(f"loaded on {dev} | {nparam/1e6:.1f}M params")

g = torch.Generator().manual_seed(0)
for C in (1, 6):
    x = torch.randint(0, 256, (8, C, 256, 256), dtype=torch.uint8, generator=g).to(dev)
    with torch.no_grad(), torch.amp.autocast("cuda", enabled=(dev == "cuda")):
        out = model.predict(x)
    print(f"  C={C}: in {tuple(x.shape)} {x.dtype} -> out {tuple(out.shape)} {out.dtype}")
    assert out.shape == (8, 384), f"expected (8,384), got {tuple(out.shape)}"

# determinism / sanity: same input twice -> same output
x = torch.randint(0, 256, (4, 1, 256, 256), dtype=torch.uint8, generator=g).to(dev)
with torch.no_grad(), torch.amp.autocast("cuda", enabled=(dev == "cuda")):
    a = model.predict(x).float().cpu().numpy()
    b = model.predict(x).float().cpu().numpy()
print(f"  deterministic: max|a-b| = {np.abs(a - b).max():.2e}")
print(f"  embedding stats: mean {a.mean():+.4f} std {a.std():.4f} "
      f"min {a.min():+.3f} max {a.max():+.3f}")

# throughput at the batch size we will use: 128 sites x 4 crops = 512 images
if dev == "cuda":
    x = torch.randint(0, 256, (512, 1, 256, 256), dtype=torch.uint8, generator=g).to(dev)
    with torch.no_grad(), torch.amp.autocast("cuda"):
        model.predict(x)                       # warm-up
        torch.cuda.synchronize()
        t0 = time.time()
        for _ in range(3):
            model.predict(x)
        torch.cuda.synchronize()
    el = (time.time() - t0) / 3
    print(f"  512x(1,256,256) fwd: {el*1000:.0f} ms -> {512/el:,.0f} crops/s "
          f"= {128/el:,.0f} sites/s")
    print(f"  peak VRAM: {torch.cuda.max_memory_allocated()/1e9:.2f} GB")
    print(f"  => 222,601 sites ETA: {222601/(128/el)/60:.1f} min (GPU only)")
print("OK")
