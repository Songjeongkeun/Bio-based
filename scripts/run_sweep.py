"""
Single-channel sweep driver: embed each channel on the GPU, benchmark on the CPU.

Embeddings run one at a time (GPU-bound, ~16 min each). As soon as a channel's
embedding lands, its benchmark is launched in the background (CPU-bound) and the
next embedding starts, so the GPU never waits on the CPU work.

    python scripts/run_sweep.py --channels 2 3 4 5 6 --seeds 40
"""

import argparse
import os
import subprocess
import sys
import time

ROOT = r"D:\KDT\기반바이오\rxrx3_1ch"
PY = os.path.join(ROOT, ".venv", "Scripts", "python.exe")
SCRIPTS = os.path.join(ROOT, "scripts")
OUT = os.path.join(ROOT, "out")
LOGS = os.path.join(OUT, "sweep_logs")

ENV = {
    **os.environ,
    "PYTHONUTF8": "1",
    "HF_HOME": os.path.join(ROOT, "hf_cache"),
    "HF_HUB_DISABLE_SYMLINKS_WARNING": "1",
}


def emb_path(ch):
    return os.path.join(OUT, f"OpenPhenom_ch{ch}_rxrx3_core_embeddings.parquet")


def stamp():
    return time.strftime("%H:%M:%S")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--channels", type=int, nargs="+", required=True)
    ap.add_argument("--seeds", type=int, default=40)
    ap.add_argument("--max-concurrent-benchmarks", type=int, default=2)
    args = ap.parse_args()

    os.makedirs(LOGS, exist_ok=True)
    t0 = time.time()
    running = []          # [(channel, Popen, logfile)]

    def reap(block_until_below):
        while len(running) > block_until_below:
            for i, (ch, p, lf) in enumerate(list(running)):
                if p.poll() is not None:
                    rc = p.returncode
                    print(f"[{stamp()}] benchmark ch{ch} finished rc={rc} -> {lf}", flush=True)
                    running.pop(i)
                    break
            else:
                time.sleep(10)

    for ch in args.channels:
        # ---- embed (blocking: the GPU does one channel at a time) ----
        if os.path.exists(emb_path(ch)):
            print(f"[{stamp()}] ch{ch} embedding already present, skipping", flush=True)
        else:
            print(f"[{stamp()}] === embedding ch{ch} ===", flush=True)
            log = os.path.join(LOGS, f"embed_ch{ch}.log")
            with open(log, "w", encoding="utf-8") as fh:
                rc = subprocess.call(
                    [PY, os.path.join(SCRIPTS, "embed_ch1.py"), "--channel", str(ch)],
                    stdout=fh, stderr=subprocess.STDOUT, env=ENV, cwd=ROOT,
                )
            if rc != 0 or not os.path.exists(emb_path(ch)):
                print(f"[{stamp()}] !! ch{ch} embedding FAILED rc={rc}, see {log}", flush=True)
                continue
            print(f"[{stamp()}] ch{ch} embedding done ({(time.time()-t0)/60:.1f} min elapsed)",
                  flush=True)

        # ---- benchmark (background: CPU, overlaps the next embedding) ----
        reap(args.max_concurrent_benchmarks - 1)
        log = os.path.join(LOGS, f"bench_ch{ch}.log")
        fh = open(log, "w", encoding="utf-8")
        p = subprocess.Popen(
            [PY, os.path.join(SCRIPTS, "run_benchmark.py"),
             "--emb", emb_path(ch), "--label", f"ch{ch}", "--seeds", str(args.seeds)],
            stdout=fh, stderr=subprocess.STDOUT, env=ENV, cwd=ROOT,
        )
        running.append((ch, p, log))
        print(f"[{stamp()}] launched benchmark ch{ch} (pid {p.pid}), "
              f"{len(running)} running", flush=True)

    print(f"[{stamp()}] all embeddings done, waiting on benchmarks...", flush=True)
    reap(0)
    print(f"[{stamp()}] SWEEP COMPLETE in {(time.time()-t0)/60:.1f} min", flush=True)

    for ch in args.channels:
        s = os.path.join(OUT, f"ch{ch}_compound_gene_summary.csv")
        r = os.path.join(OUT, f"ch{ch}_recall.csv")
        print(f"  ch{ch}: recall={'OK' if os.path.exists(r) else 'MISSING'} "
              f"summary={'OK' if os.path.exists(s) else 'MISSING'}")


if __name__ == "__main__":
    main()
