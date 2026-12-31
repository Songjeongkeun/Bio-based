import os
import glob
import torch
import numpy, pandas, pyarrow, sklearn, scipy
import transformers

print("torch       ", torch.__version__, "| cuda:", torch.cuda.is_available(),
      "|", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "-")
print("transformers", transformers.__version__)
print("numpy       ", numpy.__version__)
print("pandas      ", pandas.__version__)

try:
    import imagecodecs
    print("imagecodecs ", imagecodecs.__version__,
          "| jpeg2k:", hasattr(imagecodecs, "jpeg2k_decode"))
except Exception as e:
    print("imagecodecs  MISSING:", e)

from PIL import Image, features
print("Pillow jpg2000:", features.check_codec("jpg_2000"))

import efaar_benchmarking
from efaar_benchmarking import constants as cst
print("efaar dir   ", cst.BENCHMARK_DATA_DIR)
files = sorted(os.path.basename(p) for p in glob.glob(os.path.join(cst.BENCHMARK_DATA_DIR, "*")))
print("annotations ", len(files), "files:", files)
print("sources     ", cst.BENCHMARK_SOURCES)
missing = [s for s in cst.BENCHMARK_SOURCES if f"{s}.txt" not in files]
print("MISSING SRC " if missing else "all sources present", missing or "")
for s in cst.BENCHMARK_SOURCES:
    p = os.path.join(cst.BENCHMARK_DATA_DIR, f"{s}.txt")
    if os.path.exists(p):
        print(f"   {s}.txt  {os.path.getsize(p)/1e6:.2f} MB")

from efaar_benchmarking.benchmarking import compound_gene_benchmark, known_relationship_benchmark, load_truth_data
truth = load_truth_data(cst.BENCHMARK_DATA_DIR)
print("truth data  ", truth.shape, list(truth.columns)[:8])
