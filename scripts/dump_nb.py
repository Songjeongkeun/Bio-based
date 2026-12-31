import json
import sys

nb = json.load(open(sys.argv[1], encoding="utf-8"))
for i, c in enumerate(nb["cells"]):
    print("=" * 18, i, c["cell_type"], "=" * 18)
    print("".join(c["source"]))
