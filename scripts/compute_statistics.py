"""Recompute every number and table of the manuscript from data/raw; writes reproduced/manuscript_numbers.json."""
import _path  # noqa: F401
import json
import os

import manuscript_values as mv

os.makedirs("reproduced/tables", exist_ok=True)
V = {k: (v if isinstance(v, (str, int, float)) else str(v)) for k, v in mv.V.items()}
json.dump(V, open("reproduced/manuscript_numbers.json", "w"), indent=1, ensure_ascii=False)
for k in ("s_G", "c_G", "s_MSR", "s_MPC", "cl_s", "cl_c", "sd_MSR"):
    print(k, V[k])
print(len(V), "values and", len(mv.T), "tables recomputed")
