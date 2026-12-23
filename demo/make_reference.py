"""Reference numbers for test_model.js, computed with benchmark/core.py (a separate implementation)."""
import json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "benchmark"))
from core import cond_p, count_pmf, grid

z, w = grid(4001, 9.0)
out = dict(update=[], count=[])
for rho in (0.0, 0.2, 0.4, 0.8):
    for p1, p2, fails, wins in ((0.34, 0.31, 1, 0), (0.34, 0.31, 3, 0), (0.30, 0.27, 0, 1), (0.30, 0.27, 2, 1)):
        q1, q2 = cond_p(p1, rho, z), cond_p(p2, rho, z)
        x = w * (1 - q1) ** fails * q1 ** wins
        out["update"].append(dict(rho=rho, p_seen=p1, p_other=p2, failures=fails, successes=wins,
                                  expected=float((x * q2).sum() / x.sum())))
    for n, p in ((4, 0.30), (10, 0.289)):
        out["count"].append(dict(rho=rho, n=n, p=p, expected=[float(v) for v in count_pmf(n, p, rho)]))
json.dump(out, open(os.path.join(HERE, "reference.json"), "w"), indent=1)
