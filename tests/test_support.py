"""Regression test: metrics of the level-independent systems must not vary.

Raw confidence is the frozen softmax and Local is the row-constrained
posterior; neither depends on the constraint level, so every metric computed
from them must be identical at L1, L2 and L3. A failure means M-Ratio support
is being selected per level again, and no cross-level comparison is safe.

    python tests/test_support.py
"""
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

TOL = 1e-9
INVARIANT = ["raw", "local"]
METRICS = ["M_ratio", "d_prime", "meta_d_prime", "AUC2", "gamma", "delta_conf"]


def main(runs="runs"):
    path = os.path.join(runs, "monitoring_table.csv")
    if not os.path.exists(path):
        raise SystemExit(f"{path} not found -- run `python analyze.py monitoring`")
    m = pd.read_csv(path)
    m = m[~m.run.isin(getattr(config, "DPL_CERT_RUNS", []))]

    bad, checked = [], 0
    for (run, system), g in m.groupby(["run", "system"]):
        if system not in INVARIANT or g.level.nunique() < 2:
            continue
        for col in METRICS:
            if col not in g:
                continue
            spread = float(g[col].max() - g[col].min())
            checked += 1
            if spread > TOL:
                bad.append((run, system, col, spread))

    if bad:
        print(f"FAIL: {len(bad)} level-varying metrics on level-independent "
              f"systems (of {checked} checks)")
        worst = sorted(bad, key=lambda r: -r[3])[:8]
        for run, system, col, spread in worst:
            print(f"  {run}  {system:6s} {col:12s} varies by {spread:.4f}")
        raise SystemExit(1)

    print(f"OK: raw and local are invariant across levels on all {len(METRICS)} "
          f"metrics ({checked} checks, {m.run.nunique()} configurations)")

    sp = os.path.join(runs, "digit_support.csv")
    if os.path.exists(sp):
        s = pd.read_csv(sp)
        print(f"   common digit support: min {s.n_digits.min()}, "
              f"median {int(s.n_digits.median())}, max {s.n_digits.max()}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "runs")
