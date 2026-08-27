"""Aggregation sensitivity for worker-record allocation.

Recomputes capture under arithmetic, geometric and minimum aggregation from the
frozen per-cell trials, and writes runs/aggregation_sensitivity.csv.

    python aggregation_sensitivity.py
"""

import os
import sys

import numpy as np
import pandas as pd

import config
from analyze import runs, worker_units, systems
from src.gates import capture_curve, oracle_curve, at_budget
from src import labels as L

B = config.HEADLINE_BUDGET
AGGS = config.DOC_CONF_AGGS


def aggregate(d, col, how):
    v = d[col].clip(lower=1e-12, upper=1.0)
    if how == "geometric_mean":
        return np.exp(np.log(v).groupby(d["_u"]).mean())
    if how == "min":
        return v.groupby(d["_u"]).min()
    return v.groupby(d["_u"]).mean()


def main(runs_dir="runs"):
    rows = []
    for run_dir, cfg in runs(runs_dir):
        p = os.path.join(run_dir, "trials_L3.csv")
        if not os.path.exists(p):
            continue
        df = pd.read_csv(p)
        d = worker_units(df)
        gain = (d.correct == 0).groupby(d["_u"]).sum().values.astype(float)
        if gain.sum() == 0:
            continue
        assert set(d.groupby("_u").size()) == {config.WORKER_CELLS}, \
            "review units must all hold WORKER_CELLS cells"
        ceil = at_budget(oracle_curve(gain), B)
        for s in [x for x in systems(df) if x in config.PRIMARY_SYSTEMS]:
            for how in AGGS:
                conf = aggregate(d, f"{s}_conf", how).values
                cap = at_budget(capture_curve(conf, gain), B)
                rows.append({"run": os.path.basename(run_dir),
                             "frontend": cfg.get("frontend"),
                             "system": s, "aggregation": how,
                             "capture": cap, "ceiling": ceil,
                             "skill": (cap - B) / (ceil - B)})
    R = pd.DataFrame(rows)
    R.to_csv(os.path.join(runs_dir, "aggregation_sensitivity.csv"), index=False)

    print(f"worker record, L3, budget {B:.0%}, {R.run.nunique()} configurations\n")
    for fe in sorted(R.frontend.unique()):
        s = R[R.frontend == fe]
        t = s.pivot_table(index="aggregation", columns="system", values="capture")
        cols = [c for c in config.PRIMARY_SYSTEMS if c in t]
        t = t[cols].rename(columns=L.SYSTEM_LABEL).reindex(AGGS)
        print(f"== {L.FRONTEND_LABEL[fe]}: capture ==")
        print(t.round(4).to_string())
        w = s.pivot_table(index="run", columns=["system", "aggregation"],
                          values="capture")
        print("   Global > Fuzzy, by aggregation:")
        for how in AGGS:
            if ("global", how) in w and ("ltn", how) in w:
                a, b = w[("global", how)], w[("ltn", how)]
                print(f"     {how:16s} {int((a > b).sum())}/{len(a)}"
                      f"   mean gap {float((a - b).mean()):+.4f}")
        print()


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "runs")
