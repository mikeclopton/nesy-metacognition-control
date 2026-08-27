"""Prints the headline and robustness statistics used in the paper.

Reads the frozen tables in runs/ and reports monitoring, the constraint ladder,
allocation, seed-block directions, aggregation sensitivity, granularity, the
bridge, and the Sudoku replication.

    python verify_results.py
"""

import os
from math import comb

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

import config
from src import labels as L

CERT = set(config.DPL_CERT_RUNS)
P = config.PRIMARY_SYSTEMS
B = config.HEADLINE_BUDGET
KEYS = ["run", "frontend", "level", "system"]
R = "runs"


def two_sided(n_pos, n):
    return 2 * sum(comb(n, k) for k in range(n_pos, n + 1)) / 2 ** n


def seed_blocks(df, a, b, value):
    w = df.pivot_table(index=["seed", "run"], columns="system", values=value)
    if a not in w or b not in w:
        return pd.Series(dtype=float)
    return (w[a] - w[b]).groupby(level="seed").mean()


m = pd.read_csv(os.path.join(R, "monitoring_table.csv"))
m = m[~m.run.isin(CERT)]
g = pd.read_csv(os.path.join(R, "granularity_table.csv"))
g = g[~g.run.isin(CERT)]
if "seed" not in g.columns:
    g = g.merge(m[["run", "seed", "coverage"]].drop_duplicates("run"),
                on="run", how="left")

print(f"configurations: {m.run.nunique()}  "
      + "  ".join(f"{L.FRONTEND_LABEL[f]}: {m[m.frontend == f].run.nunique()}"
                  for f in sorted(m.frontend.unique())))

print("\n=== MONITORING at full constraints, grid means ===")
print(m[(m.level == "L3") & (m.system.isin(P))]
      .pivot_table(index=["frontend", "system"],
                   values=["M_ratio", "AUC2", "gamma", "delta_conf"])
      .round(3).to_string())

print("\n=== CONSTRAINT LADDER (Global) ===")
for fe in sorted(m.frontend.unique()):
    lad = m[(m.frontend == fe) & (m.system == "global")].groupby("level").M_ratio.mean()
    print(f"  {L.FRONTEND_LABEL[fe]:9s} " +
          "  ".join(f"{k} {lad[k]:.3f}" for k in L.LEVELS) +
          f"   L1->L2 {lad.L2 - lad.L1:+.3f}   L2->L3 {lad.L3 - lad.L2:+.3f}")

print(f"\n=== ALLOCATION, worker record, L3, budget {B:.0%} ===")
h = g[(g.budget == B) & (g.grain == "person") & (g.level == "L3")]
for fe in sorted(h.frontend.unique()):
    s = h[h.frontend == fe]
    ce = s.ceil_item.mean()
    print(f"  {L.FRONTEND_LABEL[fe]}  (chance {B:.3f}, ceiling {ce:.3f})")
    for k in P:
        v = s[s.system == k]
        skill = ((v.cap_item - B) / (v.ceil_item - B)).mean()
        print(f"    {L.SYSTEM_LABEL[k]:8s} capture {v.cap_item.mean():.3f}"
              f"   allocation skill {skill:.3f}")

print("\n=== SEED-BLOCK DIRECTIONS (five blocks per front-end) ===")
for fe in sorted(m.frontend.unique()):
    print(f"  [{L.FRONTEND_LABEL[fe]}]")
    for label, df, val in [
            ("monitoring", m[(m.frontend == fe) & (m.level == "L3")], "M_ratio"),
            ("allocation", h[h.frontend == fe], "cap_item")]:
        for a, b in [("local", "raw"), ("global", "local"), ("global", "ltn")]:
            eff = seed_blocks(df, a, b, val)
            if not len(eff):
                continue
            npos, n = int((eff > 0).sum()), len(eff)
            tail = f"  p={two_sided(npos, n):.4f}" if npos == n else ""
            print(f"    {label} {L.SYSTEM_LABEL[a]:7s} > {L.SYSTEM_LABEL[b]:7s}: "
                  f"{npos}/{n} blocks, mean {eff.mean():+.4f}{tail}")

print("\n=== CAPTURE AND ALLOCATION SKILL BY BUDGET (worker record, L3) ===")
for fe in sorted(h.frontend.unique()):
    print(f"  [{L.FRONTEND_LABEL[fe]}]")
    for bud in config.REPORT_BUDGETS:
        s_ = g[(g.budget == bud) & (g.grain == "person")
               & (g.level == "L3") & (g.frontend == fe)]
        parts = []
        for k in P:
            v = s_[s_.system == k]
            sk = ((v.cap_item - bud) / (v.ceil_item - bud)).mean()
            parts.append(f"{L.SYSTEM_LABEL[k]} {v.cap_item.mean():.3f}/{sk:.3f}")
        print(f"    b={bud:.2f}  chance {bud:.3f}  ceiling "
              f"{s_.ceil_item.mean():.3f}   " + "  ".join(parts))
print("    (capture/skill per system)")

print("\n=== FUZZY / GLOBAL DISSOCIATION, per configuration at L3 ===")
mm = m[(m.level == "L3") & (m.system.isin(["global", "ltn"]))]
hh = h.copy()
for meas, tbl, col in [("M_ratio", mm, "M_ratio"), ("AUC2", mm, "AUC2"),
                       ("gamma", mm, "gamma"), ("delta_conf", mm, "delta_conf"),
                       ("capture", hh, "cap_item")]:
    w = tbl.pivot_table(index="run", columns="system", values=col).dropna()
    if "global" not in w or "ltn" not in w:
        continue
    print(f"  {meas:11s} Fuzzy>Global {int((w.ltn > w['global']).sum()):2d}/{len(w)}"
          f"   Global>Fuzzy {int((w['global'] > w.ltn).sum()):2d}/{len(w)}"
          f"   ties {int((w['global'] == w.ltn).sum())}")

print("\n=== GRANULARITY ROBUSTNESS (within-configuration, M-Ratio) ===")
bt = os.path.join(R, "bridge_table.csv")
if os.path.exists(bt):
    t = pd.read_csv(bt)
    for grain in ["field", "person", "document"]:
        sub = g[(g.budget == B) & (g.grain == grain)]
        cells = sub.cells_per_unit.iloc[0] if len(sub) else float("nan")
        r = t[(t.grain == grain) & (t.measure == "M_ratio")]
        if len(r):
            r = r.iloc[0]
            print(f"  {grain:9s} {cells:5.1f} cells/unit   "
                  f"positive in {int(r.positive)}/{int(r.n)}   "
                  f"median rho {r.median_rho:.3f}")
    print("   complementary monitoring measures, worker record:")
    for meas in ["M_ratio", "AUC2", "gamma", "delta_conf"]:
        r = t[(t.grain == "person") & (t.measure == meas)]
        if len(r):
            r = r.iloc[0]
            print(f"     {meas:11s} positive in {int(r.positive)}/{int(r.n)}"
                  f"   median rho {r.median_rho:.3f}")
    print("   median rho, every measure and grain:")
    print("   " + t.pivot_table(index="grain", columns="measure",
                                values="median_rho").round(3)
          .to_string().replace("\n", "\n   "))

ap = os.path.join(R, "aggregation_sensitivity.csv")
if os.path.exists(ap):
    a_ = pd.read_csv(ap)
    print("\n=== AGGREGATION SENSITIVITY (worker record, L3) ===")
    print("   arithmetic is the headline rule; the others are sensitivity checks")
    for fe in sorted(a_.frontend.unique()):
        s_ = a_[a_.frontend == fe]
        t_ = s_.pivot_table(index="aggregation", columns="system",
                            values="capture")
        cols = [c for c in P if c in t_]
        print(f"  [{L.FRONTEND_LABEL[fe]}] mean capture")
        print("   " + t_[cols].rename(columns=L.SYSTEM_LABEL)
              .reindex(config.DOC_CONF_AGGS).round(4)
              .to_string().replace("\n", "\n   "))
        w = s_.pivot_table(index="run", columns=["system", "aggregation"],
                           values="capture")
        for how in config.DOC_CONF_AGGS:
            if ("global", how) in w and ("ltn", how) in w:
                x, y = w[("global", how)], w[("ltn", how)]
                print(f"     Global > Fuzzy, {how:16s} "
                      f"{int((x > y).sum())}/{len(x)}   "
                      f"mean gap {float((x - y).mean()):+.4f}")

print("\n=== BRIDGE, within configuration, worker record ===")
gp = g[(g.budget == B) & (g.grain == "person")]
b = m[m.system.isin(P)].merge(gp[KEYS + ["cap_item"]], on=KEYS, how="inner")
b = b[(b.system == "ltn") | ((b.system == "global") & (b.level != "L1"))
      | (b.system.isin(["raw", "local"]) & (b.level == "L1"))]
b = b.dropna(subset=["M_ratio", "cap_item"])


def within(d):
    out = []
    for run, s in d.groupby("run"):
        if s.M_ratio.nunique() > 2:
            r = spearmanr(s.M_ratio, s.cap_item)[0]
            if np.isfinite(r):
                out.append({"frontend": s.frontend.iloc[0], "rho": r})
    return pd.DataFrame(out)


for label, d in [("all systems", b), ("symbolic only", b[b.system != "raw"])]:
    w = within(d)
    print(f"  {label:15s} positive in {int((w.rho > 0).sum())}/{len(w)}"
          f"   median rho {w.rho.median():.3f}"
          f"   IQR [{w.rho.quantile(.25):.3f}, {w.rho.quantile(.75):.3f}]")

bp = os.path.join(R, "bridge_table.csv")
if os.path.exists(bp):
    t = pd.read_csv(bp)
    if "measure" in t.columns:
        print("\n   robustness to monitoring measure and decision grain:")
        print("   " + t.pivot_table(index="grain", columns="measure",
                                    values="median_rho").round(3)
              .to_string().replace("\n", "\n   "))

sp = os.path.join(R, "sudoku_control_table.csv")
if os.path.exists(sp):
    print("\n=== SECOND DOMAIN: visual Sudoku (Paper 1 data) ===")
    sd = pd.read_csv(sp)
    sd = sd[(sd.budget == B) & (sd.level == "row_col_block")]
    for agg in ["arith", "geometric_mean"]:
        w = sd[sd["aggregator"] == agg].pivot_table(
            index="run", columns="system", values="capture")
        print(f"   {agg:15s} DPL>CNN {int((w.dpl > w.cnn).sum())}/{len(w)}  "
              f"NeurASP>CNN {int((w.nasp > w.cnn).sum())}/{len(w)}  "
              f"NeurASP>DPL {int((w.nasp > w.dpl).sum())}/{len(w)}")

dp = os.path.join(R, "digit_support.csv")
if os.path.exists(dp):
    s = pd.read_csv(dp)
    print(f"\n=== DIGIT SUPPORT ===\n   min {s.n_digits.min()}, "
          f"median {int(s.n_digits.median())}, max {s.n_digits.max()}")
