"""Derives the analysis tables from the run outputs.

    python analyze.py monitoring   # meta-d' fits -> monitoring_table.csv
    python analyze.py allocation   # capture at budget -> granularity_table.csv
    python analyze.py bridge       # monitoring vs allocation -> bridge_table.csv
    python analyze.py all

`monitoring` refits meta-d' and takes 1-3 h; the others take minutes. Pin
metadpy: versions differ in their fits on near-degenerate confidences.
"""

import glob
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

import config
from src.gates import capture_curve, oracle_curve, at_budget
from src.metrics import fit_per_digit, metrics_on_support

LEVELS = ["L1", "L2", "L3"]
CERT = set(config.DPL_CERT_RUNS)
PRIMARY = config.PRIMARY_SYSTEMS
B = config.HEADLINE_BUDGET
KEYS = ["run", "frontend", "level", "system"]


def runs(runs_dir):
    """Yield (run_dir, config) for every grid configuration."""
    for cj in sorted(glob.glob(os.path.join(runs_dir, "*", "config.json"))):
        d = os.path.dirname(cj)
        if os.path.basename(d) not in CERT:
            yield d, json.load(open(cj))


def systems(df):
    return [c[:-5] for c in df.columns if c.endswith("_conf")]


def worker_units(df):
    """One worker's record; the collective total is not a verification target."""
    d = df[df.field != "coll"].copy() if config.EXCLUDE_COLLECTIVE else df.copy()
    d["_u"] = d.doc_id.astype(str) + "_p" + \
        d.field.str.extract(r"^[dtr](\d+)", expand=False)
    return d


def document_units(df):
    d = df.copy()
    d["_u"] = d.doc_id.astype(str)
    return d


def field_units(df):
    d = df.copy()
    d["_u"] = d.doc_id.astype(str) + "_" + d.field
    return d


GRAINS = {"person": worker_units, "document": document_units,
          "field": field_units}


def item_confidence(d, col):
    """Per-item confidence; vectorised form of src.gates.doc_confidence."""
    v = d[col].clip(lower=1e-12, upper=1.0)
    if config.DOC_CONF == "geometric_mean":
        return np.exp(np.log(v).groupby(d["_u"]).mean())
    if config.DOC_CONF == "min":
        return v.groupby(d["_u"]).min()
    return v.groupby(d["_u"]).mean()


def cmd_monitoring(runs_dir="runs"):
    rows, support = [], []
    for run_dir, cfg in runs(runs_dir):
        frames, fits, fitted = {}, {}, {}
        for level in LEVELS:
            p = os.path.join(run_dir, f"trials_{level}.csv")
            if not os.path.exists(p):
                continue
            df = pd.read_csv(p)
            frames[level] = df
            here = [s for s in systems(df) if s in PRIMARY]
            per, ok, _ = fit_per_digit(df, here)
            fits[level] = (here, per)
            fitted[level] = ok
        if not frames:
            continue
        keep = set.intersection(*fitted.values()) if fitted else set()
        support.append({"run": os.path.basename(run_dir),
                        "frontend": cfg.get("frontend"), "n_digits": len(keep),
                        "digits": "".join(str(d) for d in sorted(keep))})
        for level, df in frames.items():
            here, per = fits[level]
            mets, _ = metrics_on_support(df, here, per, keep)
            extra = [s for s in systems(df) if s not in PRIMARY]
            if extra:                    # scored, never selects the support
                perx, _f, _d = fit_per_digit(df, extra)
                mx, _ = metrics_on_support(df, extra, perx, keep)
                mets.update(mx)
            for s in mets:
                rows.append({"run": os.path.basename(run_dir),
                             "frontend": cfg.get("frontend"),
                             "noise": cfg.get("noise"),
                             "coverage": cfg.get("coverage"),
                             "seed": cfg.get("seed"), "level": level,
                             "system": s, **mets[s]})

    m = pd.DataFrame(rows)
    m.to_csv(os.path.join(runs_dir, "monitoring_table.csv"), index=False)
    s = pd.DataFrame(support)
    s.to_csv(os.path.join(runs_dir, "digit_support.csv"), index=False)

    print("== monitoring, means at full constraints ==")
    print(m[(m.level == "L3") & (m.system.isin(PRIMARY))]
          .pivot_table(index=["frontend", "system"],
                       values=["M_ratio", "AUC2", "gamma", "delta_conf"])
          .round(3).to_string())
    print(f"\n   digit support: min {s.n_digits.min()}, "
          f"median {int(s.n_digits.median())}, max {s.n_digits.max()}")
    return m


def cmd_allocation(runs_dir="runs"):
    """Capture at budget for every decision grain."""
    gran = []
    for run_dir, cfg in runs(runs_dir):
        for level in LEVELS:
            p = os.path.join(run_dir, f"trials_{level}.csv")
            if not os.path.exists(p):
                continue
            df = pd.read_csv(p)
            sysnames = [s for s in systems(df) if s in PRIMARY]
            for grain, group in GRAINS.items():
                d0 = group(df)
                u = d0.groupby("_u")
                gain = (d0.correct == 0).groupby(
                    d0["_u"]).sum().values.astype(float)
                if gain.sum() == 0:
                    continue
                orc = oracle_curve(gain)
                base = {"run": os.path.basename(run_dir),
                        "frontend": cfg.get("frontend"),
                        "seed": cfg.get("seed"),
                        "coverage": cfg.get("coverage"),
                        "level": level, "grain": grain,
                        "n_units": len(gain),
                        "cells_per_unit": float(u.size().mean())}
                for s in sysnames:
                    conf = item_confidence(d0, f"{s}_conf").values
                    cur = capture_curve(conf, gain)
                    for b in config.REPORT_BUDGETS:
                        gran.append({**base, "system": s, "budget": b,
                                     "cap_item": at_budget(cur, b),
                                     "ceil_item": at_budget(orc, b)})
    g = pd.DataFrame(gran)
    g.to_csv(os.path.join(runs_dir, "granularity_table.csv"), index=False)

    h = g[(g.budget == B) & (g.grain == "person") & (g.level == "L3")]
    print(f"== allocation, worker record, L3, budget {B:.0%} ==")
    t = h.pivot_table(index="frontend", columns="system", values="cap_item")
    t["ceiling"] = h.groupby("frontend").ceil_item.mean()
    print(t[[s for s in PRIMARY if s in t] + ["ceiling"]].round(3).to_string())
    return g


def expert_conditions(df):
    """The seven conditions that are distinct under expert verification.

    Expert gain is the wrong-cell count, which does not depend on the level,
    and raw and local confidences do not either; `global` at L1 is `local` at
    L1. So: raw, local, global at L2 and L3, fuzzy at L1, L2 and L3.
    """
    df = df[df.system.isin(PRIMARY)]
    return df[(df.system == "ltn")
              | ((df.system == "global") & (df.level != "L1"))
              | (df.system.isin(["raw", "local"]) & (df.level == "L1"))]


def within_configuration(df, xcol="M_ratio", ycol="cap_item"):
    """Spearman rho between monitoring and allocation inside each configuration."""
    out = []
    for run, s in df.groupby("run"):
        if s[xcol].nunique() > 2:
            r = spearmanr(s[xcol], s[ycol])[0]
            if np.isfinite(r):
                out.append({"run": run, "frontend": s.frontend.iloc[0],
                            "rho": r, "n": len(s)})
    return pd.DataFrame(out)


def cmd_bridge(runs_dir="runs"):
    """Within-configuration association between monitoring and allocation.

    Fixing a configuration fixes the documents, front-end and degradation, so
    locked accuracy is identical across the systems being compared and cannot
    explain any association.
    """
    m = pd.read_csv(os.path.join(runs_dir, "monitoring_table.csv"))
    m = m[(~m.run.isin(CERT)) & (m.system.isin(PRIMARY))]
    g = pd.read_csv(os.path.join(runs_dir, "granularity_table.csv"))
    g = g[(~g.run.isin(CERT)) & (g.budget == B)]

    rows, person = [], None
    for grain in GRAINS:
        sub = g[g.grain == grain][KEYS + ["cap_item", "ceil_item"]]
        b = expert_conditions(m.merge(sub, on=KEYS, how="inner")).dropna(
            subset=["M_ratio", "cap_item"])
        for meas in ["M_ratio", "AUC2", "gamma", "delta_conf"]:
            w = within_configuration(b, xcol=meas)
            rows.append({"grain": grain, "measure": meas,
                         "positive": int((w.rho > 0).sum()), "n": len(w),
                         "median_rho": w.rho.median()})
        if grain == "person":
            person = (within_configuration(b),
                      within_configuration(b[b.system != "raw"]))

    R = pd.DataFrame(rows)
    R.to_csv(os.path.join(runs_dir, "bridge_table.csv"), index=False)

    w, wn = person
    print("== bridge: within-configuration association, worker record ==")
    print(f"   all systems    positive in {int((w.rho > 0).sum())}/{len(w)}"
          f"   median rho {w.rho.median():.3f}"
          f"   IQR [{w.rho.quantile(.25):.3f}, {w.rho.quantile(.75):.3f}]")
    print(f"   symbolic only  positive in {int((wn.rho > 0).sum())}/{len(wn)}"
          f"   median rho {wn.rho.median():.3f}")
    for fe, s in w.groupby("frontend"):
        print(f"     {fe}: positive in {int((s.rho > 0).sum())}/{len(s)}, "
              f"median {s.rho.median():.3f}")
    print("\n   robustness to monitoring measure and decision grain:")
    print(R.pivot_table(index="grain", columns="measure",
                        values="median_rho").round(3).to_string())
    return R


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "all"
    if cmd not in ("monitoring", "allocation", "bridge", "all"):
        raise SystemExit(__doc__)
    if cmd in ("monitoring", "all"):
        cmd_monitoring()
    if cmd in ("allocation", "all"):
        cmd_allocation()
    if cmd in ("bridge", "all"):
        cmd_bridge()
