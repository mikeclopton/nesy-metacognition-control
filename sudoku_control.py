"""Applies the locked-verification instrument to Paper 1's visual Sudoku runs.

Treats each board as one reviewable item, with gain its wrong-cell count, and
writes sudoku_control_table.csv.

    python sudoku_control.py /path/to/paper1/runs
"""
import glob
import json
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config
from src.gates import doc_confidence, capture_curve, oracle_curve, at_budget

LEVELS = ["none", "row", "row_col", "row_col_block"]
SYSTEMS = {"cnn": "cnn_conf", "dpl": "dpl_conf", "nasp": "neurasp_conf"}


def board_scores(df, agg):
    # NB: the emitted COLUMN is "aggregator" -- "agg" shadows DataFrame.agg
    """One row per board: score per system, plus the number of wrong cells."""
    g = df.groupby("puzzle_id")
    out = {"n_wrong": g["correct"].apply(lambda c: int((c == 0).sum()))}
    for name, col in SYSTEMS.items():
        out[name] = g[col].apply(lambda s: doc_confidence(s.values, agg))
    return pd.DataFrame(out)


def analyse(root, out_csv="sudoku_control_table.csv"):
    rows = []
    run_dirs = sorted(d for d in glob.glob(os.path.join(root, "*"))
                      if os.path.isdir(d))
    if not run_dirs:
        raise SystemExit(f"no run folders under {root}")
    for d in run_dirs:
        cpath = os.path.join(d, "config.json")
        cfg = json.load(open(cpath)) if os.path.exists(cpath) else {}
        for level in LEVELS:
            f = os.path.join(d, f"trials_{level}.csv")
            if not os.path.exists(f):
                continue
            df = pd.read_csv(f)
            for agg in config.DOC_CONF_AGGS:
                bs = board_scores(df, agg)
                gain = bs["n_wrong"].values.astype(float)
                if gain.sum() == 0:
                    continue
                orc = oracle_curve(gain)
                for name in SYSTEMS:
                    cur = capture_curve(bs[name].values, gain)
                    for b in config.REPORT_BUDGETS:
                        rows.append({
                            "run": os.path.basename(d), "level": level,
                            "aggregator": agg, "system": name, "budget": b,
                            "capture": at_budget(cur, b),
                            "ceiling": at_budget(orc, b),
                            "acc": float(df["correct"].mean()),
                            "noise": cfg.get("NOISE_STD"),
                            "coverage": cfg.get("OCCLUDE_COVERAGE"),
                            "n_boards": len(bs),
                            "errs_sd": float(gain.std())})
    R = pd.DataFrame(rows)
    R.to_csv(out_csv, index=False)
    print(f"wrote {out_csv}   ({len(R)} rows, {R.run.nunique()} runs)\n")

    B, A = config.HEADLINE_BUDGET, config.DOC_CONF
    head = R[(R.budget == B) & (R["aggregator"] == A)]
    print(f"== capture@{B:.0%} by constraint level  (agg={A}, "
          f"chance={B:.2f}) ==")
    piv = head.pivot_table(index="level", columns="system", values="capture")
    piv["CEILING"] = head.groupby("level").ceiling.mean()
    print(piv.reindex(LEVELS)[["cnn", "dpl", "nasp", "CEILING"]]
          .round(3).to_string())

    print("\n== win counts at full constraints ==")
    fc = head[head.level == "row_col_block"].pivot_table(
        index="run", columns="system", values="capture")
    n = len(fc)
    for a, b_ in [("dpl", "cnn"), ("nasp", "cnn"), ("nasp", "dpl")]:
        print(f"  {a:5s} > {b_:5s}: {int((fc[a] > fc[b_]).sum())}/{n}")

    print("\n== aggregation sensitivity (full constraints, "
          f"capture@{B:.0%}) ==")
    ag = R[(R.budget == B) & (R.level == "row_col_block")]
    t = ag.pivot_table(index="aggregator", columns="system", values="capture")
    counts = []
    for agg in t.index:
        f = ag[ag["aggregator"] == agg].pivot_table(index="run", columns="system",
                                          values="capture")
        counts.append(f"{int((f.dpl > f.cnn).sum())}/{int((f.nasp > f.cnn).sum())}"
                      f"/{int((f.nasp > f.dpl).sum())}")
    t["dpl>cnn / nasp>cnn / nasp>dpl"] = counts
    print(t.round(3).to_string())

    print("\n== budget invariance (full constraints, agg=%s) ==" % A)
    bi = R[(R["aggregator"] == A) & (R.level == "row_col_block")]
    print(bi.pivot_table(index="budget", columns="system", values="capture")
          .round(3).to_string())


if __name__ == "__main__":
    root = sys.argv[1] if len(sys.argv) > 1 else "paper1_runs"
    analyse(root)
