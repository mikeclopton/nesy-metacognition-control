"""Generates the three results figures into paper_figures/generated/.

    python generate_figures.py

    monitoring_staircase           metacognitive efficiency across the ladder
    allocation_staircase           the same comparison under locked verification
    monitoring_allocation_bridge   within-configuration centred scatter

Labels come from src/labels.py. Static manuscript figures are not generated
here.
"""

import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

import config
from src import labels as L

plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
    "legend.fontsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "axes.spines.top": False, "axes.spines.right": False,
    "pdf.fonttype": 42, "ps.fonttype": 42,
    "figure.dpi": 200, "savefig.bbox": "tight",
})

CERT = set(config.DPL_CERT_RUNS)
P = config.PRIMARY_SYSTEMS
B = config.HEADLINE_BUDGET
HEADLINE_COVERAGE = 0.30      # present in both front-end ladders


def save(fig, out, name):
    os.makedirs(out, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(out, f"{name}.{ext}"))
    plt.close(fig)
    print(f"  {name}.png / .pdf")


def load(runs_dir):
    m = pd.read_csv(os.path.join(runs_dir, "monitoring_table.csv"))
    g = pd.read_csv(os.path.join(runs_dir, "granularity_table.csv"))
    if "coverage" not in g.columns:
        g = g.merge(m[["run", "coverage"]].drop_duplicates("run"),
                    on="run", how="left")
    return (m[(~m.run.isin(CERT)) & (m.system.isin(P))],
            g[(~g.run.isin(CERT)) & (g.system.isin(P))])


def monitoring_staircase(m, out):
    """Panels: one per front-end at the shared headline rung, plus the sweep."""
    fig, axes = plt.subplots(1, 3, figsize=(7.6, 2.9),
                             gridspec_kw={"width_ratios": [1, 1, 1.1]})
    for ax, fe in zip(axes[:2], ["cnn", "vlm"]):
        s = m[(m.frontend == fe) & (m.coverage == HEADLINE_COVERAGE)]
        for sy in P:
            d = s[s.system == sy].groupby("level").M_ratio
            ax.errorbar(range(3), d.mean().reindex(L.LEVELS),
                        yerr=d.std().reindex(L.LEVELS), marker="o", ms=4,
                        capsize=3, color=L.SYSTEM_COLOR[sy],
                        label=L.SYSTEM_LABEL[sy], lw=1.6)
        ax.set_xticks(range(3), L.levels(), fontsize=6)
        ax.set_xlim(-0.25, 2.25)
        ax.set_title(f"{L.FRONTEND_LABEL[fe]}\n"
                     f"accuracy {s.accuracy.mean():.2f}, "
                     f"{s.run.nunique()} seeds", fontsize=9)
    axes[0].set_ylabel("M-Ratio  (meta-$d'$ / $d'$)")
    axes[0].legend(frameon=False, loc="upper left", fontsize=7)

    ax = axes[2]
    s = m[(m.frontend == "cnn") & (m.level == "L3")]
    for sy in P:
        d = s[s.system == sy].groupby("coverage").agg(
            a=("accuracy", "mean"), M=("M_ratio", "mean"), e=("M_ratio", "std"))
        ax.errorbar(d.a, d.M, yerr=d.e, marker="o", ms=4, capsize=3,
                    color=L.SYSTEM_COLOR[sy], lw=1.6)
    ax.set_xlabel("locked accuracy")
    ax.set_ylabel("M-Ratio at L3")
    ax.set_title("Across task difficulty\n(CNN; error bars are seeds)",
                 fontsize=9)
    fig.suptitle("Symbolic conditioning improves metacognitive efficiency; "
                 "the largest gain occurs at the cross-check",
                 fontsize=10, y=1.05)
    save(fig, out, "monitoring_staircase")


def allocation_staircase(g, sud, out):
    """Panel A dosimetry, panel B Sudoku, panel C allocation skill at L3."""
    gp = g[(g.budget == B) & (g.grain == "person")]
    fig, axes = plt.subplots(1, 3, figsize=(7.6, 3.1),
                             gridspec_kw={"width_ratios": [1, 1, 0.95]})
    fig.subplots_adjust(wspace=0.42, bottom=0.30)

    ax = axes[0]
    s = gp[(gp.frontend == "cnn") & (gp.coverage == HEADLINE_COVERAGE)]
    for sy in P:
        d = s[s.system == sy].groupby("level").cap_item
        ax.errorbar(range(3), d.mean().reindex(L.LEVELS),
                    yerr=d.std().reindex(L.LEVELS), marker="o", ms=4,
                    capsize=3, color=L.SYSTEM_COLOR[sy],
                    label=L.SYSTEM_LABEL[sy], lw=1.6)
    ax.set_xticks(range(3), L.levels(), fontsize=6)
    ax.set_xlim(-0.25, 2.25)
    ax.set_ylabel(f"capture @ {B:.0%} budget")
    ax.set_title("A. Dosimetry (CNN)\nworker record, 14 cells", fontsize=9)

    ax = axes[1]
    if sud is not None:
        sd = sud[(sud.budget == B) & (sud.noise == 0.6) & (sud.coverage == 0.45)]
        for sy in ["cnn", "dpl", "nasp"]:
            d = sd[sd.system == sy].groupby("level").capture
            ax.errorbar(range(4), d.mean().reindex(L.SUDOKU_LEVELS),
                        yerr=d.std().reindex(L.SUDOKU_LEVELS), marker="o",
                        ms=4, capsize=3, color=L.SUDOKU_SYSTEM_COLOR[sy],
                        label=L.SUDOKU_SYSTEM_LABEL[sy], lw=1.6)
        ax.set_xticks(range(4),
                      [L.SUDOKU_LEVEL_LABEL[k] for k in L.SUDOKU_LEVELS],
                      fontsize=7, rotation=20, ha="right")
        ax.set_xlim(-0.3, 3.3)
        ax.set_title("B. Visual Sudoku (Paper 1 data)\nboard, 16 cells",
                     fontsize=9)
        ax.legend(frameon=False, fontsize=6.5, loc="upper left", borderpad=.1)

    ax = axes[2]
    s3 = gp[(gp.frontend == "cnn") & (gp.level == "L3")]
    order = ["raw", "local", "global", "ltn"]
    vals = [((s3[s3.system == k].cap_item.values - B)
             / (s3[s3.system == k].ceil_item.values - B)) for k in order]
    ax.bar(range(len(order)), [v.mean() for v in vals],
           yerr=[v.std() for v in vals], capsize=3,
           color=[L.SYSTEM_COLOR[k] for k in order], width=.62)
    ax.set_xticks(range(len(order)), [L.SYSTEM_LABEL[k] for k in order],
                  rotation=30, ha="right", fontsize=7.5)
    ax.set_ylim(0, 1.0)
    ax.set_ylabel(f"Allocation skill $A_M({B})$")
    ax.set_title("C. At full constraints\n(dosimetry, CNN)", fontsize=9)

    axes[0].legend(frameon=False, fontsize=6.5, loc="lower center",
                   bbox_to_anchor=(1.15, -0.30), ncol=4, handlelength=1.2,
                   columnspacing=1.4, borderpad=.1)
    fig.suptitle("The monitoring staircase reappears under locked "
                 "verification: same budget and verification action, "
                 "different allocations", fontsize=10, y=1.04)
    save(fig, out, "allocation_staircase")


def expert_conditions(df):
    df = df[df.system.isin(P)]
    return df[(df.system == "ltn")
              | ((df.system == "global") & (df.level != "L1"))
              | (df.system.isin(["raw", "local"]) & (df.level == "L1"))]


def within(df):
    out = []
    for run, s in df.groupby("run"):
        if s.M_ratio.nunique() > 2:
            r = spearmanr(s.M_ratio, s.cap_item)[0]
            if np.isfinite(r):
                out.append({"frontend": s.frontend.iloc[0], "rho": r})
    return pd.DataFrame(out)


def bridge(m, g, out):
    """Within-configuration centred scatter: monitoring vs allocation.

    Both variables are demeaned inside each configuration, which removes
    between-configuration intercepts (front-end, difficulty) and leaves only
    the variation the within-configuration analysis is built on. The fitted
    line is descriptive; the inferential result is the 40 separate
    within-configuration Spearman correlations annotated on each panel.
    """
    gp = g[(g.budget == B) & (g.grain == "person")].copy()
    gp["skill"] = (gp.cap_item - B) / (gp.ceil_item - B)
    keys = ["run", "frontend", "level", "system"]
    b = expert_conditions(m.merge(gp[keys + ["cap_item", "skill"]], on=keys,
                                  how="inner")).dropna(
        subset=["M_ratio", "cap_item"])
    ycol = "skill"
    ylab = r"Within-configuration $\Delta$ allocation skill $A_M(0.25)$"

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.3), sharex=True, sharey=True)
    fig.subplots_adjust(wspace=0.08, top=0.80)
    for ax, (title, d) in zip(axes, [("A. All confidence systems", b),
                                     ("B. Symbolic systems only\n(Raw excluded)",
                                      b[b.system != "raw"])]):
        d = d.copy()
        d["dM"] = d.M_ratio - d.groupby("run").M_ratio.transform("mean")
        d["dY"] = d[ycol] - d.groupby("run")[ycol].transform("mean")
        rhos = []
        for _, sub in d.groupby("run"):
            if sub.M_ratio.nunique() > 2:
                rr = spearmanr(sub.M_ratio, sub[ycol])[0]
                if np.isfinite(rr):
                    rhos.append(rr)
        rhos = np.array(rhos)
        ax.axhline(0, color="#BBB", lw=.8, zorder=0)
        ax.axvline(0, color="#BBB", lw=.8, zorder=0)
        for sy in P:
            for fe in ["cnn", "vlm"]:
                k = (d.system == sy) & (d.frontend == fe)
                if k.any():
                    ax.scatter(d.dM[k], d.dY[k], s=26, alpha=.55,
                               color=L.SYSTEM_COLOR[sy],
                               marker=L.FRONTEND_MARKER[fe],
                               edgecolor="none", zorder=2)
        z = np.polyfit(d.dM, d.dY, 1)
        xs = np.linspace(d.dM.min(), d.dM.max(), 50)
        ax.plot(xs, np.polyval(z, xs), color="k", lw=1.3, zorder=3)
        ax.set_xlabel(r"Within-configuration $\Delta$ M-Ratio")
        ax.set_title(title, fontsize=9)
        ax.text(0.03, 0.97,
                f"{int((rhos > 0).sum())}/{len(rhos)} positive\n"
                f"median $\\rho$ = {np.median(rhos):.3f}",
                transform=ax.transAxes, fontsize=7.5, va="top")
    axes[0].set_ylabel(ylab)

    from matplotlib.lines import Line2D
    handles = [Line2D([], [], color=L.SYSTEM_COLOR[s], marker="o", ls="",
                      ms=5, label=L.SYSTEM_LABEL[s]) for s in P]
    handles += [Line2D([], [], color="#555", marker=L.FRONTEND_MARKER[f],
                       ls="", ms=5, label=L.FRONTEND_LABEL[f])
                for f in ["cnn", "vlm"]]
    axes[1].legend(handles=handles, frameon=False, fontsize=6.5, ncol=2,
                   loc="lower right", handletextpad=.3, columnspacing=.8)
    # The fitted line is descriptive. The inferential evidence is the 40
    # separate within-configuration Spearman correlations annotated on
    # each panel, not any statistic attached to the pooled line.
    fig.suptitle("Better monitoring accompanies better allocation within "
                 "fixed configurations", fontsize=10, y=0.99)
    save(fig, out, "monitoring_allocation_bridge")


def main(runs_dir="runs", out="paper_figures/generated"):
    m, g = load(runs_dir)
    sp = os.path.join(runs_dir, "sudoku_control_table.csv")
    sud = pd.read_csv(sp) if os.path.exists(sp) else None
    if sud is not None:
        sud = sud[sud["aggregator"] == config.DOC_CONF]
    print("writing figures:")
    monitoring_staircase(m, out)
    allocation_staircase(g, sud, out)
    bridge(m, g, out)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "runs",
         sys.argv[2] if len(sys.argv) > 2 else "paper_figures/generated")
