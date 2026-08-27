"""Item confidence and budgeted selection under locked verification.

Per-cell confidences are compressed to one score per reviewable item, items
are ranked least-confident-first, and capture is the share of the total gain
recovered inside the budget. Gain is a count of wrong cells, so the arithmetic
mean is the matched aggregator (paper, Proposition 1); the alternatives are
retained for the sensitivity analysis.
"""
import numpy as np
import config


def doc_confidence(cell_conf, agg=None):
    """One score per reviewable item from its per-cell confidences.

    `agg` defaults to config.DOC_CONF. The arithmetic mean is the estimator
    matched to a count-valued gain; geometric and min are sensitivity
    variants. Geometric aggregation is a product of marginals, not the
    probability that an item is error-free: the constraints induce dependence
    among cells.
    """
    p = np.clip(np.asarray(cell_conf, dtype=float), 1e-12, 1.0)
    agg = agg or config.DOC_CONF
    if agg == "geometric_mean":
        return float(np.exp(np.mean(np.log(p))))
    if agg == "min":
        return float(p.min())
    return float(p.mean())                       # arithmetic (primary)


def capture_curve(conf, gain):
    """Capture at every budget, in one sort.

    Items are ranked least-confident-first; curve[k-1] is the share of total
    gain recovered by reviewing the first k. Chance is the budget fraction.
    """
    conf = np.asarray(conf, float)
    gain = np.asarray(gain, float)
    tot = gain.sum()
    if len(conf) == 0 or abs(tot) < 1e-9:
        return np.full(len(conf), np.nan)
    return np.cumsum(gain[np.argsort(conf)]) / tot


def oracle_curve(gain):
    """Best achievable curve: the highest-gain items first (the ceiling)."""
    gain = np.asarray(gain, float)
    tot = gain.sum()
    if abs(tot) < 1e-9:
        return np.full(len(gain), np.nan)
    return np.cumsum(np.sort(gain)[::-1]) / tot


def at_budget(curve, budget):
    """Read one point off a curve; returns NaN for an empty/degenerate run."""
    n = len(curve)
    if n == 0:
        return float("nan")
    return float(curve[max(1, int(round(budget * n))) - 1])


