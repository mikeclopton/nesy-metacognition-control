"""Metacognition metrics: M-Ratio (meta-d'/d'), AUC2, delta-conf, gamma.

M-Ratio uses a one-vs-rest decomposition over digits. Fitting is separated
from support selection so the caller can freeze one digit support per
configuration, making values comparable across systems and constraint levels.

meta-d': Maniscalco & Lau (2012), via metadpy (Legrand, 2020). d' correction:
Hautus (1995). Gamma: Goodman & Kruskal (1954).
"""
import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.metrics import roc_auc_score


def analytic_dprime(stimuli, responses):
    stimuli = np.asarray(stimuli, dtype=int)
    responses = np.asarray(responses, dtype=int)
    n_signal = stimuli.sum()
    n_noise = len(stimuli) - n_signal
    if n_signal == 0 or n_noise == 0:
        return np.nan
    hits = ((stimuli == 1) & (responses == 1)).sum()
    fas = ((stimuli == 0) & (responses == 1)).sum()
    hit_rate = (hits + 0.5) / (n_signal + 1)
    fa_rate = (fas + 0.5) / (n_noise + 1)
    return float(norm.ppf(hit_rate) - norm.ppf(fa_rate))


def bin_confidence(confidence, n_ratings, mode="equal_width"):
    c = pd.Series(np.asarray(confidence, dtype=float))
    if mode == "equal_width":
        return (pd.cut(c, bins=n_ratings, labels=False) + 1).astype(int).values
    ranks = c.rank(method="first")
    return (pd.qcut(ranks, q=n_ratings, labels=False) + 1).astype(int).values


def compute_auc2(confidence, correct):
    if len(np.unique(correct)) < 2:
        return np.nan
    return roc_auc_score(correct, confidence)


def compute_delta_conf(confidence, correct):
    m = correct == 1
    if m.sum() == 0 or (~m).sum() == 0:
        return np.nan
    return confidence[m].mean() - confidence[~m].mean()


def compute_gamma(confidence, correct, n_ratings=5, mode="equal_width"):
    ratings = bin_confidence(confidence, n_ratings, mode)
    correct = np.asarray(correct, dtype=int)
    n0 = np.bincount(ratings[correct == 0], minlength=n_ratings + 1)
    n1 = np.bincount(ratings[correct == 1], minlength=n_ratings + 1)
    nc = nd = 0
    for i in range(1, n_ratings + 1):
        for j in range(1, n_ratings + 1):
            if j > i:
                nc += n0[i] * n1[j]
            elif j < i:
                nd += n0[i] * n1[j]
    if nc + nd == 0:
        return np.nan
    return (nc - nd) / (nc + nd)


def _fit_meta_d(stimuli, responses, ratings, n_ratings):
    from metadpy.mle import metad
    df = pd.DataFrame({
        "Stimuli": stimuli,
        "Accuracy": (stimuli == responses).astype(int),
        "Confidence": ratings,
    })
    result = metad(data=df, nRatings=n_ratings, stimuli="Stimuli",
                   accuracy="Accuracy", confidence="Confidence")
    return float(result["meta_d"].values[0])


def fit_per_digit(trials, systems, n_ratings=5, mode="equal_width",
                  digits=range(10)):
    """Fit meta-d' per digit for each system, in one pass.

    Returns the per-digit (d', meta-d') pairs and the set of digits on which
    every supplied system fitted. Selection is left to the caller so that one
    support can be frozen per configuration rather than chosen independently
    at each constraint level.
    """
    true_d = trials["true_digit"].values.astype(int)
    preds = trials["pred"].values.astype(int)
    confs = {s: trials[f"{s}_conf"].values.astype(float) for s in systems}
    ratings = {s: bin_confidence(c, n_ratings, mode) for s, c in confs.items()}

    per_digit = {s: {} for s in systems}
    fitted, dropped = set(), {}
    for digit in digits:
        stimuli = (true_d == digit).astype(int)
        responses = (preds == digit).astype(int)
        d = analytic_dprime(stimuli, responses)
        if np.isnan(d) or d <= 0:
            dropped[digit] = "degenerate or non-positive d'"
            continue
        fits, failed = {}, None
        for s in systems:
            try:
                fits[s] = _fit_meta_d(stimuli, responses, ratings[s], n_ratings)
            except Exception as e:
                failed = f"{s}: {type(e).__name__}"
                break
        if failed:
            dropped[digit] = failed
            continue
        fitted.add(digit)
        for s in systems:
            per_digit[s][digit] = (d, fits[s])
    return per_digit, fitted, dropped


def metrics_on_support(trials, systems, per_digit, support, n_ratings=5,
                       mode="equal_width"):
    """Assemble metrics over a fixed digit support."""
    correct = trials["correct"].values.astype(int)
    confs = {s: trials[f"{s}_conf"].values.astype(float) for s in systems}
    keep = sorted(d for d in support if all(d in per_digit[s] for s in systems))
    out = {}
    for s in systems:
        if keep:
            ds = [per_digit[s][k][0] for k in keep]
            mds = [per_digit[s][k][1] for k in keep]
            mratio = float(np.mean([m / d for d, m in zip(ds, mds)]))
            d_mean, md_mean = float(np.mean(ds)), float(np.mean(mds))
        else:
            d_mean = md_mean = mratio = np.nan
        c = confs[s]
        out[s] = {"accuracy": float(correct.mean()), "d_prime": d_mean,
                  "meta_d_prime": md_mean, "M_ratio": mratio,
                  "n_digits": len(keep),
                  "AUC2": compute_auc2(c, correct),
                  "delta_conf": compute_delta_conf(c, correct),
                  "gamma": compute_gamma(c, correct, n_ratings, mode)}
    return out, {"digits_used": keep}


def compute_metrics(trials, systems, n_ratings=5, mode="equal_width",
                    digits=range(10)):
    """trials: DataFrame with true_digit, pred, correct, {sys}_conf columns.
    Returns {system: metrics dict}, diagnostics. P1 protocol: a digit counts
    only if the meta-d' fit succeeds for ALL systems."""
    true_d = trials["true_digit"].values.astype(int)
    preds = trials["pred"].values.astype(int)
    correct = trials["correct"].values.astype(int)
    confs = {s: trials[f"{s}_conf"].values.astype(float) for s in systems}
    ratings = {s: bin_confidence(c, n_ratings, mode) for s, c in confs.items()}

    per_digit = {s: {} for s in systems}
    digits_used, digits_dropped = [], {}
    for digit in digits:
        stimuli = (true_d == digit).astype(int)
        responses = (preds == digit).astype(int)
        d = analytic_dprime(stimuli, responses)
        if np.isnan(d) or d <= 0:
            digits_dropped[digit] = "degenerate or non-positive d'"
            continue
        fits, failed = {}, None
        for s in systems:
            try:
                fits[s] = _fit_meta_d(stimuli, responses, ratings[s], n_ratings)
            except Exception as e:
                failed = f"{s}: {type(e).__name__}"
                break
        if failed:
            digits_dropped[digit] = failed
            continue
        digits_used.append(digit)
        for s in systems:
            per_digit[s][digit] = (d, fits[s])

    out = {}
    for s in systems:
        if digits_used:
            ds = [per_digit[s][k][0] for k in digits_used]
            mds = [per_digit[s][k][1] for k in digits_used]
            mratio = float(np.mean([m / d for d, m in zip(ds, mds)]))
            d_mean, md_mean = float(np.mean(ds)), float(np.mean(mds))
        else:
            d_mean = md_mean = mratio = np.nan
        c = confs[s]
        out[s] = {"accuracy": float(correct.mean()), "d_prime": d_mean,
                  "meta_d_prime": md_mean, "M_ratio": mratio,
                  "AUC2": compute_auc2(c, correct),
                  "delta_conf": compute_delta_conf(c, correct),
                  "gamma": compute_gamma(c, correct, n_ratings, mode)}
    return out, {"digits_used": digits_used, "digits_dropped": digits_dropped}
