"""Checks the constrained inference against brute-force enumeration.

Verifies that probabilistic posteriors and the fuzzy (max, t-norm) dynamic
program match exhaustive enumeration on reduced documents, under both the
product and Godel t-norms.

    python tests/test_exact.py
"""
import sys, itertools
import numpy as np
sys.path.insert(0, ".")
from src.documents import Field, Document
from src.inference import posteriors


def mini_dosi(variant=0):
    fields = {}
    if variant == 0:
        doses = {(0, 0): 1, (0, 1): 0, (1, 0): 1, (1, 1): 1}
    else:
        doses = {(0, 0): 0, (0, 1): 2, (1, 0): 1, (1, 1): 0}
    for (i, q), v in doses.items():
        fields[f"d{i}_{q}"] = Field(f"d{i}_{q}", 1, v)
    t = [doses[(i, 0)] + doses[(i, 1)] for i in range(2)]
    fields["t0"] = Field("t0", 1, t[0]); fields["r0"] = Field("r0", 1, t[0])
    fields["t1"] = Field("t1", 1, t[1]); fields["r1"] = Field("r1", 1, t[1])
    fields["coll"] = Field("coll", 1, t[0] + t[1])
    cons = {"L1": [(["d0_0", "d0_1"], "t0"), (["d1_0", "d1_1"], "t1")],
            "L2": [(["t0", "t1"], "coll")],
            "L3": [(["t0"], "r0"), (["t1"], "r1"), (["r0", "r1"], "coll")]}
    d = Document("dosimetry", 0, fields, cons)
    d.build_cells()
    return d


def restricted_softmax(doc, rng, dmax=3):
    sm = np.zeros((doc.n_cells(), 10))
    for cid in range(doc.n_cells()):
        t = doc.true_digit(cid)
        p = rng.dirichlet(np.ones(dmax + 1)) * 0.5
        p[t] += 0.5
        sm[cid, :dmax + 1] = p / p.sum()
    return sm


def brute(doc, sm, tier, dmax=3):
    n = doc.n_cells()
    cons = doc.constraints_upto(tier)
    fidx = {fn: cid for cid, fn, pos in doc.cells}
    post = np.zeros((n, 10)); best_w, best_a = -1.0, None
    for a in itertools.product(range(dmax + 1), repeat=n):
        if any(sum(a[fidx[x]] for x in adds) != a[fidx[t]]
               for adds, t in cons):
            continue
        w = 1.0
        for c in range(n):
            w *= sm[c, a[c]]
        for c in range(n):
            post[c, a[c]] += w
        if w > best_w:
            best_w, best_a = w, a
    s = post.sum(axis=1, keepdims=True)
    return post / np.where(s > 0, s, 1), best_w


def run():
    import math
    rng = np.random.default_rng(7)
    for variant in (0, 1):
        doc = mini_dosi(variant)
        sm = restricted_softmax(doc, rng)
        for tier in ["L0", "L1", "L2", "L3"]:
            dp = posteriors(doc, sm, tier)
            if tier == "L0":
                err = np.abs(dp - sm).max()
            else:
                bf, bw = brute(doc, sm, tier)
                err = np.abs(dp - bf).max()
            print(f"OK v{variant} {tier}  max|DP-brute| = {err:.2e}")
            assert err < 1e-9





def brute_fuzzy(doc, sm, tier, kind, dmax=3):
    n = doc.n_cells()
    cons = doc.constraints_upto(tier)
    fidx = {fn: cid for cid, fn, pos in doc.cells}
    best = np.zeros((n, 10))
    comb = (lambda w, p: w * p) if kind == "product" else min
    for a in itertools.product(range(dmax + 1), repeat=n):
        if any(sum(a[fidx[x]] for x in adds) != a[fidx[t]]
               for adds, t in cons):
            continue
        w = 1.0
        for c in range(n):
            w = comb(w, sm[c, a[c]])
        for c in range(n):
            if w > best[c, a[c]]:
                best[c, a[c]] = w
    tops = best.max(axis=1, keepdims=True)
    return best / np.where(tops > 0, tops, 1)


def run_fuzzy():
    from src.fuzzy import fuzzy_posteriors
    rng = np.random.default_rng(11)
    for variant in (0, 1):
        doc = mini_dosi(variant)
        sm = restricted_softmax(doc, rng)
        for kind in ("product", "godel"):
            for tier in ["L1", "L2", "L3"]:
                fz = fuzzy_posteriors(doc, sm, tier, tnorm=kind, measure="ratio")
                bf = brute_fuzzy(doc, sm, tier, kind)
                err = np.abs(fz - bf).max()
                print(f"OK fuzzy-{kind} v{variant} {tier} "
                      f"max|DP-brute| = {err:.2e}")
                assert err < 1e-9, (kind, variant, tier)
    print("fuzzy exactness verified: (max, t-norm) DP == brute force")


if __name__ == "__main__":
    run()
    run_fuzzy()
