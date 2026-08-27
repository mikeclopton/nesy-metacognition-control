"""Fuzzy conditioning over the constraint theory (Badreddine et al., 2022).

Computes max-marginal truth degrees under the product t-norm (Godel available),
normalises them to a possibility distribution, and scores the locked digit by
its Dubois-Prade singleton necessity. Ratio-to-best is kept as a logged
secondary column.
"""
import numpy as np


def _tnorm(a, b, kind):
    return a * b if kind == "product" else np.minimum(a, b)


def _maxconv(a, b, kind):
    """out[s] = max over u+v=s of a[u] (x) b[v]."""
    out = np.zeros(len(a) + len(b) - 1)
    if len(b) > len(a):
        a, b = b, a
    for v in range(len(b)):
        seg = _tnorm(a, b[v], kind)
        out[v:v + len(a)] = np.maximum(out[v:v + len(a)], seg)
    return out


def _maxcorr(long, short, kind):
    """out[s] = max over u of short[u] (x) long[u+s], s = 0..len(long)-1."""
    out = np.zeros(len(long))
    for u in range(len(short)):
        seg = _tnorm(long[u:], short[u], kind)
        out[:len(seg)] = np.maximum(out[:len(seg)], seg)
    return out


def _field_membership(doc, softmax, name, kind):
    """Membership of each field VALUE = t-norm over its digits' softmax."""
    idx = [cid for cid, fn, pos in doc.cells if fn == name]
    m = np.array([1.0])
    for cid in idx:
        m = _tnorm(m[:, None], softmax[cid][None, :], kind).reshape(-1)
    return m


def _value_to_digit_max(doc, name, value_m, out, measure="necessity"):
    """Per-digit-cell fuzzy marginal: MAX over field values with that
    digit (normalized per cell by the cell's max)."""
    f = doc.fields[name]
    idx = [cid for cid, fn, pos in doc.cells if fn == name]
    w = f.width
    for j, cid in enumerate(idx):
        m = np.zeros(10)
        div = 10 ** (w - 1 - j)
        for v, p in enumerate(value_m):
            d = (v // div) % 10
            if p > m[d]:
                m[d] = p
        out[cid] = (_possibilistic_confidence(m) if measure == "necessity"
                    else _ratio_to_best(m))


def _possibilistic_confidence(m):
    """Dubois-Prade singleton necessity over a normalised possibility
    distribution: 1 - max possibility of any competing digit.

    Normalising by the cell maximum instead would score the locked digit at
    exactly 1.0 on most cells, leaving nothing for meta-d' to separate; that
    variant is retained as `_ratio_to_best` for the saturation comparison.
    """
    if m.max() <= 0:
        return np.full(10, 0.1)
    mn = m / m.max()                      # normalize the possibility dist.
    top2 = np.partition(mn, -2)[-2:]
    best, runner = top2[1], top2[0]
    other = np.where(mn >= best, runner, best)   # max possibility of a rival
    return np.clip(1.0 - other, 0.0, 1.0)


def _ratio_to_best(m):
    """Ratio to the cell maximum; the logged secondary column."""
    top = m.max()
    return m / top if top > 0 else np.full(10, 0.1)


def fuzzy_posteriors(doc, softmax, tier, tnorm="product",
                     measure="necessity"):
    """(n_cells, 10) fuzzy conditional confidences at this level."""
    n_cells = doc.n_cells()
    out = np.zeros((n_cells, 10))
    if tier == "L0":
        for cid, fn, pos in doc.cells:
            out[cid] = (_possibilistic_confidence(softmax[cid])
                        if measure == "necessity"
                        else _ratio_to_best(softmax[cid]))
        return out

    P = sum(1 for k in doc.fields if k.startswith("t"))
    Q = sum(1 for k in doc.fields if k.startswith("d0_"))
    K = tnorm

    qm = {i: [_field_membership(doc, softmax, f"d{i}_{q}", K)
              for q in range(Q)] for i in range(P)}
    Mt = {i: _field_membership(doc, softmax, f"t{i}", K) for i in range(P)}
    Mr = {i: _field_membership(doc, softmax, f"r{i}", K) for i in range(P)}
    Mc = _field_membership(doc, softmax, "coll", K)

    chainF = {}
    for i in range(P):
        fl = [np.array([1.0])]
        for q in range(Q):
            fl.append(_maxconv(fl[-1], qm[i][q], K))
        chainF[i] = fl

    def coupled(i, others=None):
        """Elementwise (x) of everything meeting the chain total at s."""
        s = np.array(Mt[i])
        if tier == "L3":
            L = min(len(s), len(Mr[i]))
            s = _tnorm(s[:L], Mr[i][:L], K)
        if others is not None:
            L = min(len(s), len(others))
            s = _tnorm(s[:L], others[:L], K)
        return s

    def person_factor(i):
        c = coupled(i)
        L = min(len(chainF[i][Q]), len(c))
        return _tnorm(chainF[i][Q][:L], c[:L], K)

    F = {i: person_factor(i) for i in range(P)}

    others_of = {i: None for i in range(P)}
    if tier != "L1":
        cf = [np.array([1.0])]
        for i in range(P):
            cf.append(_maxconv(cf[-1], F[i], K))
        cb = [None] * (P + 1)
        end = np.zeros(len(cf[P]))
        L = min(len(end), len(Mc))
        end[:L] = Mc[:L]
        cb[P] = end
        for i in range(P - 1, -1, -1):
            cb[i] = _maxcorr(cb[i + 1], F[i], K)[:len(cf[i])]
        for i in range(P):
            others_of[i] = _maxcorr(cb[i + 1], cf[i], K)

    # Under Godel (min), independent components cap each other: a world's
    # degree is the min over ALL cells, so every cell's best is bounded by
    # the best achievable in every OTHER component. Product factorizes and
    # the caps cancel in normalization; min does not, so we apply them.
    comp_best = {}
    for i in range(P):
        comp_best[f"chain{i}"] = float(F[i].max())
    if tier != "L3":
        for i in range(P):
            comp_best[f"r{i}"] = float(Mr[i].max())
    if tier == "L1":
        comp_best["coll"] = float(Mc.max())
    if tier != "L1":
        L = min(len(cf[P]), len(Mc))
        comp_best["big"] = float(_tnorm(cf[P][:L], Mc[:L], K).max())
        for i in range(P):
            comp_best.pop(f"chain{i}", None)

    def cap_for(comp):
        if K == "product":
            return None
        rest = [v for k, v in comp_best.items() if k != comp]
        return min(rest) if rest else None

    def emit(name, vm, comp):
        c = cap_for(comp)
        if c is not None:
            vm = np.minimum(vm, c)
        _value_to_digit_max(doc, name, vm, out, measure)

    def comp_of_person(i):
        return f"chain{i}" if tier == "L1" else "big"

    if tier == "L1":
        emit("coll", Mc, "coll")
    else:
        L = min(len(cf[P]), len(Mc))
        emit("coll", _tnorm(cf[P][:L], Mc[:L], K), "big")

    for i in range(P):
        c = coupled(i, others_of[i])
        L = min(len(chainF[i][Q]), len(c))
        sp = _tnorm(chainF[i][Q][:L], c[:L], K)
        tm = np.zeros(len(Mt[i]))
        Lt = min(len(tm), len(sp))
        tm[:Lt] = sp[:Lt]
        emit(f"t{i}", tm, comp_of_person(i))
        if tier == "L3":
            emit(f"r{i}", tm.copy(), comp_of_person(i))
        else:
            emit(f"r{i}", Mr[i], f"r{i}")

        bl = [None] * (Q + 1)
        endw = np.zeros(len(chainF[i][Q]))
        endw[:L] = c[:L]
        bl[Q] = endw
        for q in range(Q - 1, -1, -1):
            bl[q] = _maxcorr(bl[q + 1], qm[i][q], K)[:len(chainF[i][q])]
        for q in range(Q):
            oth = _maxcorr(bl[q + 1], chainF[i][q], K)
            d = qm[i][q]
            L2 = min(len(d), len(oth))
            vm = np.zeros(len(d))
            vm[:L2] = _tnorm(d[:L2], oth[:L2], K)
            emit(f"d{i}_{q}", vm, comp_of_person(i))
    return out
