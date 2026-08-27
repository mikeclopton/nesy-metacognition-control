"""Exact constrained marginals over dosimetry documents.

Marginals are computed by forward-backward dynamic programming over the
linear sum constraints: quarterly doses to the badge annual (L1), annuals to
the collective total (L2), and the pocket-badge cross-check (L3). Verified
against brute-force enumeration in tests/test_exact.py, and against ProbLog
and clingo in src/dpl.py and src/asp_check.py.
"""
import numpy as np



# ---------- shared utilities ----------

def field_value_dist(doc, softmax, name):
    """Distribution over a field's integer value from its digit softmaxes."""
    f = doc.fields[name]
    idx = [cid for cid, fn, pos in doc.cells if fn == name]
    dist = np.array([1.0])
    for cid in idx:
        dist = np.outer(dist, softmax[cid]).reshape(-1)   # base-10 positional
    return dist                                            # length 10**width


def value_post_to_digit_marginals(doc, name, value_post, out):
    """Write per-digit-cell marginals of a field from its value posterior."""
    f = doc.fields[name]
    idx = [cid for cid, fn, pos in doc.cells if fn == name]
    w = f.width
    vp = value_post / value_post.sum() if value_post.sum() > 0 else \
        np.full_like(value_post, 1.0 / len(value_post))
    for j, cid in enumerate(idx):
        m = np.zeros(10)
        div = 10 ** (w - 1 - j)
        for v, p in enumerate(vp):
            if p > 0:
                m[(v // div) % 10] += p
        out[cid] = m


def _xcorr_full(a, v):
    """np.correlate(a, v, mode='full') via FFT (a, v nonneg)."""
    from scipy.signal import fftconvolve
    return np.clip(fftconvolve(a, v[::-1]), 0, None)


def _conv(a, b):
    return np.convolve(a, b)


# ---------- dosimetry ----------

def _dosi_posteriors(doc, softmax, tier):
    import config as _c
    n_cells = doc.n_cells()
    out = np.zeros((n_cells, 10))
    if tier == "L0":
        for cid, fn, pos in doc.cells:
            out[cid] = softmax[cid]
        return out

    P = sum(1 for k in doc.fields if k.startswith("t"))
    Q = sum(1 for k in doc.fields if k.startswith("d0_"))

    qd = {i: [field_value_dist(doc, softmax, f"d{i}_{q}") for q in range(Q)]
          for i in range(P)}
    Pt = {i: field_value_dist(doc, softmax, f"t{i}") for i in range(P)}
    Pr = {i: field_value_dist(doc, softmax, f"r{i}") for i in range(P)}
    Pc = field_value_dist(doc, softmax, "coll")

    # per-person chain forward lists and person factor F_i(s)
    chainF = {}
    for i in range(P):
        fl = [np.array([1.0])]
        for q in range(Q):
            fl.append(_conv(fl[-1], qd[i][q]))
        chainF[i] = fl
    def person_factor(i):
        s_dist = chainF[i][Q].copy()
        L = min(len(s_dist), len(Pt[i]))
        F = np.zeros(len(s_dist))
        F[:L] = s_dist[:L] * Pt[i][:L]
        if tier == "L3":
            L2 = min(len(F), len(Pr[i]))
            F[:L2] *= Pr[i][:L2]
            F[L2:] = 0
        return F
    F = {i: person_factor(i) for i in range(P)}

    if tier == "L1":
        others_b = {i: None for i in range(P)}     # no collective coupling
        s_post = {i: F[i] for i in range(P)}
    else:
        # collective chain over persons; forward/backward by convolution
        cf = [np.array([1.0])]
        for i in range(P):
            cf.append(_conv(cf[-1], F[i]))
        cb = [None] * (P + 1)
        end = np.zeros(len(cf[P]))
        L = min(len(end), len(Pc))
        end[:L] = Pc[:L]
        cb[P] = end
        for i in range(P - 1, -1, -1):
            nxt = cb[i + 1]
            Fi = F[i]
            b = np.zeros(max(len(nxt) - len(Fi) + 1, 1))
            # b(s) = sum_v Fi(v) * nxt(s+v)  == correlate
            b = _xcorr_full(nxt, Fi)[len(Fi) - 1: len(Fi) - 1 + len(nxt)]
            cb[i] = b
        s_post = {}
        for i in range(P):
            fw, bw = cf[i], cb[i + 1]
            # others(s) = sum_u fw(u) * bw(u+s)  == correlation at lag s
            others = _xcorr_full(bw, fw)[len(fw) - 1:]
            L = min(len(F[i]), len(others))
            sp = np.zeros(len(F[i]))
            sp[:L] = F[i][:L] * others[:L]
            s_post[i] = sp

    # collective field posterior + digits
    if tier == "L1":
        value_post_to_digit_marginals(doc, "coll", Pc, out)
    else:
        cf_full = cf[P]
        L = min(len(cf_full), len(Pc))
        cpost = np.zeros(len(Pc))
        cpost[:L] = cf_full[:L] * Pc[:L]
        value_post_to_digit_marginals(doc, "coll", cpost, out)

    for i in range(P):
        sp = s_post[i]
        Zs = sp.sum()
        spn = sp / Zs if Zs > 0 else sp
        # t_i (and r_i) value posterior = s posterior masked to field support
        tpost = np.zeros(len(Pt[i]))
        L = min(len(tpost), len(spn))
        tpost[:L] = spn[:L]
        value_post_to_digit_marginals(doc, f"t{i}", tpost, out)
        if tier == "L3":
            value_post_to_digit_marginals(doc, f"r{i}", tpost.copy(), out)
        else:
            value_post_to_digit_marginals(doc, f"r{i}", Pr[i], out)

        # quarter-cell marginals conditioned on s_i posterior:
        # weight(s) = sp(s) / chain_total(s)  redistributed along the chain
        chain_tot = chainF[i][Q]
        w_s = np.zeros(len(chain_tot))
        L = min(len(w_s), len(sp))
        with np.errstate(divide="ignore", invalid="ignore"):
            w_s[:L] = np.where(chain_tot[:L] > 0, sp[:L] / chain_tot[:L], 0.0)
        # backward partial-chain dists with end weight w_s
        bl = [None] * (Q + 1)
        bl[Q] = w_s
        for q in range(Q - 1, -1, -1):
            nxt = bl[q + 1]
            d = qd[i][q]
            bl[q] = _xcorr_full(nxt, d)[len(d) - 1: len(d) - 1 + len(nxt)]
        for q in range(Q):
            fw = chainF[i][q]
            nxt = bl[q + 1]
            d = qd[i][q]
            others = _xcorr_full(nxt, fw)[len(fw) - 1:]
            L = min(len(d), len(others))
            vpost = np.zeros(len(d))
            vpost[:L] = d[:L] * others[:L]
            value_post_to_digit_marginals(doc, f"d{i}_{q}", vpost, out)
    return out


def posteriors(doc, softmax, tier):
    """(n_cells, 10) constraint-conditioned per-cell posteriors."""
    if doc.skin == "dosimetry":
        return _dosi_posteriors(doc, softmax, tier)
    raise ValueError(doc.skin)




NEG = -1e18


def _logs(p):
    return np.log(np.clip(p, 1e-300, None))


def _field_logdist(doc, softmax, name):
    idx = [cid for cid, fn, pos in doc.cells if fn == name]
    ld = np.array([0.0])
    for cid in idx:
        ld = (ld[:, None] + _logs(softmax[cid])[None, :]).reshape(-1)
    return ld                                   # length 10**width


def _write_field(doc, name, value, out):
    f = doc.fields[name]
    idx = [cid for cid, fn, pos in doc.cells if fn == name]
    for j, cid in enumerate(idx):
        out[cid] = (value // (10 ** (f.width - 1 - j))) % 10


# ---------------- dosimetry ----------------

