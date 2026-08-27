"""DeepProbLog certification of the row-scoped marginals.

Evaluates the ProbLog program for one worker row natively (Manhaeve et al.,
2021) for comparison against the engine. Cells are truncated to their top-3
digits, since the full circuit does not compile at document scale.

    python -m src.dpl 5
"""
import numpy as np
from problog.program import PrologString
from problog import get_evaluatable

TOP_K = 3

RULES = """
pa(S) :- digit(1,X), digit(3,Y), S is X+Y.
pb(S) :- digit(5,X), digit(7,Y), S is X+Y.
ones(C) :- pa(Sa), pb(Sb), digit(10,To), S is Sa+Sb, To =:= S mod 10, C is S // 10.
qa(S) :- digit(0,X), digit(2,Y), S is X+Y.
qb(S) :- digit(4,X), digit(6,Y), S is X+Y.
tens(C1,C2) :- qa(Sa), qb(Sb), digit(9,Tt), S is Sa+Sb+C1, Tt =:= S mod 10, C2 is S // 10.
row_ok :- ones(C1), tens(C1,C2), digit(8,C2).
con(I,D) :- digit(I,D), row_ok.
"""



_AD_DEC = 9                      # decimals printed for annotated-disjunction
_AD_TARGET = 1.0 - 1e-6          # weights sum to exactly this, strictly < 1


def _ad_weights(pk):
    """Top-K weights whose printed forms sum to exactly _AD_TARGET.

    ProbLog rejects an annotated disjunction whose weights exceed 1. A float32
    softmax renormalised over the top K can overshoot by ~1e-7, so the weights
    are quantised to integers at _AD_DEC decimals and the remainder given to
    the largest, making the sum exact by construction.
    """
    pk = np.asarray(pk, dtype=np.float64)
    tot = float(pk.sum())
    if not np.isfinite(tot) or tot <= 0:
        pk = np.full(len(pk), 1.0 / len(pk))
    else:
        pk = pk / tot
    scale = 10 ** _AD_DEC
    budget = int(round(_AD_TARGET * scale))
    ints = [int(np.floor(p * budget)) for p in pk]
    ints[int(np.argmax(pk))] += budget - sum(ints)      # remainder to the top
    ints = [max(i, 0) for i in ints]
    if sum(ints) > budget:                              # paranoia
        ints[int(np.argmax(ints))] -= sum(ints) - budget
    return [i / scale for i in ints]


def row_cell_ids(doc):
    """Cell ids of each person-row in program slot order:
    q0..q3 (tens,ones interleaved as slots 0-7), annual (slots 8-10)."""
    P = sum(1 for k in doc.fields if k.startswith("t"))
    Q = sum(1 for k in doc.fields if k.startswith("d0_"))
    rows = []
    for i in range(P):
        ids = []
        for q in range(Q):
            ids += [c for c, fn, _ in doc.cells if fn == f"d{i}_{q}"]
        ids += [c for c, fn, _ in doc.cells if fn == f"t{i}"]
        rows.append(ids)
    return rows


def row_conf(softmax, locked, cell_ids):
    """P(locked digit | row_ok) per cell, and support mass coverage."""
    facts, coverage = [], []
    for slot, cid in enumerate(cell_ids):
        top = np.argsort(-softmax[cid])[:TOP_K]
        pk = np.asarray(softmax[cid][top], dtype=np.float64)
        coverage.append(float(pk.sum()))
        facts.append("; ".join(
            f"{w:.{_AD_DEC}f}::digit({slot},{int(top[j])})"
            for j, w in enumerate(_ad_weights(pk))) + ".")
    queries = ["query(row_ok)."]
    queries += [f"query(con({slot},{int(locked[cid])}))."
                for slot, cid in enumerate(cell_ids)]
    prog = "\n".join(facts) + RULES + "\n".join(queries)
    r = get_evaluatable().create_from(PrologString(prog)).evaluate()
    vals = {str(k): float(v) for k, v in r.items()}
    z = vals["row_ok"]
    out = np.zeros(len(cell_ids))
    for slot, cid in enumerate(cell_ids):
        out[slot] = (vals[f"con({slot},{int(locked[cid])})"] / z
                     if z > 0 else np.nan)
    return out, float(np.mean(coverage))


def dpl_conf_of_locked(doc, softmax, locked):
    """dpl_conf per cell (row cells via ProbLog; others = raw), plus mean
    truncation mass coverage over the document's rows."""
    out = np.array([softmax[c, locked[c]] for c in range(doc.n_cells())],
                   dtype=float)
    covs = []
    for ids in row_cell_ids(doc):
        conf, cov = row_conf(softmax, locked, ids)
        covs.append(cov)
        for slot, cid in enumerate(ids):
            if not np.isnan(conf[slot]):
                out[cid] = conf[slot]
    return out, float(np.mean(covs))


def truncated_softmax(softmax, cell_ids):
    """Zero all but each cell's top-K digits, renormalized (what the
    framework actually sees)."""
    sm = softmax.copy()
    for cid in cell_ids:
        top = np.argsort(-sm[cid])[:TOP_K]
        row = np.zeros(10)
        row[top] = sm[cid][top]
        sm[cid] = row / row.sum()
    return sm


def certify(n_docs=5, seed=7, corrupt=0.08):
    """Two-way certification.
    (i)  framework vs engine on IDENTICAL truncated support -> proves the
         ProbLog computation is exact (should be ~1e-9).
    (ii) truncated vs full-support exact-L1 -> the truncation footprint,
         bounded by the reported support mass (synthetic perception is the
         worst case; CNN/VLM softmax is far peakier)."""
    from src.documents import generate
    from src.perception import SyntheticPerception
    from src.inference import posteriors
    docs = generate("dosimetry", n_docs, seed=seed)
    per = SyntheticPerception(corrupt_rate=corrupt, seed=seed)
    w_frame, w_trunc, covs = 0.0, 0.0, []
    for doc in docs:
        sm = per.read_document(doc)
        locked = sm.argmax(axis=1)
        row_ids = [c for ids in row_cell_ids(doc) for c in ids]
        exact_full = posteriors(doc, sm, "L1")
        exact_trunc = posteriors(doc, truncated_softmax(sm, row_ids), "L1")
        dplc, cov = dpl_conf_of_locked(doc, sm, locked)
        covs.append(cov)
        for cid in row_ids:
            w_frame = max(w_frame,
                          abs(dplc[cid] - exact_trunc[cid, locked[cid]]))
            w_trunc = max(w_trunc,
                          abs(dplc[cid] - exact_full[cid, locked[cid]]))
    print(f"certify({n_docs} docs, synthetic worst-case):")
    print(f"  (i)  framework vs engine, same support: {w_frame:.2e}")
    print(f"  (ii) truncation footprint vs full-L1:   {w_trunc:.2e} "
          f"(mean support mass {np.mean(covs):.4f})")
    return w_frame


if __name__ == "__main__":
    import sys
    certify(int(sys.argv[1]) if len(sys.argv) > 1 else 5)
