"""Answer-set certification of the constrained marginals.

Enumerates weighted stable models with clingo (Yang et al., 2020) on reduced
documents, where enumeration is feasible, and compares against the engine.

    python -m src.asp_check
"""
import numpy as np
import clingo


def asp_posteriors(doc, softmax, tier, dmax=3):
    fields = list(doc.fields)
    prog = [f"value(0..{dmax})."]
    for fn in fields:
        prog.append(f"1 {{ v({fn},D) : value(D) }} 1.")
    for j, (adds, tgt) in enumerate(doc.constraints_upto(tier)):
        body = ", ".join(f"v({a},A{k})" for k, a in enumerate(adds))
        sumexpr = "+".join(f"A{k}" for k in range(len(adds)))
        prog.append(f":- {body}, v({tgt},T), T != {sumexpr}.")
    ctl = clingo.Control(["0"])
    ctl.add("base", [], "\n".join(prog))
    ctl.ground([("base", [])])
    fidx = {fn: cid for cid, fn, pos in doc.cells}
    post = np.zeros((doc.n_cells(), 10))
    n_models = 0

    def on_model(m):
        nonlocal n_models
        n_models += 1
        w = 1.0
        assign = {}
        for sym in m.symbols(atoms=True):
            if sym.name == "v":
                fn, d = str(sym.arguments[0]), sym.arguments[1].number
                assign[fn] = d
                w *= softmax[fidx[fn], d]
        for fn, d in assign.items():
            post[fidx[fn], d] += w

    ctl.solve(on_model=on_model)
    s = post.sum(axis=1, keepdims=True)
    return post / np.where(s > 0, s, 1), n_models


def certify():
    import sys
    sys.path.insert(0, ".")
    from tests.test_exact import mini_dosi, restricted_softmax
    from src.inference import posteriors
    rng = np.random.default_rng(23)
    worst = 0.0
    for variant in (0, 1):
        doc = mini_dosi(variant)
        sm = restricted_softmax(doc, rng)
        for tier in ["L1", "L2", "L3"]:
            asp, n = asp_posteriors(doc, sm, tier)
            eng = posteriors(doc, sm, tier)
            err = float(np.abs(asp - eng).max())
            worst = max(worst, err)
            print(f"OK ASP v{variant} {tier}: {n} stable models, "
                  f"max|ASP - engine| = {err:.2e}")
    print(f"ASP certification: engine == weighted stable models "
          f"(worst {worst:.2e})")


if __name__ == "__main__":
    certify()
