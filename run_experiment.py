"""Runs one dosimetry configuration: a front-end, a seed, a degradation rung.

Renders documents, reads every cell with the frozen front-end, and saves
per-cell Raw/Local/Global/Fuzzy confidences for each constraint level to a
timestamped folder under runs/.

    python run_experiment.py --frontend cnn --seed 42 --noise 0.45 --coverage 0.3
    python run_experiment.py --frontend vlm --seed 42 --noise 0.20 --coverage 0.3

DeepProbLog certification is off by default; pass --dpl to compute it.
"""
import sys, argparse, time
sys.path.insert(0, ".")
import numpy as np
import pandas as pd
import config
from src import labels as L
from src.documents import generate
from src.inference import posteriors
from src.fuzzy import fuzzy_posteriors
from src.logger import create_run_dir, save_config, save_df, append_master


def get_perception(args, docs):
    if args.frontend == "synthetic":
        from src.perception import SyntheticPerception
        per = SyntheticPerception(corrupt_rate=args.corrupt, seed=args.seed)
        return [per.read_document(d) for d in docs]
    from src.documents import (load_mnist_pools, DegradationTransform,
                               render_document)
    import torch
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    _t0 = time.time()
    pools = load_mnist_pools()
    # Coverage is drawn per document so documents differ in legibility.
    rng = np.random.default_rng(args.seed)
    spread = config.DEGRADATION_SPREAD
    imgs = []
    for d in docs:
        cov = (float(np.clip(rng.uniform(args.coverage - spread,
                                         args.coverage + spread), 0.0, 0.95))
               if spread > 0 else args.coverage)
        deg = DegradationTransform(args.noise, config.OCCLUDE_PROB,
                                   cov, config.BLUR_KERNEL)
        imgs.append(render_document(d, pools, deg, args.seed))
    if args.frontend == "cnn":
        from src.perception import CNNPerception
        reader = CNNPerception(args.weights)
    else:
        from src.perception import VLMPerception
        reader = VLMPerception(model_name=args.vlm_model)
    out = []
    for i, im in enumerate(imgs):          # the VLM is silent for many
        out.append(reader.read_images(im))  # minutes otherwise
        if args.frontend == "vlm" and (i + 1) % 10 == 0:
            el = time.time() - _t0
            print(f"  {args.frontend}: {i+1}/{len(imgs)} docs "
                  f"({el/(i+1):.2f}s/doc, ~{el/(i+1)*(len(imgs)-i-1)/60:.1f} "
                  f"min left)", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frontend", default="synthetic",
                    choices=["synthetic", "cnn", "vlm"])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n-docs", type=int, default=config.N_DOCUMENTS)
    ap.add_argument("--noise", type=float, default=config.NOISE_STD)
    ap.add_argument("--coverage", type=float, default=0.3)
    ap.add_argument("--corrupt", type=float, default=0.06)
    ap.add_argument("--weights", default="models/mnist_net_10class.pth")
    ap.add_argument("--vlm-model", default=config.VLM_MODEL)
    ap.add_argument("--dpl", action="store_true",
                    help="also compute the DeepProbLog "
                         "certification column (slow)")
    args = ap.parse_args()

    run_dir, ts = create_run_dir()
    save_config(run_dir, config, vars(args))
    print(f"Logging to {run_dir}")

    docs = generate("dosimetry", args.n_docs, args.seed)
    sms = get_perception(args, docs)
    truth = [np.array([d.true_digit(c) for c in range(d.n_cells())])
             for d in docs]
    locked = [s.argmax(axis=1) for s in sms]
    lock_ok = [l == t for l, t in zip(locked, truth)]
    print(f"locked accuracy: {np.mean([c.mean() for c in lock_ok]):.4f}")

    posts_local = [posteriors(d, s, "L1") for d, s in zip(docs, sms)]

    dpl_cells, dpl_mass = None, np.nan
    if args.dpl:
        from src.dpl import dpl_conf_of_locked
        dpl_cells, masses, t0 = [], [], time.time()
        for i, d in enumerate(docs):
            cc, cov = dpl_conf_of_locked(d, sms[i], locked[i])
            dpl_cells.append(cc)
            masses.append(cov)
            if i == 4:
                pace = (time.time() - t0) / 5
                print(f"DPL pace: {pace:.1f}s/doc -> "
                      f"~{pace*args.n_docs/60:.0f} min this config")
        dpl_mass = float(np.mean(masses))
        print(f"DPL column done ({(time.time()-t0)/60:.1f} min, "
              f"mean support mass {dpl_mass:.4f})")

    for level in config.LEVELS:
        t0 = time.time()
        posts = [posteriors(d, s, level) for d, s in zip(docs, sms)]
        fuzz = [fuzzy_posteriors(d, s, level) for d, s in zip(docs, sms)]
        # Ratio-to-best variant, logged as a secondary column.
        fuzz_r = [fuzzy_posteriors(d, s, level, measure="ratio")
                  for d, s in zip(docs, sms)]
        trials = []
        for di, doc in enumerate(docs):
            lk = locked[di]
            cell = {"raw": sms[di][np.arange(doc.n_cells()), lk],
                    "local": (sms[di][np.arange(doc.n_cells()), lk]
                              if level == "L0" else
                              posts_local[di][np.arange(doc.n_cells()), lk]),
                    "global": posts[di][np.arange(doc.n_cells()), lk],
                    "ltn": fuzz[di][np.arange(doc.n_cells()), lk],
                    "ltn_ratio": fuzz_r[di][np.arange(doc.n_cells()), lk]}
            if dpl_cells is not None:
                cell["dpl"] = (cell["raw"] if level == "L0"
                               else dpl_cells[di])
            for cid, fn, pos in doc.cells:
                row = {"doc_id": doc.doc_id, "cell_id": cid, "field": fn,
                       "true_digit": truth[di][cid], "pred": lk[cid],
                       "correct": int(lk[cid] == truth[di][cid])}
                for s_name, v in cell.items():
                    row[f"{s_name}_conf"] = v[cid]
                trials.append(row)
        save_df(run_dir, pd.DataFrame(trials), f"trials_{level}.csv")
        if level != "L0":
            append_master("runs", {
                "timestamp": ts, "frontend": args.frontend,
                "seed": args.seed, "noise": args.noise,
                "coverage": args.coverage, "level": level,
                "locked_acc": float(np.mean([c.mean() for c in lock_ok])),
                "dpl_mass": dpl_mass})
        print(f"{level} ({L.LEVEL_LABEL_SHORT[level]}) done "
              f"({time.time()-t0:.0f}s)")
    print("run complete")


if __name__ == "__main__":
    main()
