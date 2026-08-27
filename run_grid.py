"""Runs the full grid for one front-end.

    python run_grid.py cnn        # 4 coverage rungs x 5 seeds, ~1 h
    python run_grid.py vlm        # ~6 h on an RTX 3060

Resumable: finished configurations write a marker under .done/ and are skipped.
"""

import os
import subprocess
import sys

import config


def main(frontend):
    if frontend == "cnn":
        noise, rungs, extra = config.CNN_NOISE, config.CNN_RUNGS, []
    elif frontend == "vlm":
        noise, rungs = config.VLM_NOISE, config.VLM_RUNGS
        extra = ["--vlm-model", config.VLM_MODEL]
    else:
        raise SystemExit(__doc__)

    os.makedirs(".done", exist_ok=True)
    os.makedirs("logs", exist_ok=True)
    for cov in rungs:
        for seed in config.SEEDS:
            tag = f"{frontend}_{cov}_{seed}"
            if os.path.exists(f".done/{tag}"):
                print(f"skip {tag}")
                continue
            print(f"--- {tag} ---", flush=True)
            cmd = ["python", "run_experiment.py", "--frontend", frontend,
                   "--seed", str(seed), "--noise", str(noise),
                   "--coverage", str(cov),
                   "--n-docs", str(config.N_DOCUMENTS)] + extra
            with open(f"logs/{tag}.log", "a") as fh:
                ok = subprocess.run(cmd, stdout=fh, stderr=fh).returncode == 0
            if ok:
                open(f".done/{tag}", "w").close()
            else:
                print(f"!! FAILED: {tag} (see logs/{tag}.log)")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "")
