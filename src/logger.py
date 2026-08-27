"""Run folders, trial CSVs, and the master control log (Paper 1 pattern)."""
import os, json, datetime
import pandas as pd


def create_run_dir(runs_dir="runs"):
    ts = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    run_dir = os.path.join(runs_dir, ts)
    os.makedirs(run_dir, exist_ok=True)
    return run_dir, ts


def save_config(run_dir, cfg_module, extra):
    d = {k: v for k, v in vars(cfg_module).items()
         if k.isupper() and not k.startswith("_")}
    d.update(extra)
    d = {k: (v if isinstance(v, (int, float, str, bool, list)) else str(v))
         for k, v in d.items()}
    with open(os.path.join(run_dir, "config.json"), "w") as f:
        json.dump(d, f, indent=2)
    return d


def save_df(run_dir, df, name):
    df.to_csv(os.path.join(run_dir, name), index=False)


def append_master(runs_dir, row):
    path = os.path.join(runs_dir, "master_control_log.csv")
    df = pd.DataFrame([row])
    df.to_csv(path, mode="a", header=not os.path.exists(path), index=False)
