"""3+ seeds x 4 controllers on scenarios/single -> results/baselines_single/summary.csv + markdown table.

python scripts/run_baselines.py [--seeds 0 1 2] [--workers 4] [--end SECONDS_OF_DAY]
"""
import argparse
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.baselines import NAMES  # noqa: E402
from src.envs.reward import load_reward_config  # noqa: E402
from src.utils.paths import config_dir, results_dir  # noqa: E402

METRICS = ["amb_delay", "amb_stops", "d_bus_in_window", "w_general", "throughput", "n_switches"]


def _job(args):
    from scripts.evaluate import evaluate
    c, s, root, end = args
    t = time.time()
    row = evaluate(c, s, root=root, end=end)
    print(f"done {c} seed={s} in {time.time() - t:.0f}s", flush=True)
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--end", type=float)
    a = ap.parse_args()
    root = results_dir() / "baselines_single"
    jobs = [(c, s, str(root), a.end) for c in NAMES for s in a.seeds]
    t = time.time()
    with ProcessPoolExecutor(a.workers) as ex:
        rows = list(ex.map(_job, jobs))
    print(f"total {time.time() - t:.0f}s for {len(jobs)} runs", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(root / "all_runs.csv", index=False)
    g = df.groupby("controller")[METRICS]
    summ = g.mean().add_suffix("_mean").join(g.std().add_suffix("_std")).reindex(NAMES)
    summ.insert(0, "n_seeds", df.groupby("controller").size().reindex(NAMES))
    fair = summ.loc["fixed_time", "w_general_mean"] * load_reward_config()["fairness_factor"]
    summ["fairness"] = ["ok" if w <= fair else "FAILED" for w in summ["w_general_mean"]]
    summ.to_csv(root / "summary.csv")
    f = lambda r, m: f"{r[m + '_mean']:.2f} ± {r[m + '_std']:.2f}"
    print("\n| controller | amb delay (s) | amb stops | D_bus in-window (s) | W_general (s) | throughput | switches | fairness |")
    print("|---|---|---|---|---|---|---|---|")
    for c, r in summ.iterrows():
        print(f"| {c} | {f(r, 'amb_delay')} | {f(r, 'amb_stops')} | {f(r, 'd_bus_in_window')} | "
              f"{f(r, 'w_general')} | {r['throughput_mean']:.0f} | {r['n_switches_mean']:.0f} | {r['fairness']} |")


if __name__ == "__main__":
    main()
