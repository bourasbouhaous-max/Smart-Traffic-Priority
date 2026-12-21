"""3+ seeds x 4 controllers on scenarios/single -> results/baselines_single/summary.csv + markdown table.

python scripts/run_baselines.py [--seeds 0 1 2] [--workers 4] [--end SECONDS_OF_DAY]
"""
import argparse
import copy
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

METRICS = ["n_amb", "amb_delay", "amb_stops", "d_bus_in_window", "w_general", "throughput", "n_switches"]
MODES = ["v2x", "oracle"]


def _job(args):
    from scripts.evaluate import evaluate
    c, s, root, end, env = args
    t = time.time()
    row = evaluate(c, s, root=root, end=end, env=env)
    print(f"done {env['v2x']['enabled'] and 'v2x' or 'oracle'} {c} seed={s} in {time.time() - t:.0f}s", flush=True)
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=list(range(10)))
    ap.add_argument("--modes", nargs="+", default=MODES, choices=MODES)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--end", type=float)
    a = ap.parse_args()
    base = yaml.safe_load((config_dir() / "env.yaml").read_text())
    root = results_dir() / "baselines_single"
    jobs = []
    for m in a.modes:
        env = copy.deepcopy(base)
        env["v2x"]["enabled"] = m == "v2x"
        jobs += [(c, s, str(root / m), a.end, env) for c in NAMES for s in a.seeds]
    t = time.time()
    with ProcessPoolExecutor(a.workers) as ex:
        rows = list(ex.map(_job, jobs))
    print(f"total {time.time() - t:.0f}s for {len(jobs)} runs", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(root / "all_runs.csv", index=False)
    g = df.groupby(["mode", "controller"])[METRICS]
    summ = g.mean().add_suffix("_mean").join(g.std().add_suffix("_std"))
    summ.insert(0, "n_seeds", df.groupby(["mode", "controller"]).size())
    summ = summ.reindex([(m, c) for m in a.modes for c in NAMES])
    factor = load_reward_config()["fairness_factor"]
    summ["fairness"] = ["ok" if r.w_general_mean <= factor * summ.loc[(m, "fixed_time"), "w_general_mean"] else "FAILED"
                        for (m, _), r in summ.iterrows()]
    summ.to_csv(root / "summary.csv")
    f = lambda r, k: f"{r[k + '_mean']:.2f} ± {r[k + '_std']:.2f}"
    print("\n| mode | controller | amb delay (s) | amb stops | n_amb | D_bus in-window (s) | W_general (s) | throughput | switches | fairness |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for (m, c), r in summ.iterrows():
        print(f"| {m} | {c} | {f(r, 'amb_delay')} | {f(r, 'amb_stops')} | {r['n_amb_mean']:.1f} | "
              f"{f(r, 'd_bus_in_window')} | {f(r, 'w_general')} | {r['throughput_mean']:.0f} | "
              f"{r['n_switches_mean']:.0f} | {r['fairness']} |")


if __name__ == "__main__":
    main()
