"""Sweep demand_scale with fixed_time (3 seeds); print W_general. Writes results/calibration/sweep.csv.

python scripts/calibrate_demand.py [--scales 0.5 1.0 1.5 2.0] [--seeds 0 1 2]
"""
import argparse
import copy
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.utils.paths import config_dir, results_dir  # noqa: E402


def _job(args):
    from src.baselines.runner import run_episode
    from src.eval.metrics import episode_metrics, parse_tripinfo
    scale, seed, env = args
    env = copy.deepcopy(env)
    env["demand_scale"] = scale
    with tempfile.TemporaryDirectory() as d:
        run_episode("fixed_time", seed, d, env=env)
        trips = parse_tripinfo(Path(d) / "tripinfo.xml")
    gen = [t["waitingTime"] for t in trips.values() if t.get("vType") == "car"]
    return {"scale": scale, "seed": seed, "w_general": sum(gen) / len(gen), "throughput": len(gen)}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--scales", type=float, nargs="+", default=[0.5, 1.0, 1.5, 2.0])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    a = ap.parse_args()
    env = yaml.safe_load((config_dir() / "env.yaml").read_text())
    with ProcessPoolExecutor(4) as ex:
        rows = list(ex.map(_job, [(sc, s, env) for sc in a.scales for s in a.seeds]))
    df = pd.DataFrame(rows)
    out = results_dir() / "calibration"
    out.mkdir(exist_ok=True)
    df.to_csv(out / "runs.csv", index=False)
    g = df.groupby("scale").agg(w_mean=("w_general", "mean"), w_std=("w_general", "std"),
                                throughput=("throughput", "mean"))
    g.to_csv(out / "sweep.csv")
    print("| demand_scale | W_general mean (s) | std | throughput |\n|---|---|---|---|")
    for sc, r in g.iterrows():
        print(f"| {sc} | {r.w_mean:.1f} | {r.w_std:.1f} | {r.throughput:.0f} |")
