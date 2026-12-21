"""One controller, one seed, one episode on scenarios/single.

python scripts/evaluate.py --controller emergency_preemption --seed 0 [--end SECONDS_OF_DAY]
Writes results/<controller>/seed_<n>/{metrics.csv,tripinfo.xml}.
"""
import argparse
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.baselines import NAMES  # noqa: E402
from src.baselines.runner import run_episode  # noqa: E402
from src.envs.reward import load_reward_config  # noqa: E402
from src.eval.free_flow import free_flow_duration  # noqa: E402
from src.eval.metrics import episode_metrics, parse_tripinfo  # noqa: E402
from src.utils.logging import CSVLogger  # noqa: E402
from src.utils.paths import config_dir, results_dir  # noqa: E402

FIELDS = ["controller", "seed", "amb_travel_time", "amb_delay", "amb_stops", "d_bus_in_window",
          "d_bus_out_window", "w_general", "throughput", "n_switches"]


def evaluate(controller, seed, root=None, begin=None, end=None) -> dict:
    env, rc = yaml.safe_load((config_dir() / "env.yaml").read_text()), load_reward_config()
    root = Path(root) if root else results_dir()
    out = root / controller / f"seed_{seed}"
    plan, n_sw = run_episode(controller, seed, out, begin, end)
    trips = parse_tripinfo(out / "tripinfo.xml")
    ff = {}
    for e in plan:
        stop = e.get("stop")
        ff[e["id"]] = free_flow_duration(env, e["type"], e["route"], stop, e["dwell_s"], t0=begin)
    row = {"controller": controller, "seed": seed, "n_switches": n_sw,
           **episode_metrics(trips, plan, ff, rc)}
    with CSVLogger(out / "metrics.csv", FIELDS) as w:
        w.write(row)
    return row


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--controller", required=True, choices=NAMES)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--begin", type=float)
    ap.add_argument("--end", type=float)
    a = ap.parse_args()
    print(evaluate(a.controller, a.seed, begin=a.begin, end=a.end))
