"""Random-policy rollout of SingleIntersectionEnv: sanity check of obs, dt, reward and wall time.

python scripts/rollout_random.py [--episodes 2] [--episode-s 600] [--seed 0]
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.envs.reward import load_reward_config  # noqa: E402
from src.envs.single_intersection import SingleIntersectionEnv  # noqa: E402
from src.utils.paths import config_dir  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=2)
    ap.add_argument("--episode-s", type=float, default=600)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    env = SingleIntersectionEnv(yaml.safe_load((config_dir() / "env.yaml").read_text()),
                                load_reward_config(), episode_s=a.episode_s)
    rng = np.random.default_rng(a.seed)
    for ep in range(a.episodes):
        t0, (obs, _) = time.time(), env.reset(seed=a.seed + ep)
        steps, ret, dts, done = 0, 0.0, [], False
        while not done:
            obs, r, term, trunc, info = env.step(int(rng.integers(2)))
            ret, steps, done = ret + r, steps + 1, term or trunc
            dts.append(info["dt"])
        print(f"episode {ep}: steps={steps} return={ret:.1f} mean_dt={np.mean(dts):.2f} "
              f"max_dt={max(dts):.0f} wall={time.time() - t0:.1f}s traffic{obs['traffic'].shape} v2x{obs['v2x'].shape}")
    env.close()
