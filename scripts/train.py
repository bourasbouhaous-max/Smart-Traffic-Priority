"""Train one experiment config with one seed. Progress goes to a log file only.

python scripts/train.py --config configs/experiments/mlp_single_smoke.yaml --seed 0
Writes results/<exp>/seed_<n>/{metrics.csv, tb/, config.yaml, run_info.yaml, model.pt, train.log}
"""
import argparse
import copy
import sys
import time
from pathlib import Path

import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.algos.ppo_recurrent import train  # noqa: E402
from src.envs.features import OBS_DIMS  # noqa: E402
from src.envs.reward import load_reward_config  # noqa: E402
from src.envs.vec import SubprocVec  # noqa: E402
from src.utils.logging import CSVLogger, git_sha, package_versions  # noqa: E402
from src.utils.paths import config_dir, project_root, results_dir  # noqa: E402
from src.utils.seeding import seed_all  # noqa: E402

FIELDS = ["update", "global_step", "mean_ep_return", "n_episodes", "mean_step_reward", "pg_loss", "v_loss",
          "entropy", "approx_kl", "clipfrac", "lr", "sps"]


def load_env_cfg(cfg):
    env = yaml.safe_load((project_root() / cfg["env_config"]).read_text())
    env["v2x"]["enabled"] = cfg["env"].get("obs_source", "v2x") == "v2x"
    return env


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--seed", type=int, required=True)
    a = ap.parse_args()
    cfg = yaml.safe_load(Path(a.config).read_text())
    out = results_dir() / cfg["name"] / f"seed_{a.seed}"
    out.mkdir(parents=True, exist_ok=True)
    logf = open(out / "train.log", "a", buffering=1)
    log = lambda s: logf.write(f"{time.strftime('%H:%M:%S')} {s}\n")
    (out / "config.yaml").write_text(Path(a.config).read_text())
    (out / "run_info.yaml").write_text(yaml.safe_dump({"git_sha": git_sha(), "versions": package_versions(),
                                                       "seed": a.seed}))
    torch.set_num_threads(cfg.get("torch_threads", 2))
    seed_all(a.seed)
    env_cfg = load_env_cfg(cfg)
    envs = SubprocVec(env_cfg, load_reward_config(project_root() / cfg["reward_config"]), cfg["env"]["episode_s"],
                      cfg["ppo"]["num_envs"], seed_base=1_000_000 + a.seed * 100_000)   # disjoint from eval seeds
    from torch.utils.tensorboard import SummaryWriter
    writer = SummaryWriter(str(out / "tb"))
    t0 = time.time()
    try:
        with CSVLogger(out / "metrics.csv", FIELDS) as logger:
            policy, _ = train(cfg, envs, OBS_DIMS, logger, writer, log, a.seed)
    finally:
        envs.close()
        writer.close()
    torch.save({"state_dict": policy.state_dict(), "model": cfg["model"], "obs_dims": OBS_DIMS,
                "experiment": cfg}, out / "model.pt")
    log(f"done in {time.time() - t0:.0f}s")
    print(f"done {out} in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
