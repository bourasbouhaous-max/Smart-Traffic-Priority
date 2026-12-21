import numpy as np
import pytest
import yaml

from src.envs.features import OBS_DIMS
from src.envs.reward import load_reward_config, step_reward
from src.envs.single_intersection import SingleIntersectionEnv
from src.models import make_policy
from src.utils.paths import config_dir

EC = yaml.safe_load((config_dir() / "env.yaml").read_text())
RC = load_reward_config()


@pytest.fixture
def env():
    e = SingleIntersectionEnv(EC, RC, episode_s=300)
    yield e
    e.close()


def _rollout(env, seed, actions):
    obs, _ = env.reset(seed=seed)
    log = [obs]
    for a in actions:
        obs, r, term, trunc, info = env.step(a)
        log.append((obs, r, info["dt"]))
        if term or trunc:
            break
    return log


def test_obs_matches_model_factory_dims(env):
    obs, _ = env.reset(seed=0)
    assert obs["traffic"].shape == (OBS_DIMS["traffic"],) == (40,)
    assert obs["v2x"].shape == (OBS_DIMS["n_classes"], OBS_DIMS["v2x"]) == (2, 6)
    assert env.observation_space.contains(obs)
    p = make_policy("cfc", OBS_DIMS, env.action_space.n, 32)
    import torch
    lg, v, _ = p.step(torch.tensor(obs["traffic"])[None], torch.tensor(obs["v2x"])[None],
                      torch.tensor(obs["dt"]), p.initial_state(1))
    assert lg.shape == (1, 2) and v.shape == (1,)


def test_reset_step_determinism(env):
    acts = [int(i % 3 == 0) for i in range(60)]
    a, b = _rollout(env, 5, acts), _rollout(env, 5, acts)
    assert len(a) == len(b)
    for x, y in zip(a[1:], b[1:]):
        assert x[1] == y[1] and x[2] == y[2]
        assert all(np.array_equal(x[0][k], y[0][k]) for k in ("traffic", "v2x", "dt"))
    c = _rollout(env, 6, acts)
    assert any(x[1] != y[1] for x, y in zip(a[1:], c[1:]))


def test_dt_reward_and_termination(env):
    env.reset(seed=1)
    done, n, total_t = False, 0, 0.0
    while not done:
        obs, r, term, trunc, info = env.step(env.action_space.sample())
        n += 1
        total_t += info["dt"]
        done = term or trunc
        assert trunc or info["dt"] >= EC["delta_time"] - 1e-9     # last step may be cut by the horizon
        assert r <= 0.0
        assert r == pytest.approx(step_reward(info["t"], *info["terms"], RC))   # reward only via reward.py
        assert obs["dt"][0] == pytest.approx(info["dt"])
    assert trunc and total_t >= 300 - 1e-9 and n > 10


def test_switch_extends_step_by_yellow(env):
    env.reset(seed=2)
    dts = [env.step(1 if i % 2 == 0 else 0)[4]["dt"] for i in range(12)]   # flip every decision
    assert max(dts) > EC["delta_time"]                                    # min-green / yellow extension
