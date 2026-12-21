"""Trained policy as a Controller (same interface as the baselines), for scripts/evaluate.py.

Reproduces the env's decision protocol: a new decision every delta_time seconds, only once the signal is
green on the previously desired phase; dt = real seconds since the last decision. Greedy (argmax) actions.
"""
import torch

from src.baselines.base import Controller, State
from src.envs.features import featurize
from src.models import make_policy


class LearnedController(Controller):
    name = "learned"

    def __init__(self, topo, cfg, env_cfg, reward_cfg, ckpt_path, greedy=True):
        super().__init__(topo, cfg)
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        m = ck["model"]
        self.policy = make_policy(m["core"], ck["obs_dims"], 2, m["hidden"], m.get("enc_dim", 32),
                                  m.get("head_hidden", 64), m.get("dt_ref_s", 5.0))
        self.policy.load_state_dict(ck["state_dict"])
        self.policy.eval()
        self.env_cfg, self.rc, self.greedy = env_cfg, reward_cfg, greedy
        self.delta = float(env_cfg["delta_time"])
        self.reset()

    def reset(self) -> None:
        self.state, self.t_last, self.last = self.policy.initial_state(1), None, 0

    @torch.no_grad()
    def decide(self, s: State) -> int:
        if self.t_last is not None and not (s.t - self.t_last >= self.delta and s.phase == self.last):
            return self.last
        dt = self.delta if self.t_last is None else s.t - self.t_last
        tr, vx = featurize(s, self.topo, self.env_cfg, self.rc)
        lg, _, self.state = self.policy.step(torch.from_numpy(tr)[None], torch.from_numpy(vx)[None],
                                             torch.tensor([dt], dtype=torch.float32), self.state)
        self.last = int(lg.argmax(-1)) if self.greedy else int(torch.distributions.Categorical(logits=lg).sample())
        self.t_last = s.t
        return self.last
