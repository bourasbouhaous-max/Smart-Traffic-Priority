"""Two-stream late-fusion recurrent actor-critic. See docs/architecture.md."""
import torch
import torch.nn as nn

from src.models.cores import CfCCore, LIQUID, LSTMCore, LTCCore, MLPCore, n_params, reset_state
from src.models.encoders import TrafficEncoder, V2XEncoder
from src.models.heads import ActorHead, CriticHead

CORES = ("mlp", "lstm", "cfc", "ltc")


class Policy(nn.Module):
    def __init__(self, name, obs_dims, action_n, hidden, core, dt_as_feature, enc_dim, head_hidden, dt_ref_s):
        super().__init__()
        self.name, self.hidden, self.action_n = name, hidden, action_n
        self.dt_as_feature, self.dt_ref_s = dt_as_feature, dt_ref_s
        self.traffic_enc = TrafficEncoder(obs_dims["traffic"], enc_dim, 2 * enc_dim)
        self.v2x_enc = V2XEncoder(obs_dims["v2x"], obs_dims["n_classes"], enc_dim, 2 * enc_dim)
        self.core = core
        self.actor = ActorHead(hidden, action_n, head_hidden)
        self.critic = CriticHead(hidden, head_hidden)

    def initial_state(self, batch, device=None):
        return self.core.init_state(batch, device)

    def step(self, traffic, v2x, dt, state):
        """One decision. traffic (B,Dt), v2x (B,C,Dv), dt (B,) real seconds since the last decision."""
        ts = (dt / self.dt_ref_s).unsqueeze(-1)
        fused = torch.cat([self.traffic_enc(traffic), self.v2x_enc(v2x)], dim=-1)
        if self.dt_as_feature:
            fused = torch.cat([fused, ts], dim=-1)
        h, state = self.core.step(fused, state, ts)
        return self.actor(h), self.critic(h), state

    def forward(self, traffic, v2x, dt, done, state):
        """Sequence (T,B,...). done[t]=1 if a new episode/segment starts at t: hidden state is reset first."""
        logits, values = [], []
        for t in range(traffic.shape[0]):
            state = reset_state(state, done[t])
            lg, v, state = self.step(traffic[t], v2x[t], dt[t], state)
            logits.append(lg)
            values.append(v)
        return torch.stack(logits), torch.stack(values), state

    def param_counts(self) -> dict:
        return {"total": n_params(self), "traffic_enc": n_params(self.traffic_enc),
                "v2x_enc": n_params(self.v2x_enc), "core": n_params(self.core),
                "actor": n_params(self.actor), "critic": n_params(self.critic)}


def _build_core(name, in_dim, hidden, knob=None):
    return {"mlp": lambda: MLPCore(in_dim, hidden, knob), "lstm": lambda: LSTMCore(in_dim, hidden),
            "cfc": lambda: CfCCore(in_dim, hidden, knob), "ltc": lambda: LTCCore(in_dim, hidden)}[name]()


def _match_knob(name, in_dim, hidden, target):
    """Width of the mlp core / cfc backbone whose parameter count is closest to target."""
    best = min(range(4, 513, 2), key=lambda k: abs(n_params(_build_core(name, in_dim, hidden, k)) - target))
    return best


def make_policy(name, obs_dims, action_n, hidden, enc_dim=32, head_hidden=64, dt_ref_s=5.0):
    """Factory. obs_dims = {"traffic": Dt, "v2x": Dv (per class, feature 0 = presence), "n_classes": C}.

    Heads, encoders and recurrent state size (hidden) are identical for all cores. For fair parameter
    budgets the mlp core width and the cfc backbone width are chosen to match the LSTM core's size.
    mlp/lstm get dt as an extra scalar input feature; cfc/ltc consume it natively as elapsed time.
    """
    if name not in CORES:
        raise ValueError(f"unknown core {name}; choose from {CORES}")
    feat = enc_dim * (1 + obs_dims["n_classes"])
    dt_feat = name not in LIQUID
    in_dim = feat + int(dt_feat)
    target = n_params(LSTMCore(feat + 1, hidden))
    knob = _match_knob(name, in_dim, hidden, target) if name in ("mlp", "cfc") else None
    core = _build_core(name, in_dim, hidden, knob)
    return Policy(name, obs_dims, action_n, hidden, core, dt_feat, enc_dim, head_hidden, dt_ref_s)
