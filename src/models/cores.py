"""Recurrent cores (mlp | lstm | cfc | ltc) behind one interface.

step(x, state, ts) -> (out, new_state); state is a tuple of (B, ...) tensors (empty for mlp).
ts is the elapsed time of the step, shape (B, 1), in units of the nominal decision interval.
Only cfc/ltc consume ts natively. (ncps' own CfC/LTC sequence wrappers squeeze ts to (B,), which
breaks for B > 1, so the cells are called directly with ts of shape (B, 1).)
"""
import torch
import torch.nn as nn
from ncps.torch import CfCCell, LTCCell
from ncps.wirings import FullyConnected

from src.models.encoders import layer_init

LIQUID = ("cfc", "ltc")


class MLPCore(nn.Module):
    uses_ts = False

    def __init__(self, in_dim, hidden, width):
        super().__init__()
        self.hidden = hidden
        self.net = nn.Sequential(layer_init(nn.Linear(in_dim, width)), nn.Tanh(),
                                 layer_init(nn.Linear(width, hidden)), nn.Tanh())

    def init_state(self, b, device=None):
        return ()

    def step(self, x, state, ts):
        return self.net(x), ()


class LSTMCore(nn.Module):
    uses_ts = False

    def __init__(self, in_dim, hidden):
        super().__init__()
        self.hidden = hidden
        self.cell = nn.LSTMCell(in_dim, hidden)

    def init_state(self, b, device=None):
        z = torch.zeros(b, self.hidden, device=device)
        return (z, z.clone())

    def step(self, x, state, ts):
        h, c = self.cell(x, state)
        return h, (h, c)


class CfCCore(nn.Module):
    uses_ts = True

    def __init__(self, in_dim, hidden, backbone_units):
        super().__init__()
        self.hidden = hidden
        self.cell = CfCCell(in_dim, hidden, backbone_units=backbone_units, backbone_layers=1)

    def init_state(self, b, device=None):
        return (torch.zeros(b, self.hidden, device=device),)

    def step(self, x, state, ts):
        out, h = self.cell(x, state[0], ts)
        return out, (h,)


class LTCCore(nn.Module):
    uses_ts = True

    def __init__(self, in_dim, hidden):
        super().__init__()
        self.hidden = hidden
        self.cell = LTCCell(FullyConnected(hidden), in_features=in_dim, implicit_param_constraints=True)

    def init_state(self, b, device=None):
        return (torch.zeros(b, self.hidden, device=device),)

    def step(self, x, state, ts):
        out, h = self.cell(x, state[0], ts)
        return out, (h,)


def reset_state(state, done):
    """CleanRL-style: zero the hidden state of environments whose episode (or segment) starts now."""
    mask = (1.0 - done).unsqueeze(-1)
    return tuple(s * mask for s in state)


def n_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters() if p.requires_grad)   # ncps LTC masks are frozen parameters
