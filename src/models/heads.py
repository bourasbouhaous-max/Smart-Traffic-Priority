"""Identical actor and critic heads for every core."""
import torch.nn as nn

from src.models.encoders import layer_init


class ActorHead(nn.Module):
    def __init__(self, in_dim: int, action_n: int, hidden: int):
        super().__init__()
        self.net = nn.Sequential(layer_init(nn.Linear(in_dim, hidden)), nn.Tanh(),
                                 layer_init(nn.Linear(hidden, action_n), std=0.01))

    def forward(self, h):
        return self.net(h)                                   # phase logits


class CriticHead(nn.Module):
    def __init__(self, in_dim: int, hidden: int):
        super().__init__()
        self.net = nn.Sequential(layer_init(nn.Linear(in_dim, hidden)), nn.Tanh(),
                                 layer_init(nn.Linear(hidden, 1), std=1.0))

    def forward(self, h):
        return self.net(h).squeeze(-1)                       # value
