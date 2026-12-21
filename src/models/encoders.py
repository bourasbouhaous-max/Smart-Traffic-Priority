"""Stream encoders: each input stream has its own small MLP encoder."""
import math

import torch
import torch.nn as nn


def layer_init(layer: nn.Linear, std: float = math.sqrt(2), bias: float = 0.0) -> nn.Linear:
    nn.init.orthogonal_(layer.weight, std)
    nn.init.constant_(layer.bias, bias)
    return layer


class MLPEncoder(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, hidden: int):
        super().__init__()
        self.net = nn.Sequential(layer_init(nn.Linear(in_dim, hidden)), nn.Tanh(),
                                 layer_init(nn.Linear(hidden, out_dim)), nn.Tanh())

    def forward(self, x):
        return self.net(x)


class TrafficEncoder(MLPEncoder):
    """Per-lane detector features, phase one-hot, time-since-switch, time-of-day sin/cos, s(t)."""


class V2XEncoder(nn.Module):
    """Per-class V2X message features -> gated embedding.

    x: (B, C, D) with feature 0 = presence. The MLP is shared across classes (class one-hot appended),
    so classes (ambulance, bus) stay distinguishable. gate = sigmoid(W e) * presence, so a missing
    message contributes exactly zero. Output: (B, C * emb).
    """

    def __init__(self, feat_dim: int, n_classes: int, emb: int, hidden: int):
        super().__init__()
        self.n_classes, self.emb = n_classes, emb
        self.enc = MLPEncoder(feat_dim + n_classes, emb, hidden)
        self.gate = layer_init(nn.Linear(emb, emb), std=1.0)
        self.register_buffer("class_onehot", torch.eye(n_classes))

    @property
    def out_dim(self) -> int:
        return self.n_classes * self.emb

    def forward(self, x):
        b = x.shape[0]
        e = self.enc(torch.cat([x, self.class_onehot.expand(b, -1, -1)], dim=-1))     # (B, C, E)
        g = torch.sigmoid(self.gate(e)) * x[..., 0:1]                                  # presence gate
        return (g * e).reshape(b, self.out_dim)
