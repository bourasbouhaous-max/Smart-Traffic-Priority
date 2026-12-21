import pytest
import torch

from src.models import CORES, make_policy

DIMS = {"traffic": 40, "v2x": 6, "n_classes": 2}
A, H, T, B = 2, 32, 6, 3


def _batch(seed=0, presence=1.0):
    g = torch.Generator().manual_seed(seed)
    traffic = torch.randn(T, B, DIMS["traffic"], generator=g)
    v2x = torch.randn(T, B, DIMS["n_classes"], DIMS["v2x"], generator=g)
    v2x[..., 0] = presence
    dt = 5.0 + 3.0 * torch.rand(T, B, generator=g)
    done = torch.zeros(T, B)
    return traffic, v2x, dt, done


def _policy(name, seed=0):
    torch.manual_seed(seed)
    return make_policy(name, DIMS, A, H)


@pytest.mark.parametrize("name", CORES)
def test_output_shapes(name):
    p = _policy(name)
    tr, v2x, dt, done = _batch()
    logits, values, state = p(tr, v2x, dt, done, p.initial_state(B))
    assert logits.shape == (T, B, A) and values.shape == (T, B)
    assert all(s.shape == (B, H) for s in state)
    lg, v, _ = p.step(tr[0], v2x[0], dt[0], p.initial_state(B))
    assert lg.shape == (B, A) and v.shape == (B,)


@pytest.mark.parametrize("name", CORES)
def test_hidden_state_reset_between_episodes(name):
    p = _policy(name).eval()
    tr, v2x, dt, done = _batch(1)
    k = 3
    done[k, 0] = 1.0                                   # env 0 starts a new episode at step k
    full, _, _ = p(tr, v2x, dt, done, p.initial_state(B))
    fresh, _, _ = p(tr[k:, :1], v2x[k:, :1], dt[k:, :1], torch.zeros(T - k, 1), p.initial_state(1))
    assert torch.allclose(full[k:, 0], fresh[:, 0], atol=1e-5)
    if name != "mlp":                                  # without reset the history would change the output
        nodone, _, _ = p(tr, v2x, dt, torch.zeros(T, B), p.initial_state(B))
        assert not torch.allclose(nodone[k:, 0], fresh[:, 0], atol=1e-5)


@pytest.mark.parametrize("name", ["cfc", "ltc"])
def test_dt_changes_liquid_output(name):
    p = _policy(name).eval()
    tr, v2x, dt, _ = _batch(2)
    s0 = tuple(torch.randn(B, H) * 0.5 for _ in p.initial_state(B))
    a = p.step(tr[0], v2x[0], torch.full((B,), 5.0), s0)
    b = p.step(tr[0], v2x[0], torch.full((B,), 12.0), s0)
    assert (a[0] - b[0]).abs().max() > 1e-6 and (a[2][0] - b[2][0]).abs().max() > 1e-6


def test_parameter_counts_within_20_percent():
    counts = {n: _policy(n).param_counts() for n in CORES}
    print("\n| core | total | core only | traffic enc | v2x enc | actor | critic |\n|---|---|---|---|---|---|---|")
    for n, c in counts.items():
        print(f"| {n} | {c['total']} | {c['core']} | {c['traffic_enc']} | {c['v2x_enc']} | {c['actor']} | {c['critic']} |")
    totals = [c["total"] for c in counts.values()]
    assert (max(totals) - min(totals)) / min(totals) <= 0.20
    assert len({(c["actor"], c["critic"]) for c in counts.values()}) == 1       # identical heads


@pytest.mark.parametrize("name", CORES)
def test_gradients_reach_every_module(name):
    p = _policy(name)
    tr, v2x, dt, done = _batch(3)
    logits, values, _ = p(tr, v2x, dt, done, p.initial_state(B))
    (logits.sum() + values.sum()).backward()
    for mod in ("traffic_enc", "v2x_enc", "core", "actor", "critic"):
        grads = [q.grad for q in getattr(p, mod).parameters() if q.requires_grad]
        assert all(g is not None for g in grads), (name, mod)
        assert any(g.abs().sum() > 0 for g in grads), (name, mod)


def test_absent_message_contributes_nothing():
    p = _policy("cfc").eval()
    tr, v2x, dt, done = _batch(4, presence=0.0)
    v2x_zero = torch.zeros_like(v2x)
    a = p(tr, v2x, dt, done, p.initial_state(B))[0]
    b = p(tr, v2x_zero, dt, done, p.initial_state(B))[0]
    assert torch.allclose(a, b, atol=1e-6)         # presence 0 -> gate closes, other features ignored
