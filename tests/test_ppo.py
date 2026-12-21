import torch

from src.algos.ppo_recurrent import compute_gae


def test_gae_respects_episode_boundaries():
    T, N = 4, 1
    r = torch.ones(T, N)
    v = torch.zeros(T, N)
    dones = torch.tensor([[0.0], [0.0], [1.0], [0.0]])     # obs[2] starts a new episode -> step 1 was terminal
    adv, ret = compute_gae(r, v, dones, next_value=torch.zeros(N), next_done=torch.zeros(N), gamma=1.0, lam=1.0)
    assert adv[:, 0].tolist() == [2.0, 1.0, 2.0, 1.0]       # no reward leaks across the boundary
    assert torch.equal(ret, adv + v)


def test_gae_bootstrap_and_terminal_at_end():
    r, v = torch.ones(2, 1), torch.zeros(2, 1)
    adv, _ = compute_gae(r, v, torch.zeros(2, 1), torch.tensor([10.0]), torch.zeros(1), 1.0, 1.0)
    assert adv[:, 0].tolist() == [12.0, 11.0]
    adv, _ = compute_gae(r, v, torch.zeros(2, 1), torch.tensor([10.0]), torch.ones(1), 1.0, 1.0)
    assert adv[:, 0].tolist() == [2.0, 1.0]                  # episode ended at the segment end: no bootstrap
