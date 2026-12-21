"""Recurrent PPO, CleanRL style, one readable file. Uses the two-stream policy from src/models.

Rollout buffers hold the two observation streams (traffic, v2x) plus dt. dones[t] = 1 means obs[t] is the first
obs of a new episode, so the hidden state is reset before it (per episode). With reset_state_per_segment the
hidden state is also reset at the start of every rollout segment (CLAUDE.md rule); the initial state of each
segment is stored and used again in the update. Updates replay whole segments (time order kept), minibatched
over environments.
"""
import time

import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Categorical

from src.models import make_policy


def compute_gae(rewards, values, dones, next_value, next_done, gamma, lam):
    """rewards/values/dones: (T,N). dones[t]=1 if obs[t] starts a new episode. Returns (advantages, returns)."""
    T = rewards.shape[0]
    adv = torch.zeros_like(rewards)
    last = torch.zeros_like(next_value)
    for t in reversed(range(T)):
        nonterminal = 1.0 - (next_done if t == T - 1 else dones[t + 1])
        nv = next_value if t == T - 1 else values[t + 1]
        delta = rewards[t] + gamma * nv * nonterminal - values[t]
        last = delta + gamma * lam * nonterminal * last
        adv[t] = last
    return adv, adv + values


def _t(x):
    return torch.as_tensor(x, dtype=torch.float32)


def train(cfg, envs, obs_dims, logger, writer, log, seed):
    """Returns (policy, per-update records). `envs` is a SubprocVec; `logger` a CSVLogger."""
    p, m = cfg["ppo"], cfg["model"]
    N, T = p["num_envs"], p["num_steps"]
    policy = make_policy(m["core"], obs_dims, 2, m["hidden"], m.get("enc_dim", 32), m.get("head_hidden", 64),
                         m.get("dt_ref_s", 5.0))
    opt = torch.optim.Adam(policy.parameters(), lr=p["lr"], eps=1e-5)
    n_updates = p["total_timesteps"] // (N * T)
    log(f"core={m['core']} params={policy.param_counts()} updates={n_updates} batch={N * T}")

    tr_b = torch.zeros(T, N, obs_dims["traffic"])
    vx_b = torch.zeros(T, N, obs_dims["n_classes"], obs_dims["v2x"])
    dt_b, done_b = torch.zeros(T, N), torch.zeros(T, N)
    act_b, logp_b, rew_b, val_b = (torch.zeros(T, N) for _ in range(4))

    obs = envs.reset()
    next_done, state = torch.ones(N), policy.initial_state(N)
    ep_ret = np.zeros(N)
    records, gstep, t_start = [], 0, time.time()

    for update in range(1, n_updates + 1):
        if p["anneal_lr"]:
            opt.param_groups[0]["lr"] = p["lr"] * (1.0 - (update - 1) / n_updates)
        if p.get("reset_state_per_segment", True):
            state = policy.initial_state(N)
        init_state = tuple(s.clone() for s in state)
        finished, step_rewards = [], []

        for t in range(T):
            gstep += N
            tr_b[t], vx_b[t], dt_b[t], done_b[t] = _t(obs["traffic"]), _t(obs["v2x"]), _t(obs["dt"][:, 0]), next_done
            with torch.no_grad():
                lg, v, state = policy(tr_b[t:t + 1], vx_b[t:t + 1], dt_b[t:t + 1], done_b[t:t + 1], state)
                dist = Categorical(logits=lg[0])
                a = dist.sample()
            act_b[t], logp_b[t], val_b[t] = a, dist.log_prob(a), v[0]
            obs, r, done, infos = envs.step(a.numpy())
            rew_b[t] = _t(r) * p["reward_scale"]
            next_done = _t(done)
            step_rewards.append(float(np.mean(r)))
            for i, inf in enumerate(infos):
                if inf:
                    finished.append(inf["ep_return"])

        with torch.no_grad():                                  # bootstrap value of the state after the segment
            _, nv, _ = policy(_t(obs["traffic"])[None], _t(obs["v2x"])[None], _t(obs["dt"][:, 0])[None],
                              next_done[None], state)
        adv, ret = compute_gae(rew_b, val_b, done_b, nv[0], next_done, p["gamma"], p["gae_lambda"])

        envs_per_mb = N // p["num_minibatches"]
        clipfracs, kls = [], []
        for _ in range(p["update_epochs"]):
            perm = np.random.permutation(N)
            for s in range(0, N, envs_per_mb):
                ix = perm[s:s + envs_per_mb]
                lg, v, _ = policy(tr_b[:, ix], vx_b[:, ix], dt_b[:, ix], done_b[:, ix],
                                  tuple(x[ix] for x in init_state))
                dist = Categorical(logits=lg)
                newlogp, ent = dist.log_prob(act_b[:, ix]), dist.entropy().mean()
                logratio = newlogp - logp_b[:, ix]
                ratio = logratio.exp()
                with torch.no_grad():
                    kls.append(((ratio - 1) - logratio).mean().item())
                    clipfracs.append(((ratio - 1.0).abs() > p["clip_coef"]).float().mean().item())
                a_mb = adv[:, ix]
                if p["norm_adv"]:
                    a_mb = (a_mb - a_mb.mean()) / (a_mb.std() + 1e-8)
                pg = torch.max(-a_mb * ratio, -a_mb * ratio.clamp(1 - p["clip_coef"], 1 + p["clip_coef"])).mean()
                vl = 0.5 * ((v - ret[:, ix]) ** 2).mean()
                loss = pg - p["ent_coef"] * ent + p["vf_coef"] * vl
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(policy.parameters(), p["max_grad_norm"])
                opt.step()

        rec = {"update": update, "global_step": gstep,
               "mean_ep_return": float(np.mean(finished)) if finished else float("nan"),
               "n_episodes": len(finished), "mean_step_reward": float(np.mean(step_rewards)),
               "pg_loss": pg.item(), "v_loss": vl.item(), "entropy": ent.item(), "approx_kl": float(np.mean(kls)),
               "clipfrac": float(np.mean(clipfracs)), "lr": opt.param_groups[0]["lr"],
               "sps": gstep / (time.time() - t_start)}
        records.append(rec)
        logger.write(rec)
        for k, v in rec.items():
            if k not in ("update", "global_step") and v == v:
                writer.add_scalar(k, v, gstep)
        if update % 10 == 0 or update == n_updates:
            log(f"update {update}/{n_updates} step={gstep} ep_ret={rec['mean_ep_return']:.1f} "
                f"step_r={rec['mean_step_reward']:.2f} ent={rec['entropy']:.3f} sps={rec['sps']:.0f}")
    return policy, records
