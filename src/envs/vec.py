"""Minimal subprocess vector env (libsumo = one simulation per process). Auto-resets on episode end.

Every worker draws episode seeds from its own disjoint range, so training never reuses evaluation seeds.
step() returns (obs_dict_of_arrays, reward, done, infos); on done the returned obs is the NEW episode's first
obs and infos[i] carries ep_return / ep_len of the finished episode.
"""
import multiprocessing as mp

import numpy as np


def _worker(conn, env_cfg, reward_cfg, episode_s, seed0):
    from src.envs.single_intersection import SingleIntersectionEnv
    env, ep = SingleIntersectionEnv(env_cfg, reward_cfg, episode_s=episode_s), 0
    try:
        while True:
            cmd, arg = conn.recv()
            if cmd == "reset":
                obs, _ = env.reset(seed=seed0 + ep)
                ep += 1
                conn.send(obs)
            elif cmd == "step":
                obs, r, term, trunc, info = env.step(arg)
                done, out = term or trunc, {}
                if done:
                    out = {"ep_return": info["ep_return"], "ep_len": info["ep_len"]}
                    obs, _ = env.reset(seed=seed0 + ep)
                    ep += 1
                conn.send((obs, r, done, out))
            else:
                break
    finally:
        env.close()
        conn.close()


def _stack(obs_list):
    return {k: np.stack([o[k] for o in obs_list]) for k in obs_list[0]}


class SubprocVec:
    def __init__(self, env_cfg, reward_cfg, episode_s, n_envs, seed_base):
        ctx = mp.get_context("spawn")
        self.pipes, self.procs = [], []
        for i in range(n_envs):
            parent, child = ctx.Pipe()
            pr = ctx.Process(target=_worker, args=(child, env_cfg, reward_cfg, episode_s, seed_base + i * 10_000),
                             daemon=True)
            pr.start()
            self.pipes.append(parent)
            self.procs.append(pr)

    def reset(self):
        for p in self.pipes:
            p.send(("reset", None))
        return _stack([p.recv() for p in self.pipes])

    def step(self, actions):
        for p, a in zip(self.pipes, actions):
            p.send(("step", int(a)))
        res = [p.recv() for p in self.pipes]
        obs = _stack([r[0] for r in res])
        return obs, np.array([r[1] for r in res], np.float32), np.array([r[2] for r in res], np.float32), [r[3] for r in res]

    def close(self):
        for p in self.pipes:
            try:
                p.send(("close", None))
            except (BrokenPipeError, OSError):
                pass
        for pr in self.procs:
            pr.join(timeout=10)
