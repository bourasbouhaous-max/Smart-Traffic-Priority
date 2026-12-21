"""State -> model inputs. traffic: 40 floats, v2x: (2 classes, 6 floats). No SUMO imports.

traffic (40): in-lane queues 8 | out-lane queues 8 | per approach: car count 4, mean speed 4,
nearest-car distance 4 | phase one-hot 2 | time in phase 1 | time-of-day sin, cos 2 | s(t) 1 |
per-approach halting 4 | total in-queue 1 | total out-queue 1.
v2x per class [ambulance, bus] (6): presence, distance, speed, serving-phase one-hot (2), msg_age.
The 2-dim one-hot says which phase serves the vehicle's approach (inside the junction: current phase),
because the phase is what the policy must act on; lane index within the approach is not included.
"""
import math

import numpy as np

from src.baselines.base import State, Topology
from src.envs.reward import s_of_t

TRAFFIC_DIM, V2X_DIM, N_CLASSES = 40, 6, 2
OBS_DIMS = {"traffic": TRAFFIC_DIM, "v2x": V2X_DIM, "n_classes": N_CLASSES}


def _lanes(topo: Topology):
    return (sorted({m[0] for p in topo.phases for m in p.movements}),
            sorted({m[1] for p in topo.phases for m in p.movements}))


def _special(obs, topo, cur_phase, fc):
    out = np.zeros(V2X_DIM, dtype=np.float32)
    if not obs:
        return out
    o = min(obs, key=lambda a: a.dist)
    ph = cur_phase if o.approach is None else topo.phase_for_approach(o.approach)
    out[0], out[1] = 1.0, min(o.dist / fc["v2x_dist_norm"], 1.5)
    out[2], out[3 + ph], out[5] = o.speed / fc["v2x_speed_norm"], 1.0, o.msg_age_s / fc["v2x_age_norm_s"]
    return out


def featurize(s: State, topo: Topology, env_cfg: dict, reward_cfg: dict):
    fc, max_green = env_cfg["features"], env_cfg["controllers"]["max_green_s"]
    in_l, out_l = _lanes(topo)
    q = lambda l: s.queues.get(l, 0) / fc["queue_norm"]
    f = [q(l) for l in in_l] + [q(l) for l in out_l]
    apps = sorted(topo.approach_length)
    rng = fc["detector_range_m"]
    cnt, spd, near = [], [], []
    for a in apps:
        cars = [v for v in s.vehicles.get(a, []) if v.dist <= rng]
        cnt.append(len(cars) / fc["count_norm"])
        spd.append(sum(v.speed for v in cars) / len(cars) / fc["speed_norm"] if cars else 0.0)
        near.append(min(v.dist for v in cars) / rng if cars else 1.0)
    f += cnt + spd + near
    f += [1.0 if i == s.phase else 0.0 for i in range(len(topo.phases))]
    f += [min(s.time_in_phase / max_green, 2.0)]
    ang = 2 * math.pi * (s.t % 86400.0) / 86400.0
    f += [math.sin(ang), math.cos(ang), s_of_t(s.t, reward_cfg)]
    f += [sum(q(l) for l in in_l if l.rsplit("_", 1)[0] == a) for a in apps]
    f += [sum(q(l) for l in in_l) / 4.0, sum(q(l) for l in out_l) / 4.0]
    traffic = np.asarray(f, dtype=np.float32)
    v2x = np.stack([_special(s.ambulances, topo, s.phase, fc), _special(s.buses, topo, s.phase, fc)])
    return traffic, v2x
