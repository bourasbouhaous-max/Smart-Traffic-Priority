"""Gymnasium env for scenarios/single (libsumo: one simulation per process).

Action: Discrete(n_phases) = desired green phase. The SignalSequencer enforces min green and yellow.
One step = at least delta_time sim seconds; it is extended until the signal is green again on the
desired phase, so the real decision interval dt = delta_time + yellow/min-green extension (info["dt"],
obs["dt"]). Observation (Dict): traffic (40,), v2x (2, 6), dt (1,). Information about ambulances and
buses comes only from the V2X channel (or ground truth when v2x.enabled is false).
Reward (src/envs/reward.py): r = -(alpha*W + beta_amb*D_amb + beta_bus(t)*D_bus + lambda*switches), with
W, D_amb, D_bus = mean number of stopped general vehicles / ambulances / buses (bus-stop dwell excluded)
over the step. Reward is shaping only; published numbers come from tripinfo.
"""
import gymnasium as gym
import libsumo
import numpy as np
from gymnasium import spaces

from src.baselines.base import AmbObs, SignalSequencer, State, VehObs
from src.baselines.runner import apply, build_topology, ensure_single
from src.envs.features import OBS_DIMS, N_CLASSES, TRAFFIC_DIM, V2X_DIM, featurize
from src.envs.injection import Injector, load_route_ids, plan_injections
from src.envs.reward import step_reward
from src.envs.v2x import Truth, V2XChannel
from src.utils.seeding import sumo_seed_args


class SingleIntersectionEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, env_cfg: dict, reward_cfg: dict, episode_s: float = None, tripinfo_path=None):
        self.cfg, self.rc, self.tripinfo_path = env_cfg, reward_cfg, tripinfo_path
        self.t0 = float(env_cfg["begin_time"])
        self.t1 = float(env_cfg["end_time"] if episode_s is None else self.t0 + episode_s)
        self.delta_time = float(env_cfg["delta_time"])
        self.dt_step = float(env_cfg["step_length"])
        cc = env_cfg["controllers"]
        self.amb_p, self.bus_p = cc["emergency_preemption"]["emergency_prefix"], cc["school_bus_prefix"]
        self.sc = ensure_single()
        self.route_ids = load_route_ids(self.sc / "single.rou.xml")
        self.action_space = spaces.Discrete(2)
        self.observation_space = spaces.Dict({
            "traffic": spaces.Box(-np.inf, np.inf, (TRAFFIC_DIM,), np.float32),
            "v2x": spaces.Box(-np.inf, np.inf, (N_CLASSES, V2X_DIM), np.float32),
            "dt": spaces.Box(0.0, np.inf, (1,), np.float32)})
        self._running, self.topo = False, None

    # ------------------------------------------------------------------ helpers
    def _close(self):
        if self._running:
            libsumo.close()
            self._running = False

    def _truths(self):
        ids = [v for v in libsumo.vehicle.getIDList() if v in self._special_ids]
        out = []
        for v in ids:
            road = libsumo.vehicle.getRoadID(v)
            typ = libsumo.vehicle.getTypeID(v)
            if road in self.topo.approach_length:
                out.append(Truth(v, typ, road, libsumo.vehicle.getLaneIndex(v),
                                 self.topo.approach_length[road] - libsumo.vehicle.getLanePosition(v),
                                 libsumo.vehicle.getSpeed(v)))
            elif road.startswith(":"):
                out.append(Truth(v, typ, None, 0, 0.0, libsumo.vehicle.getSpeed(v)))
        return out

    def _info_obs(self, t):
        """Special-vehicle observations: V2X channel (last received msgs) or ground-truth oracle."""
        if self.channel:
            self.channel.transmit(t, self._last_truths)
            m = [(x.id, x.type, x.approach, x.dist, x.speed, x.lane, x.msg_age_s) for x in self.channel.observe(t)]
        else:
            m = [(x.id, x.type, x.approach, x.dist, x.speed, x.lane, 0.0) for x in self._last_truths]
        mk = lambda p: [AmbObs(i, a, d, sp, ln, ag) for i, ty, a, d, sp, ln, ag in m if ty.startswith(p)]
        return mk(self.amb_p), mk(self.bus_p)

    def _state(self, t) -> State:
        veh = {e: [] for e in self.topo.approach_length}
        for e, length in self.topo.approach_length.items():
            for v in libsumo.edge.getLastStepVehicleIDs(e):
                if v not in self._special_ids:
                    veh[e].append(VehObs(v, "car", length - libsumo.vehicle.getLanePosition(v),
                                         libsumo.vehicle.getSpeed(v)))
        queues = {l: libsumo.lane.getLastStepHaltingNumber(l) for l in self._lanes}
        amb, bus = self._info_obs_cached
        return State(t, self.seq.phase, self.seq.time_in_phase, queues, veh, amb, bus)

    def _obs(self, dt):
        t = libsumo.simulation.getTime()
        tr, vx = featurize(self._state(t), self.topo, self.cfg, self.rc)
        return {"traffic": tr, "v2x": vx, "dt": np.array([dt], dtype=np.float32)}

    # ------------------------------------------------------------------ gym API
    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        seed = 0 if seed is None else int(seed)
        self._close()
        self.plan = plan_injections(seed, self.route_ids, self.rc, self.cfg, self.t0, self.t1)
        self._special_ids = {e["id"] for e in self.plan}
        args = ["sumo", "-c", str(self.sc / "run.sumocfg"), "--begin", str(self.t0), "--end", str(self.t1 + 1),
                "--time-to-teleport", str(self.cfg["time_to_teleport"]), "--scale", str(self.cfg["demand_scale"]),
                "--no-step-log", "true", "--no-warnings", "true", *sumo_seed_args(seed)]
        if self.tripinfo_path:
            args += ["--tripinfo-output", str(self.tripinfo_path)]
        libsumo.start(args)
        self._running = True
        self.topo = build_topology() if self.topo is None else self.topo
        self._lanes = sorted({l for p in self.topo.phases for m in p.movements for l in m})
        cc = self.cfg["controllers"]
        self.seq = SignalSequencer(cc["min_green_s"], self.cfg["yellow_time"])
        self.channel = V2XChannel(self.cfg["v2x"], seed) if self.cfg["v2x"]["enabled"] else None
        self.inj = Injector(self.plan, libsumo)
        apply(self.topo, ("green", 0))
        self._last_cmd, self._last_truths = ("green", 0), []
        self._info_obs_cached = self._info_obs(self.t0)
        self.ep_return, self.ep_len = 0.0, 0
        return self._obs(self.delta_time), {"plan": self.plan}

    def step(self, action):
        desired = int(action)
        topo, seq = self.topo, self.seq
        elapsed, sw0 = 0.0, seq.switches
        w = damb = dbus = 0.0
        truncated = False
        edges = list(topo.approach_length)
        max_extra = self.cfg["controllers"]["max_green_s"] + 2 * self.cfg["yellow_time"]
        while True:
            self.inj.step(libsumo.simulation.getTime())
            cmd = seq.update(desired)
            if cmd != self._last_cmd:
                apply(topo, cmd)
                self._last_cmd = cmd
            libsumo.simulation.step()
            t = libsumo.simulation.getTime()
            elapsed += self.dt_step
            self._last_truths = self._truths()
            self._info_obs_cached = self._info_obs(t)
            halting = sum(libsumo.edge.getLastStepHaltingNumber(e) for e in edges)
            sp_halt = 0
            for x in self._last_truths:
                if x.speed < 0.1:
                    if x.approach is not None:
                        sp_halt += 1
                    if x.type.startswith(self.amb_p):
                        damb += 1
                    elif not libsumo.vehicle.isAtBusStop(x.id):        # scheduled dwell is excluded
                        dbus += 1
            w += max(halting - sp_halt, 0)
            if t >= self.t1:
                truncated = True
                break
            if elapsed >= self.delta_time and not seq.in_yellow and seq.phase == desired:
                break
            if elapsed > self.delta_time + max_extra:
                break
        n_sw = seq.switches - sw0
        terms = (w / elapsed, damb / elapsed, dbus / elapsed, n_sw)
        r = step_reward(t, *terms, self.rc)
        self.ep_return += r
        self.ep_len += 1
        obs = self._obs(elapsed)
        info = {"dt": elapsed, "t": t, "terms": terms, "ep_return": self.ep_return, "ep_len": self.ep_len}
        return obs, float(r), False, truncated, info

    def close(self):
        self._close()
