"""libsumo adapter: topology, observation, signal application, one episode."""
import importlib.util
from pathlib import Path

import libsumo
import yaml

from src.baselines import make_controller
from src.baselines.base import AmbObs, PhaseInfo, SignalSequencer, State, Topology, VehObs
from src.envs.v2x import Truth, V2XChannel
from src.envs.injection import Injector, load_route_ids, plan_injections
from src.envs.reward import load_reward_config
from src.utils.paths import config_dir, project_root
from src.utils.seeding import seed_all, sumo_seed_args

HOLD_S = 1e6


def ensure_single() -> Path:
    spec = importlib.util.spec_from_file_location("build_single", project_root() / "scripts" / "build_single.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m.build()


def build_topology() -> Topology:
    tls = libsumo.trafficlight.getIDList()[0]
    prog = libsumo.trafficlight.getAllProgramLogics(tls)[0]
    links = libsumo.trafficlight.getControlledLinks(tls)
    phases, lengths = [], {}
    for pi, ph in enumerate(prog.phases):
        if not any(c in "Gg" for c in ph.state):
            continue
        nxt = prog.phases[(pi + 1) % len(prog.phases)].state
        assert "y" in nxt and not any(c in "Gg" for c in nxt), "green must be followed by a yellow phase"
        mov = [(l[0], l[1]) for i, c in enumerate(ph.state) if c in "Gg" for l in links[i]]
        apps = {m[0].rsplit("_", 1)[0] for m in mov}
        phases.append(PhaseInfo(len(phases), pi, (pi + 1) % len(prog.phases), mov, apps))
    for l in links:
        for g in l:
            e = g[0].rsplit("_", 1)[0]
            lengths[e] = libsumo.lane.getLength(f"{e}_0")
    return Topology(tls, phases, lengths)


def observe(topo, seq, t, prefixes, lanes):
    """General traffic from detectors (ground truth); special vehicles returned separately as Truth."""
    veh, special = {e: [] for e in topo.approach_length}, []
    for vid in libsumo.vehicle.getIDList():
        road = libsumo.vehicle.getRoadID(vid)
        typ = libsumo.vehicle.getTypeID(vid)
        is_special = typ.startswith(prefixes)
        if road in topo.approach_length:
            dist = topo.approach_length[road] - libsumo.vehicle.getLanePosition(vid)
            speed = libsumo.vehicle.getSpeed(vid)
            if is_special:
                special.append(Truth(vid, typ, road, libsumo.vehicle.getLaneIndex(vid), dist, speed))
            else:
                veh[road].append(VehObs(vid, typ, dist, speed))
        elif road.startswith(":") and is_special:
            special.append(Truth(vid, typ, None, 0, 0.0, libsumo.vehicle.getSpeed(vid)))
    queues = {l: libsumo.lane.getLastStepHaltingNumber(l) for l in lanes}
    return State(t, seq.phase, seq.time_in_phase, queues, veh), special


def apply(topo, cmd):
    if cmd[0] == "green":
        idx = topo.phases[cmd[1]].program_idx
    else:
        idx = topo.phases[cmd[1]].yellow_idx
    libsumo.trafficlight.setPhase(topo.tls, idx)
    libsumo.trafficlight.setPhaseDuration(topo.tls, HOLD_S)


def run_episode(name, seed, out_dir, begin=None, end=None, env=None, controller_factory=None):
    """One episode of controller `name`; returns (plan, n_switches, info). Writes out_dir/tripinfo.xml."""
    env = env or yaml.safe_load((config_dir() / "env.yaml").read_text())
    rc = load_reward_config()
    sc = ensure_single()
    t0 = env["begin_time"] if begin is None else begin
    t1 = env["end_time"] if end is None else end
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    seed_all(seed)
    plan = plan_injections(seed, load_route_ids(sc / "single.rou.xml"), rc, env, t0, t1)
    libsumo.start(["sumo", "-c", str(sc / "run.sumocfg"), "--begin", str(t0), "--end", str(t1 + 1),
                   "--time-to-teleport", str(env["time_to_teleport"]), "--scale", str(env["demand_scale"]),
                   "--tripinfo-output", str(out_dir / "tripinfo.xml"),
                   "--no-step-log", "true", "--no-warnings", "true", *sumo_seed_args(seed)])
    try:
        topo = build_topology()
        cc = env["controllers"]
        ctrl = controller_factory(topo, cc) if controller_factory else make_controller(name, topo, cc)
        ctrl.reset()
        seq = SignalSequencer(cc["min_green_s"], env["yellow_time"])
        amb_p, bus_p = cc["emergency_preemption"]["emergency_prefix"], cc["school_bus_prefix"]
        channel = V2XChannel(env["v2x"], seed) if env["v2x"]["enabled"] else None
        lanes = sorted({l for p in topo.phases for m in p.movements for l in m})
        inj = Injector(plan, libsumo)
        apply(topo, ("green", 0))
        last = ("green", 0)
        while libsumo.simulation.getTime() < t1:
            t = libsumo.simulation.getTime()
            inj.step(t)
            state, special = observe(topo, seq, t, (amb_p, bus_p), lanes)
            if channel:   # information only via the last received V2I message (+ its age)
                channel.transmit(t, special)
                obs = [(m.id, m.type, m.approach, m.dist, m.speed, m.lane, m.msg_age_s) for m in channel.observe(t)]
            else:         # oracle: ground truth, zero age
                obs = [(v.id, v.type, v.approach, v.dist, v.speed, v.lane, 0.0) for v in special]
            state.ambulances = [AmbObs(i, a, d, sp, ln, ag) for i, ty, a, d, sp, ln, ag in obs if ty.startswith(amb_p)]
            state.buses = [AmbObs(i, a, d, sp, ln, ag) for i, ty, a, d, sp, ln, ag in obs if ty.startswith(bus_p)]
            desired = seq.phase
            if not seq.in_yellow:
                desired = ctrl.decide(state)
            cmd = seq.update(desired)
            if cmd != last:
                apply(topo, cmd)
                last = cmd
            libsumo.simulation.step()
    finally:
        libsumo.close()
    info = {"v2x_sent": channel.sent if channel else 0, "v2x_received": channel.received if channel else 0}
    return plan, seq.switches, info
