"""Headless replay of scenarios/single -> thesis/figures/phase1_replay.gif (libsumo + matplotlib only).

Same injection and fixed-time signals as smoke_test. Usage: python scripts/replay_single.py [--seed 0]
"""
import argparse
import importlib.util
import sys
from pathlib import Path

import libsumo
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.animation import FuncAnimation, PillowWriter  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402
import yaml  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.envs.injection import Injector, load_route_ids, plan_injections  # noqa: E402
from src.envs.reward import load_reward_config, parse_windows  # noqa: E402
from src.utils.paths import config_dir, project_root  # noqa: E402
from src.utils.seeding import seed_all, sumo_seed_args  # noqa: E402

REPLAY_S, FPS = 300, 10
COLORS = {"amb": "red", "bus": "gold", "car": "lightgrey"}
SIG = {"G": "limegreen", "g": "limegreen", "y": "orange", "r": "red", "u": "orange", "o": "grey", "O": "grey"}


def _kind(type_id):
    return "amb" if type_id.startswith("amb") else "bus" if type_id.startswith("schoolbus") else "car"


def record(seed):
    env, rc = yaml.safe_load((config_dir() / "env.yaml").read_text()), load_reward_config()
    spec = importlib.util.spec_from_file_location("build_single", ROOT / "scripts" / "build_single.py")
    bs = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bs)
    sc = bs.build()
    seed_all(seed)
    steps = env["smoke"]["steps"]
    t0 = parse_windows(rc)[0][0] - env["smoke"]["lead_in_s"]
    t1 = t0 + steps * env["step_length"]
    plan = plan_injections(seed, load_route_ids(sc / "single.rou.xml"), rc, env, t0, t1)
    libsumo.start(["sumo", "-c", str(sc / "run.sumocfg"), "--begin", str(t0), "--end", str(t1 + 1),
                   "--time-to-teleport", str(env["time_to_teleport"]), "--no-step-log", "true",
                   "--no-warnings", "true", *sumo_seed_args(seed)])
    inj, frames = Injector(plan, libsumo), []
    try:
        edges = [e for e in libsumo.edge.getIDList() if not e.startswith(":")]
        shapes = {e: libsumo.lane.getShape(f"{e}_0") for e in edges}
        tls = libsumo.trafficlight.getIDList()[0]
        link_edge = [sorted({l[0].rsplit("_", 1)[0] for l in grp}) for grp in libsumo.trafficlight.getControlledLinks(tls)]
        junction = libsumo.junction.getPosition(tls)
        for _ in range(steps):
            t = libsumo.simulation.getTime()
            inj.step(t)
            libsumo.simulation.step()
            state = libsumo.trafficlight.getRedYellowGreenState(tls)
            appr = {}
            for i, ch in enumerate(state):
                for e in link_edge[i]:
                    prev = appr.get(e, "r")
                    appr[e] = ch if ch in "Gg" or prev not in "Gg" and ch == "y" else prev
            veh = [(v, *libsumo.vehicle.getPosition(v), _kind(libsumo.vehicle.getTypeID(v)))
                   for v in libsumo.vehicle.getIDList()]
            frames.append({"t": libsumo.simulation.getTime(), "veh": veh, "sig": appr})
    finally:
        libsumo.close()
    return plan, frames, shapes, junction


def main(seed=0):
    plan, frames, shapes, junction = record(seed)
    start = min(e["depart"] for e in plan) - 15
    sel = [f for f in frames if start <= f["t"] < start + REPLAY_S]

    def span(kind):
        ts = [f["t"] for f in sel if any(k == kind for *_, k in f["veh"])]
        return (min(ts), max(ts)) if ts else None

    fig, ax = plt.subplots(figsize=(6, 6), dpi=70)
    xs = [x for s in shapes.values() for x, _ in s]
    ys = [y for s in shapes.values() for _, y in s]
    pad = 25

    def draw(i):
        f = sel[i]
        ax.clear()
        ax.set_xlim(min(xs) - pad, max(xs) + pad)
        ax.set_ylim(min(ys) - pad, max(ys) + pad)
        ax.set_aspect("equal")
        ax.axis("off")
        for s in shapes.values():
            ax.plot(*zip(*s), color="#444444", lw=9, solid_capstyle="butt", zorder=1)
        for e, ch in f["sig"].items():  # square at the stop-line end of each incoming approach
            if e in shapes and shapes[e][-1] is not None and _is_incoming(e, shapes, junction):
                x, y = shapes[e][-1]
                ax.add_patch(Rectangle((x - 6, y - 6), 12, 12, color=SIG.get(ch, "grey"), zorder=3))
        for kind, size in (("car", 18), ("bus", 70), ("amb", 70)):
            pts = [(x, y) for _, x, y, k in f["veh"] if k == kind]
            if pts:
                ax.scatter(*zip(*pts), s=size, c=COLORS[kind], edgecolors="black", linewidths=0.4, zorder=4)
        ax.set_title(f"single intersection, fixed-time   t = {f['t']:.0f} s", fontsize=11)

    draw(0)
    out = project_root() / "thesis" / "figures" / "phase1_replay.gif"
    out.parent.mkdir(parents=True, exist_ok=True)
    FuncAnimation(fig, draw, frames=len(sel)).save(out, writer=PillowWriter(fps=FPS))
    print(f"frames={len(sel)}  sim_window=[{sel[0]['t']:.0f}, {sel[-1]['t']:.0f}]")
    print("ambulance visible:", span("amb"))
    bus = span("bus")
    dwell = next((e["dwell_s"] for e in plan if e["id"] == "bus_0"), 0)
    print(f"bus visible: {bus} (includes {dwell:.0f} s scheduled stop)")
    print("output:", out)


def _is_incoming(edge, shapes, junction):
    (x, y) = shapes[edge][-1]
    return abs(x - junction[0]) < 30 and abs(y - junction[1]) < 30


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    main(ap.parse_args().seed)
