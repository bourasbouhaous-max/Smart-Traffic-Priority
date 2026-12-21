"""GUI viewer for scenarios/single (real traci + sumo-gui).

Run:  python scripts/view_single.py [--seed 0] [--nogui] [--delay-ms 100]
"""
import os

os.environ.pop("LIBSUMO_AS_TRACI", None)  # MUST precede `import traci`: we need the real GUI traci

import argparse  # noqa: E402
import importlib.util  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

import traci  # noqa: E402
import yaml  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.envs.injection import Injector, load_route_ids, plan_injections  # noqa: E402
from src.envs.reward import load_reward_config, parse_windows, s_of_t  # noqa: E402
from src.utils.paths import config_dir  # noqa: E402
from src.utils.seeding import sumo_seed_args  # noqa: E402

DURATION_S = 900


def _load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--nogui", action="store_true", help="headless check (no window)")
    ap.add_argument("--delay-ms", type=int, default=100)
    a = ap.parse_args()

    assert traci.__name__ == "traci" and "libsumo" not in str(traci.__file__), "need real traci"
    env, rc = yaml.safe_load((config_dir() / "env.yaml").read_text()), load_reward_config()
    sc = _load("build_single").build()
    t0 = parse_windows(rc)[0][0] - env["smoke"]["lead_in_s"]
    t1 = t0 + DURATION_S
    plan = plan_injections(a.seed, load_route_ids(sc / "single.rou.xml"), rc, env, t0, t1)

    print("WATCH:")
    for e in plan:
        who = "AMBULANCE (red/orange)" if e["id"].startswith("amb") else "SCHOOL BUS (yellow)"
        extra = f", stops {e['dwell_s']:.0f}s at {e['stop']} (right lane, exit edge)" if e.get("stop") else ""
        print(f"  {who} {e['id']} departs t={e['depart']} on {e['route']}{extra}")
    print("  Signals are FIXED-TIME: the ambulance gets NO preemption and waits at red like everyone.")
    print(f"  Bus window s(t) at start = {s_of_t(t0, rc):.2f}; window opens at t={parse_windows(rc)[0][0]:.0f}.")
    print(f"  Running {DURATION_S} simulated s.")
    sys.stdout.flush()

    cmd = ["sumo" if a.nogui else "sumo-gui", "-c", str(sc / "run.sumocfg"), "--begin", str(t0), "--end", str(t1),
           "--time-to-teleport", str(env["time_to_teleport"]), "--no-warnings", "true", "--no-step-log", "true",
           "--tripinfo-output", str(sc / "tripinfo_view.xml"), *sumo_seed_args(a.seed)]
    if not a.nogui:
        cmd += ["--start", "--delay", str(a.delay_ms), "--quit-on-end"]
    traci.start(cmd)
    inj, tracked = Injector(plan, traci), False
    try:
        while traci.simulation.getTime() < t1:
            inj.step(traci.simulation.getTime())  # fixed-time: the net's static TLS program runs unchanged
            traci.simulation.step()
            if not a.nogui and not tracked and "amb_0" in traci.vehicle.getIDList():
                traci.gui.trackVehicle("View #0", "amb_0")
                traci.gui.setZoom("View #0", 1500)
                tracked = True
    finally:
        traci.close()
    print("done")


if __name__ == "__main__":
    main()
