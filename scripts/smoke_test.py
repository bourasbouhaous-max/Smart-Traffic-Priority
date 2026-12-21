"""Phase 0 gate: libsumo, 1000 steps, fixed-time, inject amb + bus, tripinfo, determinism."""
import importlib.util
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import libsumo
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.envs.injection import Injector, load_route_ids, plan_injections  # noqa: E402
from src.envs.reward import load_reward_config, parse_windows  # noqa: E402
from src.utils.paths import config_dir, results_dir  # noqa: E402
from src.utils.seeding import seed_all, sumo_seed_args  # noqa: E402


def _load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def run_once(seed, out, env, rc, sc_dir):
    seed_all(seed)
    steps = env["smoke"]["steps"]
    t0 = parse_windows(rc)[0][0] - env["smoke"]["lead_in_s"]
    t1 = t0 + steps * env["step_length"]
    plan = plan_injections(seed, load_route_ids(sc_dir / "single.rou.xml"), rc, env, t0, t1)
    libsumo.start(["sumo", "-c", str(sc_dir / "run.sumocfg"), "--begin", str(t0), "--end", str(t1 + 1),
                   "--time-to-teleport", str(env["time_to_teleport"]), "--tripinfo-output", str(out),
                   "--no-step-log", "true", "--no-warnings", "true", *sumo_seed_args(seed)])
    inj = Injector(plan, libsumo)
    try:
        for _ in range(steps):
            inj.step(libsumo.simulation.getTime())
            libsumo.simulation.step()
    finally:
        libsumo.close()
    return plan


def durations(path):
    return {t.get("id"): t.get("duration") for t in ET.parse(path).getroot().iter("tripinfo")}


def main(seed=0):
    env = yaml.safe_load((config_dir() / "env.yaml").read_text())
    rc = load_reward_config()
    fs = _load("fetch_scenarios")
    try:
        net, rou = fs.resolve("single", download=False)
    except FileNotFoundError:
        _load("build_single").build()
        net, rou = fs.resolve("single", download=False)
    sc_dir = Path(net).parent
    out = results_dir() / "smoke"
    out.mkdir(parents=True, exist_ok=True)
    p1, p2 = out / "tripinfo_a.xml", out / "tripinfo_b.xml"
    plan = run_once(seed, p1, env, rc, sc_dir)
    run_once(seed, p2, env, rc, sc_dir)
    d1, d2 = durations(p1), durations(p2)
    checks = {
        "amb in tripinfo": "amb_0" in d1,
        "bus in tripinfo": "bus_0" in d1,
        "general traffic": len(d1) > 2,
        "deterministic": d1 == d2,
    }
    for k, v in checks.items():
        print(f"{'ok  ' if v else 'FAIL'} {k}")
    print("plan:", plan, "| trips:", len(d1))
    ok = all(checks.values())
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
