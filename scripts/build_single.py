"""Build scenarios/single/ deterministically (source of truth; *.xml is git-ignored).

Usage: python scripts/build_single.py [--force]
Randomness at run time comes only from `sumo --seed`.
"""
import argparse
import subprocess
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.utils.paths import config_dir, scenarios_dir  # noqa: E402

SIDES = ["top0", "right0", "bottom0", "left0"]
OPPOSITE = {"top0": "bottom0", "bottom0": "top0", "left0": "right0", "right0": "left0"}
RIGHT_OF = {"top0": "left0", "left0": "bottom0", "bottom0": "right0", "right0": "top0"}  # heading-relative
CENTER = "A0"

VTYPES = """\
    <vType id="car" vClass="passenger" accel="2.6" decel="4.5" sigma="0.5" length="5" maxSpeed="13.89"/>
    <vType id="amb_std" vClass="emergency" accel="3.5" decel="5.0" sigma="0.2" length="6" maxSpeed="25" speedFactor="1.3" color="1,0,0" guiShape="emergency"/>
    <vType id="amb_fast" vClass="emergency" accel="4.0" decel="5.5" sigma="0.1" length="6" maxSpeed="30" speedFactor="1.5" color="1,0.3,0" guiShape="emergency"/>
    <vType id="schoolbus_std" vClass="bus" accel="1.2" decel="4.0" sigma="0.5" length="12" maxSpeed="13.89" color="1,1,0" guiShape="bus"/>
    <vType id="schoolbus_large" vClass="bus" accel="1.0" decel="4.0" sigma="0.5" length="14" maxSpeed="13.89" color="1,0.8,0" guiShape="bus"/>
"""


def build(force: bool = False) -> Path:
    env = yaml.safe_load((config_dir() / "env.yaml").read_text())
    out = scenarios_dir() / "single"
    out.mkdir(parents=True, exist_ok=True)
    net, rou, cfg = out / "single.net.xml", out / "single.rou.xml", out / "run.sumocfg"
    add = out / "single.add.xml"
    if net.exists() and rou.exists() and cfg.exists() and add.exists() and not force:
        return out

    n = env["network"]
    subprocess.run(["netgenerate", "--grid", "--grid.number", "1",
                    "--grid.attach-length", str(n["attach_length"]),
                    "--default.lanenumber", str(n["lanes"]),
                    "-j", "priority", "--tls.set", CENTER, "--tls.default-type", "static",
                    "--no-warnings", "true", "-o", str(net)], check=True, capture_output=True)

    tp = env["demand"]["turn_probs"]
    rate = env["demand"]["veh_per_hour_per_approach"]
    begin, end = env["begin_time"], env["end_time"]
    lines = ['<routes xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance" '
             'xsi:noNamespaceSchemaLocation="http://sumo.dlr.de/xsd/routes_file.xsd">', VTYPES.rstrip("\n")]
    flows = []
    for src in SIDES:
        for dst in SIDES:
            if dst == src:
                continue
            kind = ("straight" if dst == OPPOSITE[src]
                    else "right" if dst == RIGHT_OF[src] else "left")
            rid = f"r_{src}_{dst}"
            lines.append(f'    <route id="{rid}" edges="{src}{CENTER} {CENTER}{dst}"/>')
            flows.append(f'    <flow id="f_{src}_{dst}" type="car" route="{rid}" begin="{begin}" end="{end}" '
                         f'probability="{rate * tp[kind] / 3600.0:.6f}" departLane="best" departSpeed="max"/>')
    # Dedicated school-bus route with a bus stop on its exit edge (general routes never stop).
    bus = env["injection"]
    bus_edge = f"{CENTER}{OPPOSITE[bus['bus_from']]}"
    lines.append(f'    <route id="{bus["bus_route"]}" edges="{bus["bus_from"]}{CENTER} {bus_edge}"/>')
    lines += flows + ["</routes>", ""]
    rou.write_text("\n".join(lines))

    add.write_text(f"""<additional>
    <busStop id="{bus['bus_stop_id']}" lane="{bus_edge}_0" startPos="{bus['bus_stop_start_m']}" endPos="{bus['bus_stop_end_m']}"/>
</additional>
""")

    cfg.write_text(f"""<configuration>
    <input>
        <net-file value="single.net.xml"/>
        <route-files value="single.rou.xml"/>
        <additional-files value="single.add.xml"/>
    </input>
    <time>
        <begin value="{begin}"/>
        <end value="{end}"/>
        <step-length value="{env['step_length']}"/>
    </time>
    <processing>
        <time-to-teleport value="{env['time_to_teleport']}"/>
    </processing>
    <output>
        <tripinfo-output value="tripinfo.xml"/>
    </output>
</configuration>
""")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    print(build(ap.parse_args().force))
