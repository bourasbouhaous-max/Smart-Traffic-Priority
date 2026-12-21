"""Free-flow reference: lone vehicle, no other traffic, signals off."""
import tempfile
from pathlib import Path

import libsumo

from src.eval.metrics import parse_tripinfo
from src.utils.paths import scenarios_dir


def free_flow_duration(env, type_id, route_id, stop=None, dwell=0.0, t0=None, horizon=600) -> float:
    t0 = env["begin_time"] if t0 is None else t0
    sc = scenarios_dir() / "single"
    with tempfile.TemporaryDirectory() as d:
        out = Path(d) / "ff.xml"
        libsumo.start(["sumo", "-c", str(sc / "run.sumocfg"), "--begin", str(t0), "--end", str(t0 + horizon),
                       "--scale", "0", "--time-to-teleport", "-1", "--tripinfo-output", str(out),
                       "--no-step-log", "true", "--no-warnings", "true", "--seed", "0"])
        try:
            libsumo.trafficlight.setProgram(libsumo.trafficlight.getIDList()[0], "off")
            libsumo.vehicle.add("ff", route_id, typeID=type_id, depart="now", departLane="best", departSpeed="max")
            if stop:
                libsumo.vehicle.setBusStop("ff", stop, duration=dwell)
            for _ in range(horizon):
                libsumo.simulation.step()
        finally:
            libsumo.close()
        return parse_tripinfo(out)["ff"]["duration"]
