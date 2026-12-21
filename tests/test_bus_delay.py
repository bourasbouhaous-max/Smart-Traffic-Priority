"""D_bus must exclude the scheduled stop dwell."""
import importlib.util
from pathlib import Path

import libsumo
import yaml

from src.envs.injection import Injector
from src.eval.metrics import bus_delay, parse_tripinfo
from src.utils.paths import config_dir

ROOT = Path(__file__).resolve().parents[1]
EC = yaml.safe_load((config_dir() / "env.yaml").read_text())


def _scenario():
    spec = importlib.util.spec_from_file_location("build_single", ROOT / "scripts" / "build_single.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m.build()


def _bus_duration(sc_dir, dwell, out):
    """Lone bus (all other traffic scaled to 0) held at its stop for `dwell` seconds."""
    t0 = 25200.0
    libsumo.start(["sumo", "-c", str(sc_dir / "run.sumocfg"), "--begin", str(t0), "--end", str(t0 + 400),
                   "--scale", "0", "--time-to-teleport", "-1", "--tripinfo-output", str(out),
                   "--no-step-log", "true", "--no-warnings", "true", "--seed", "0"])
    inj = Injector([{"id": "bus_0", "type": "schoolbus_std", "route": EC["injection"]["bus_route"],
                     "depart": t0, "stop": EC["injection"]["bus_stop_id"], "dwell_s": dwell}], libsumo)
    try:
        for _ in range(400):
            inj.step(libsumo.simulation.getTime())
            libsumo.simulation.step()
    finally:
        libsumo.close()
    return parse_tripinfo(out)["bus_0"]["duration"]


def test_dwell_excluded_from_bus_delay(tmp_path):
    sc = _scenario()
    dwell = float(EC["bus_stop_duration_s"])
    ref_dwell = 5.0
    free_flow = _bus_duration(sc, ref_dwell, tmp_path / "ref.xml") - ref_dwell  # stop manoeuvre incl., dwell excl.
    dur = _bus_duration(sc, dwell, tmp_path / "run.xml")
    assert abs(bus_delay(dur, dwell, free_flow)) <= 1.5          # excluded: ~0
    assert bus_delay(dur, 0.0, free_flow) > dwell - ref_dwell - 1.5  # naive delay would count the dwell
