import importlib.util
from pathlib import Path

import libsumo
import pytest

_spec = importlib.util.spec_from_file_location(
    "fetch_scenarios", Path(__file__).resolve().parents[1] / "scripts" / "fetch_scenarios.py")
fs = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(fs)

STEPS, SWITCH_EVERY = 100, 20


def test_grid4x4_fixed_time_spawns_vehicles():
    net, routes = fs.resolve("grid4x4", download=False)
    libsumo.start(["sumo", "-n", str(net), "-r", str(routes), "--time-to-teleport", "-1",
                   "--no-step-log", "true", "--no-warnings", "true"])
    try:
        tls = libsumo.trafficlight.getIDList()
        assert len(tls) > 0
        n_phases = {t: len(libsumo.trafficlight.getAllProgramLogics(t)[0].phases) for t in tls}
        departed = 0
        for step in range(STEPS):
            if step % SWITCH_EVERY == 0:
                for t in tls:
                    libsumo.trafficlight.setPhase(t, (step // SWITCH_EVERY) % n_phases[t])
            libsumo.simulation.step()
            departed += libsumo.simulation.getDepartedNumber()
        assert departed > 0
    finally:
        libsumo.close()


def test_ingolstadt7_blocked_for_training():
    with pytest.raises(ValueError):
        fs.resolve("ingolstadt7", purpose="train", download=False)
