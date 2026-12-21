from src.baselines.actuated import Actuated
from src.baselines.emergency_preemption import EmergencyPreemption
from src.baselines.fixed_time import FixedTime
from src.baselines.max_pressure import MaxPressure

NAMES = ["fixed_time", "actuated", "max_pressure", "emergency_preemption"]
_BASIC = {"fixed_time": FixedTime, "actuated": Actuated, "max_pressure": MaxPressure}


def make_controller(name, topo, cfg):
    if name == "emergency_preemption":
        return EmergencyPreemption(topo, cfg, _BASIC[cfg["emergency_preemption"]["base"]](topo, cfg))
    return _BASIC[name](topo, cfg)
