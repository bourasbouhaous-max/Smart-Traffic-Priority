"""Metrics from tripinfo XML (never from reward)."""
import math
import xml.etree.ElementTree as ET

from src.envs.reward import s_of_t


def _num(v):
    try:
        return float(v)
    except ValueError:
        return v


def parse_tripinfo(path) -> dict:
    return {t.get("id"): {k: _num(v) for k, v in t.attrib.items()}
            for t in ET.parse(path).getroot().iter("tripinfo")}


def bus_delay(duration_s: float, dwell_s: float, free_flow_s: float) -> float:
    """D_bus = trip duration - scheduled dwell - free-flow time (free-flow measured WITH the
    stop manoeuvre in an empty network, excluding its own dwell). Scheduled dwell never counts."""
    return duration_s - dwell_s - free_flow_s


NAN = math.nan


def episode_metrics(trips: dict, plan: list, free_flow: dict, reward_cfg: dict, general_type="car") -> dict:
    """All from tripinfo. free_flow: {vehicle id: lone-vehicle duration incl. its own dwell}."""
    out = {"amb_travel_time": NAN, "amb_delay": NAN, "amb_stops": NAN,
           "d_bus_in_window": NAN, "d_bus_out_window": NAN}
    for e in plan:
        tr = trips.get(e["id"])
        if tr is None:
            continue
        if e["id"].startswith("amb"):
            out["amb_travel_time"] = tr["duration"]
            out["amb_delay"] = tr["duration"] - free_flow[e["id"]]
            out["amb_stops"] = tr["waitingCount"]
        else:
            d = bus_delay(tr["duration"], e["dwell_s"], free_flow[e["id"]] - e["dwell_s"])
            key = "d_bus_in_window" if s_of_t(e["depart"], reward_cfg) >= 1.0 else "d_bus_out_window"
            out[key] = d
    gen = [t["waitingTime"] for t in trips.values() if t.get("vType") == general_type]
    out["w_general"] = sum(gen) / len(gen) if gen else NAN
    out["throughput"] = len(gen)
    return out
