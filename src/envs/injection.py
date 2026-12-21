"""Seeded injection: ambulances (Poisson over the episode, >=1) and one school bus (inside a window)."""
import random
import xml.etree.ElementTree as ET

from src.envs.reward import parse_windows, DAY


def load_route_ids(rou_path) -> list:
    return sorted(r.get("id") for r in ET.parse(rou_path).getroot().iter("route"))


def plan_injections(seed: int, route_ids, reward_cfg, env_cfg, t_begin: float, t_end: float) -> list:
    """Deterministic plan: [{id, type, route, depart}] sorted by depart. Same seed -> same plan."""
    inj = env_cfg["injection"]
    rng = random.Random(seed)
    bus_route = inj["bus_route"]
    routes = sorted(r for r in route_ids if r != bus_route)  # ambulances never use the bus route
    plan = []

    # Ambulances: Poisson process over the whole horizon, conditioned on at least one (rejection).
    latest = t_end - inj["amb_margin_s"]
    if latest > t_begin:
        lam = inj["amb_rate_per_hour"] / 3600.0
        for _ in range(10000):
            times, t = [], t_begin
            while True:
                t += rng.expovariate(lam)
                if t > latest:
                    break
                times.append(t)
            if times:
                break
        else:
            raise ValueError("amb_rate_per_hour too low to place an ambulance in the horizon")
        for i, d in enumerate(times):
            plan.append({"id": f"amb_{i}", "type": rng.choice(inj["amb_types"]),
                         "route": rng.choice(routes), "depart": round(d), "dwell_s": 0.0})

    # School bus: uniform inside the first school window that overlaps the horizon.
    for a, b in parse_windows(reward_cfg):
        for k in (0, 1):  # also allow a window on the next day
            lo, hi = max(a + k * DAY, t_begin), min(b + k * DAY, t_end - inj["bus_margin_s"])
            if hi > lo:
                plan.append({"id": "bus_0", "type": rng.choice(inj["bus_types"]),
                             "route": bus_route, "depart": round(rng.uniform(lo, hi)),
                             "stop": inj["bus_stop_id"], "dwell_s": float(env_cfg["bus_stop_duration_s"])})
                break
        else:
            continue
        break

    return sorted(plan, key=lambda e: (e["depart"], e["id"]))


class Injector:
    """Inserts planned vehicles into a running libsumo simulation."""

    def __init__(self, plan, sim):
        self.pending = list(plan)
        self.sim = sim  # libsumo module

    def step(self, t: float) -> list:
        done = []
        while self.pending and self.pending[0]["depart"] <= t:
            e = self.pending.pop(0)
            self.sim.vehicle.add(e["id"], e["route"], typeID=e["type"], depart="now",
                                 departLane="best", departSpeed="max")
            if e.get("stop"):
                self.sim.vehicle.setBusStop(e["id"], e["stop"], duration=e["dwell_s"])
            done.append(e["id"])
        return done
