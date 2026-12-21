from src.baselines.base import Controller, State


class Actuated(Controller):
    """Extend green while the time gap to the nearest vehicle on the current approaches is small."""
    name = "actuated"

    def _gap(self, s: State, phase: int) -> float:
        a = self.cfg["actuated"]
        gaps = []
        for edge in self.topo.phases[phase].approaches:
            for v in s.vehicles.get(edge, []):
                if v.dist <= a["detector_range_m"]:
                    gaps.append(0.0 if v.speed < a["stopped_speed_ms"] else v.dist / v.speed)
        return min(gaps) if gaps else float("inf")

    def decide(self, s: State) -> int:
        cur, nxt = s.phase, (s.phase + 1) % len(self.topo.phases)
        if s.time_in_phase < self.cfg["min_green_s"]:
            return cur
        demand_other = self._gap(s, nxt) != float("inf")
        if s.time_in_phase >= self.cfg["max_green_s"]:
            return nxt if demand_other else cur
        if self._gap(s, cur) < self.cfg["actuated"]["gap_threshold_s"]:
            return cur
        return nxt if demand_other else cur
