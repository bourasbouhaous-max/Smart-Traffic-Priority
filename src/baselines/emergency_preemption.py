from src.baselines.base import Controller, State


class EmergencyPreemption(Controller):
    """Strong rule-based preemption wrapped around a normal controller.

    Ambulance within preemption_distance_m of a stop line -> request its serving phase (the sequencer
    waits for min green and inserts yellow). Hold green until the ambulance has cleared the
    junction, then resume the base controller.
    """
    name = "emergency_preemption"

    def __init__(self, topo, cfg, base):
        super().__init__(topo, cfg)
        self.base = base
        self.dist = cfg["emergency_preemption"]["preemption_distance_m"]

    def reset(self) -> None:
        self.base.reset()

    def decide(self, s: State) -> int:
        near = [a for a in s.ambulances if a.approach is not None and a.dist <= self.dist]
        if near:
            return self.topo.phase_for_approach(min(near, key=lambda a: a.dist).approach)
        if any(a.approach is None for a in s.ambulances):   # inside the junction: keep green
            return s.phase
        return self.base.decide(s)
