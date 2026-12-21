from src.baselines.base import Controller, State


class FixedTime(Controller):
    """Cyclic: each green lasts green_s (configs/env.yaml controllers.fixed_time)."""
    name = "fixed_time"

    def decide(self, s: State) -> int:
        if s.time_in_phase >= self.cfg["fixed_time"]["green_s"]:
            return (s.phase + 1) % len(self.topo.phases)
        return s.phase
