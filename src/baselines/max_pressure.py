from src.baselines.base import Controller, State


class MaxPressure(Controller):
    """Pick the phase maximizing sum over its movements of (queue_in - queue_out); ties keep current."""
    name = "max_pressure"

    def pressures(self, s: State) -> list:
        return [sum(s.queues.get(i, 0) - s.queues.get(o, 0) for i, o in p.movements)
                for p in self.topo.phases]

    def decide(self, s: State) -> int:
        pr = self.pressures(s)
        best = max(pr)
        return s.phase if pr[s.phase] == best else pr.index(best)
