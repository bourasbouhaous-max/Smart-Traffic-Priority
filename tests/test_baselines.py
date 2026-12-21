"""Baseline logic without SUMO."""
from src.baselines import MaxPressure, make_controller  # noqa: F401
from src.baselines.base import AmbObs, PhaseInfo, SignalSequencer, State, Topology
from src.baselines import make_controller

CFG = {"min_green_s": 10, "max_green_s": 60, "fixed_time": {"green_s": 42},
       "actuated": {"gap_threshold_s": 3.0, "detector_range_m": 60.0, "stopped_speed_ms": 0.5},
       "max_pressure": {},
       "emergency_preemption": {"preemption_distance_m": 150.0, "base": "max_pressure", "emergency_prefix": "amb_"}}

# phase 0 serves N/S, phase 1 serves E/W
TOPO = Topology("J", [
    PhaseInfo(0, 0, 1, [("N_0", "oS_0"), ("S_0", "oN_0")], {"N", "S"}),
    PhaseInfo(1, 2, 3, [("E_0", "oW_0"), ("W_0", "oE_0")], {"E", "W"}),
], {"N": 200.0, "S": 200.0, "E": 200.0, "W": 200.0})


def test_max_pressure_picks_highest_pressure():
    mp = make_controller("max_pressure", TOPO, CFG)
    s = State(0, 0, 20, queues={"N_0": 2, "S_0": 1, "E_0": 6, "W_0": 3})
    assert mp.pressures(s) == [3, 9] and mp.decide(s) == 1


def test_max_pressure_subtracts_downstream_queue():
    mp = make_controller("max_pressure", TOPO, CFG)
    s = State(0, 0, 20, queues={"N_0": 2, "S_0": 2, "E_0": 6, "W_0": 3, "oW_0": 4, "oE_0": 4})
    assert mp.pressures(s) == [4, 1] and mp.decide(s) == 0


def test_max_pressure_tie_keeps_current():
    mp = make_controller("max_pressure", TOPO, CFG)
    assert mp.decide(State(0, 1, 20, queues={})) == 1


def _amb(approach, dist):
    return State(0, 0, 20, ambulances=[AmbObs("amb_0", approach, dist)])


def test_preemption_triggers_inside_threshold_only():
    ep = make_controller("emergency_preemption", TOPO, CFG)
    assert ep.decide(_amb("E", 149.0)) == 1      # inside: serve E/W while current is phase 0
    assert ep.decide(_amb("E", 150.0)) == 1      # boundary counts as inside
    assert ep.decide(_amb("E", 151.0)) == 0      # outside: base (no queues -> stay on current)
    assert ep.decide(State(0, 0, 20)) == 0       # no ambulance


def test_preemption_holds_until_ambulance_clears_junction():
    ep = make_controller("emergency_preemption", TOPO, CFG)
    s = State(0, 1, 30, ambulances=[AmbObs("amb_0", None, 0.0)])   # inside the junction
    s.queues = {"N_0": 9, "S_0": 9}                                # base would switch to phase 0
    assert ep.decide(s) == 1
    s.ambulances = []                                              # cleared -> base resumes
    assert ep.decide(s) == 0


def test_preemption_serves_nearest_ambulance():
    ep = make_controller("emergency_preemption", TOPO, CFG)
    s = State(0, 0, 20, ambulances=[AmbObs("amb_0", "N", 120.0), AmbObs("amb_1", "E", 40.0)])
    assert ep.decide(s) == 1


def _run(seq, desired_by_tick, n):
    return [seq.update(desired_by_tick(i)) for i in range(n)]


def test_yellow_between_every_switch_and_min_green():
    seq = SignalSequencer(min_green=10, yellow=3)
    cmds = _run(seq, lambda i: 1, 40)                      # constantly request phase 1
    kinds = [c[0] for c in cmds]
    assert kinds[:9] == ["green"] * 9 and cmds[0] == ("green", 0)   # min green respected
    assert kinds[9:12] == ["yellow"] * 3 and cmds[9] == ("yellow", 0, 1)
    assert cmds[12] == ("green", 1)                        # never green->green without yellow
    for a, b in zip(cmds, cmds[1:]):
        if a[0] == "green" and b[0] == "green":
            assert a[1] == b[1]
    assert seq.switches == 1


def test_preemption_through_sequencer_respects_min_green_and_yellow():
    ep = make_controller("emergency_preemption", TOPO, CFG)
    seq = SignalSequencer(CFG["min_green_s"], 3)
    log = []
    for i in range(30):
        s = State(i, seq.phase, seq.time_in_phase, ambulances=[AmbObs("amb_0", "E", 100.0)])
        desired = seq.phase if seq.in_yellow else ep.decide(s)
        log.append(seq.update(desired))
    first_y = next(i for i, c in enumerate(log) if c[0] == "yellow")
    assert first_y >= CFG["min_green_s"] - 1
    assert all(c[0] == "yellow" for c in log[first_y:first_y + 3]) and log[first_y + 3] == ("green", 1)
