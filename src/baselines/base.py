"""Common controller interface, observation state, and the yellow/min-green signal sequencer.

A controller maps State -> desired green phase index. It never touches yellow: the
SignalSequencer enforces min green and inserts the yellow interval on every switch.
No SUMO imports here.
"""
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple


@dataclass
class PhaseInfo:
    idx: int                                   # green phase index (0..n-1)
    program_idx: int                           # index in the TLS program (green)
    yellow_idx: int                            # index of its yellow in the TLS program
    movements: List[Tuple[str, str]]           # (in_lane, out_lane) served
    approaches: Set[str]                       # incoming edges served


@dataclass
class Topology:
    tls: str
    phases: List[PhaseInfo]
    approach_length: Dict[str, float]          # incoming edge -> length (m)

    def phase_for_approach(self, edge: str) -> int:
        for p in self.phases:
            if edge in p.approaches:
                return p.idx
        raise KeyError(edge)


@dataclass
class VehObs:
    id: str
    type: str
    dist: float                                # m to the stop line
    speed: float


@dataclass
class AmbObs:
    """Special-vehicle observation (ambulance or school bus); comes from V2X (or oracle)."""
    id: str
    approach: Optional[str]                    # incoming edge, or None while inside the junction
    dist: float
    speed: float = 0.0
    lane: int = 0
    msg_age_s: float = 0.0


@dataclass
class State:
    t: float
    phase: int                                 # current (or just-left) green phase
    time_in_phase: float                       # s since this green started
    queues: Dict[str, int] = field(default_factory=dict)             # lane -> halting vehicles
    vehicles: Dict[str, List[VehObs]] = field(default_factory=dict)  # incoming edge -> general vehicles (detectors)
    ambulances: List[AmbObs] = field(default_factory=list)   # via V2X when enabled
    buses: List[AmbObs] = field(default_factory=list)        # via V2X when enabled


class Controller:
    name = "base"

    def __init__(self, topo: Topology, cfg: dict):
        self.topo, self.cfg = topo, cfg

    def reset(self) -> None:
        pass

    def decide(self, s: State) -> int:
        raise NotImplementedError


class SignalSequencer:
    """Pure 1 Hz state machine. update(desired) -> ("green", p) | ("yellow", p_from, p_to)."""

    def __init__(self, min_green: int, yellow: int, start_phase: int = 0):
        self.min_green, self.yellow = int(min_green), int(yellow)
        self.phase, self.time_in_phase = start_phase, 0
        self.yellow_left, self.target, self.switches = 0, None, 0

    @property
    def in_yellow(self) -> bool:
        return self.yellow_left > 0

    def update(self, desired: int):
        if self.yellow_left > 0:
            self.yellow_left -= 1
            if self.yellow_left == 0:
                self.phase, self.target, self.time_in_phase = self.target, None, 0
        else:
            self.time_in_phase += 1
            if desired != self.phase and self.time_in_phase >= self.min_green:
                self.target, self.yellow_left = desired, self.yellow
                self.switches += 1
        if self.yellow_left > 0:
            return ("yellow", self.phase, self.target)
        return ("green", self.phase)
