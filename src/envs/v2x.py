"""Application-layer V2I channel (CAM/BSM abstraction). No SUMO imports.

Equipped vehicles (emergency vehicles and school buses) broadcast at rate_hz. Each message is
received by the roadside unit at the junction after latency_ms with probability P_recv(distance).
The controller side keeps only the last received message per vehicle; a message older than
ttl = latency + 2 periods is dropped, so "no message" means presence 0.
Seeded and deterministic: one RNG draw per message, in sorted vehicle order, regardless of outcome.
"""
import heapq
import math
import random
from dataclasses import dataclass, replace
from typing import Dict, List, Optional


@dataclass(frozen=True)
class Truth:
    """Ground truth of one equipped vehicle at the current sim time."""
    id: str
    type: str
    approach: Optional[str]      # incoming edge, None inside the junction
    lane: int
    dist: float                  # m to the stop line (0 inside the junction)
    speed: float


@dataclass(frozen=True)
class V2XMsg:
    id: str
    type: str
    approach: Optional[str]
    lane: int
    dist: float
    speed: float
    tx_time: float
    msg_age_s: float = 0.0


class V2XChannel:
    def __init__(self, cfg: dict, seed: int):
        if cfg["loss_model"] != "distance_exponential":
            raise ValueError(f"unknown loss_model {cfg['loss_model']}")
        self.rate, self.range = float(cfg["rate_hz"]), float(cfg["range_m"])
        self.latency = cfg["latency_ms"] / 1000.0
        self.base_loss, self.decay = cfg["loss_params"]["base_loss"], cfg["loss_params"]["decay_m"]
        self.period = 1.0 / self.rate
        self.ttl = self.latency + 2.0 * self.period
        self.rng = random.Random(f"v2x:{seed}")
        self._heap, self._seq, self._last_t = [], 0, None
        self.last: Dict[str, V2XMsg] = {}
        self.sent = self.received = 0

    def p_recv(self, d: float) -> float:
        return 0.0 if d > self.range else (1.0 - self.base_loss) * math.exp(-d / self.decay)

    def transmit(self, t: float, vehicles: List[Truth]) -> None:
        """Broadcast the messages sent during (last_t, t]; content is back-extrapolated from state at t."""
        dt = 0.0 if self._last_t is None else t - self._last_t
        self._last_t = t
        for k in range(int(round(dt * self.rate))):
            tx = t - dt + (k + 1) * self.period
            for v in sorted(vehicles, key=lambda v: v.id):
                d = 0.0 if v.approach is None else v.dist + v.speed * (t - tx)
                self.sent += 1
                if self.rng.random() < self.p_recv(d):
                    msg = V2XMsg(v.id, v.type, v.approach, v.lane, d, v.speed, tx)
                    heapq.heappush(self._heap, (tx + self.latency, self._seq, msg))
                    self._seq += 1

    def observe(self, t: float) -> List[V2XMsg]:
        """Deliver everything that has arrived by t; return last-received msgs with age <= ttl."""
        while self._heap and self._heap[0][0] <= t + 1e-9:
            _, _, m = heapq.heappop(self._heap)
            self.received += 1
            if m.id not in self.last or m.tx_time >= self.last[m.id].tx_time:
                self.last[m.id] = m
        self.last = {i: m for i, m in self.last.items() if t - m.tx_time <= self.ttl + 1e-9}
        return [replace(m, msg_age_s=t - m.tx_time) for _, m in sorted(self.last.items())]
