import math

import pytest

from src.envs.v2x import Truth, V2XChannel

CFG = {"enabled": True, "rate_hz": 10, "range_m": 300, "latency_ms": 100,
       "loss_model": "distance_exponential", "loss_params": {"base_loss": 0.05, "decay_m": 500.0}}


def _drive(seed, dist0=250.0, speed=15.0, secs=200):
    ch, log = V2XChannel(CFG, seed), []
    for t in range(1, secs + 1):
        d = max(0.0, dist0 - speed * t)
        ch.transmit(float(t), [Truth("amb_0", "amb_std", "E", 0, d, speed)])
        log.append([(m.id, m.tx_time, round(m.dist, 6)) for m in ch.observe(float(t))])
    return log, ch


def test_determinism_per_seed():
    a, _ = _drive(3)
    b, _ = _drive(3)
    c, _ = _drive(4)
    assert a == b and a != c


@pytest.mark.parametrize("d", [50.0, 150.0, 250.0])
def test_empirical_loss_matches_model(d):
    ch = V2XChannel(CFG, 1)
    for t in range(1, 3001):                       # 30 000 messages at fixed distance
        ch.transmit(float(t), [Truth("v", "amb_std", "E", 0, d, 0.0)])
    ch.observe(1e9)                                # flush in-flight messages
    expected_loss = 1.0 - ch.p_recv(d)
    empirical_loss = 1.0 - ch.received / ch.sent
    assert abs(empirical_loss - expected_loss) <= 0.2 * expected_loss


def test_beyond_range_never_received_and_means_no_message():
    ch = V2XChannel(CFG, 1)
    for t in range(1, 50):
        ch.transmit(float(t), [Truth("v", "amb_std", "E", 0, 400.0, 0.0)])
        assert ch.observe(float(t)) == []
    assert ch.received == 0


def test_msg_age_bounded_by_latency_plus_two_periods():
    bound = CFG["latency_ms"] / 1000 + 2 / CFG["rate_hz"]
    ch, seen = V2XChannel(CFG, 7), 0
    for t in range(1, 2001):
        ch.transmit(float(t), [Truth("v", "amb_std", "E", 0, 200.0, 5.0)])   # lossy distance
        for m in ch.observe(float(t)):
            seen += 1
            assert m.msg_age_s <= bound + 1e-9
            assert m.msg_age_s >= CFG["latency_ms"] / 1000 - 1e-9
    assert seen > 1000


def test_message_expires_when_vehicle_disappears():
    ch = V2XChannel(CFG, 2)
    ch.transmit(0.0, [])
    ch.transmit(1.0, [Truth("v", "amb_std", "E", 0, 10.0, 0.0)])
    assert ch.observe(1.0)
    ch.transmit(2.0, [])
    assert ch.observe(2.0) == []
