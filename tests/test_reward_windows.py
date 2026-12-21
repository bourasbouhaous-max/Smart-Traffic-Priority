import pytest

from src.envs.reward import beta_bus, load_reward_config, s_of_t, switch_penalty

H = 3600.0
CFG = load_reward_config()
RAMP = CFG["ramp_minutes"] * 60.0


def test_inside_and_boundaries():
    assert s_of_t(7 * H, CFG) == 1.0
    assert s_of_t(8.5 * H, CFG) == 1.0
    assert s_of_t(8 * H, CFG) == 1.0
    assert s_of_t(7 * H - RAMP, CFG) == 0.0
    assert s_of_t(8.5 * H + RAMP, CFG) == 0.0


def test_outside_is_zero():
    assert s_of_t(3 * H, CFG) == 0.0
    assert s_of_t(20 * H, CFG) == 0.0


def test_ramp_midpoints():
    assert s_of_t(7 * H - RAMP / 2, CFG) == pytest.approx(0.5)
    assert s_of_t(8.5 * H + RAMP / 2, CFG) == pytest.approx(0.5)


def test_ramp_monotone():
    up = [s_of_t(7 * H - RAMP + i * RAMP / 20, CFG) for i in range(21)]
    assert all(b >= a for a, b in zip(up, up[1:]))


def test_midnight_wrap():
    cfg = {**CFG, "windows": [["23:50", "00:20"]]}
    assert s_of_t(0.0, cfg) == 1.0
    assert s_of_t(23.9 * H, cfg) == 1.0
    assert s_of_t(0.25 * H, cfg) == 1.0
    assert s_of_t(12 * H, cfg) == 0.0
    assert s_of_t(86400 + 0.1 * H, cfg) == s_of_t(0.1 * H, cfg)
    # ramp before 00:00 for a window starting just after midnight
    cfg2 = {**CFG, "windows": [["00:05", "00:30"]]}
    assert 0.0 < s_of_t(86400 - 60, cfg2) < 1.0


def test_overlap_is_max():
    cfg = {**CFG, "windows": [["07:00", "08:00"], ["07:50", "09:00"]]}
    one = {**CFG, "windows": [["07:00", "08:00"]]}
    two = {**CFG, "windows": [["07:50", "09:00"]]}
    for t in range(6 * 3600, 10 * 3600, 97):
        assert s_of_t(t, cfg) == max(s_of_t(t, one), s_of_t(t, two))
    assert s_of_t(7.9 * H, cfg) == 1.0


def test_bounds_over_day():
    vals = [s_of_t(t, CFG) for t in range(86400)]
    assert min(vals) >= 0.0 and max(vals) <= 1.0


def test_beta_bus_and_switch_penalty():
    assert beta_bus(3 * H, CFG) == pytest.approx(CFG["beta_off"])
    assert beta_bus(7.5 * H, CFG) == pytest.approx(CFG["beta_peak"])
    assert switch_penalty(2, CFG) == pytest.approx(2 * CFG["lambda_switch"])


def test_ramps_are_outside_windows():
    # Ramp-up happens BEFORE the window start, ramp-down AFTER the end; inside is full weight.
    assert 0.0 < s_of_t(7 * H - 60, CFG) < 1.0
    assert s_of_t(7 * H + 1, CFG) == 1.0
    assert s_of_t(8.5 * H - 1, CFG) == 1.0
    assert 0.0 < s_of_t(8.5 * H + 60, CFG) < 1.0
