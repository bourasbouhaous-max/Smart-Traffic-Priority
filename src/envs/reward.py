"""Pure reward helpers. No SUMO imports."""
from pathlib import Path

import yaml

DAY = 86400.0


def hhmm_to_s(hhmm: str) -> float:
    h, m = hhmm.split(":")
    return int(h) * 3600.0 + int(m) * 60.0


def load_reward_config(path=None) -> dict:
    path = Path(path) if path else Path(__file__).resolve().parents[2] / "configs" / "reward.yaml"
    return yaml.safe_load(path.read_text())


def parse_windows(cfg) -> list:
    """[(start_s, end_s)] with end > start (wrapping windows get end += 86400)."""
    out = []
    for a, b in cfg["windows"]:
        sa, sb = hhmm_to_s(a), hhmm_to_s(b)
        if sb <= sa:
            sb += DAY
        out.append((sa, sb))
    return out


def _smoothstep(x: float) -> float:
    x = min(1.0, max(0.0, x))
    return x * x * (3.0 - 2.0 * x)


def _s_one(t: float, a: float, b: float, ramp: float) -> float:
    if a <= t <= b:
        return 1.0
    if ramp > 0 and a - ramp < t < a:
        return _smoothstep((t - (a - ramp)) / ramp)
    if ramp > 0 and b < t < b + ramp:
        return _smoothstep(1.0 - (t - b) / ramp)
    return 0.0


def s_of_t(t: float, cfg) -> float:
    """Smooth trapezoid in [0,1]; overlapping windows -> max; time of day wraps at midnight."""
    ramp = float(cfg["ramp_minutes"]) * 60.0
    td = t % DAY
    best = 0.0
    for a, b in parse_windows(cfg):
        for k in (-1, 0, 1):
            best = max(best, _s_one(td + k * DAY, a, b, ramp))
    return min(1.0, max(0.0, best))


def beta_bus(t: float, cfg) -> float:
    return cfg["beta_off"] + (cfg["beta_peak"] - cfg["beta_off"]) * s_of_t(t, cfg)


def switch_penalty(n_switches: int, cfg) -> float:
    return cfg["lambda_switch"] * n_switches


def step_reward(t: float, w_general: float, d_amb: float, d_bus: float, n_switches: int, cfg) -> float:
    return -(cfg["alpha"] * w_general + cfg["beta_amb"] * d_amb
             + beta_bus(t, cfg) * d_bus + switch_penalty(n_switches, cfg))
