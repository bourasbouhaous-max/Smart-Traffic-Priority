from src.envs.injection import plan_injections
from src.envs.reward import load_reward_config
from src.utils.paths import config_dir
import yaml

RC = load_reward_config()
EC = yaml.safe_load((config_dir() / "env.yaml").read_text())
ROUTES = ["r_a", "r_b", "r_c"]
T0, T1 = 24900.0, 25900.0


def test_same_seed_same_plan():
    a = plan_injections(3, ROUTES, RC, EC, T0, T1)
    b = plan_injections(3, ROUTES, RC, EC, T0, T1)
    assert a == b and [e["depart"] for e in a] == [e["depart"] for e in b]


def test_plan_content():
    for seed in range(20):
        plan = plan_injections(seed, ROUTES, RC, EC, T0, T1)
        ids = {e["id"] for e in plan}
        assert "bus_0" in ids and "amb_0" in ids and all(i.startswith(("amb_", "bus_")) for i in ids)
        for e in plan:
            assert T0 <= e["depart"] <= T1
        bus = next(e for e in plan if e["id"] == "bus_0")
        assert 7 * 3600 <= bus["depart"] <= 8.5 * 3600


def test_different_seeds_differ():
    deps = {tuple(e["depart"] for e in plan_injections(s, ROUTES, RC, EC, T0, T1)) for s in range(10)}
    assert len(deps) > 1


def test_no_bus_outside_windows():
    plan = plan_injections(0, ROUTES, RC, EC, 3 * 3600, 3 * 3600 + 1000)
    assert plan and all(e["id"].startswith("amb_") for e in plan)


def test_bus_plan_has_stop_and_dwell():
    for seed in range(10):
        plan = {e["id"]: e for e in plan_injections(seed, ROUTES + ["r_bus"], RC, EC, T0, T1)}
        assert plan["bus_0"]["route"] == EC["injection"]["bus_route"]
        assert plan["bus_0"]["dwell_s"] == EC["bus_stop_duration_s"] == 20
        assert plan["amb_0"]["route"] != EC["injection"]["bus_route"]
        assert plan["amb_0"]["dwell_s"] == 0.0


def test_ambulances_poisson_over_whole_episode():
    t0, t1 = 24300.0, 31500.0
    counts, deps = [], []
    for seed in range(200):
        amb = [e for e in plan_injections(seed, ROUTES, RC, EC, t0, t1) if e["id"].startswith("amb")]
        assert len(amb) >= 1                                  # conditioned on at least one
        counts.append(len(amb))
        deps += [e["depart"] for e in amb]
        assert all(t0 <= e["depart"] <= t1 - EC["injection"]["amb_margin_s"] for e in amb)
    assert 3.0 <= sum(counts) / len(counts) <= 6.0            # mean ambulances per episode
    assert max(deps) > t0 + 0.8 * (t1 - t0)                   # not only early in the episode
