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
        assert ids == {"amb_0", "bus_0"}
        for e in plan:
            assert T0 <= e["depart"] <= T1
        bus = next(e for e in plan if e["id"] == "bus_0")
        assert 7 * 3600 <= bus["depart"] <= 8.5 * 3600


def test_different_seeds_differ():
    deps = {tuple(e["depart"] for e in plan_injections(s, ROUTES, RC, EC, T0, T1)) for s in range(10)}
    assert len(deps) > 1


def test_no_bus_outside_windows():
    plan = plan_injections(0, ROUTES, RC, EC, 3 * 3600, 3 * 3600 + 1000)
    assert {e["id"] for e in plan} == {"amb_0"}
