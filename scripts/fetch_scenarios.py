"""Resolve scenario files: sumo-rl wheel first, else pinned GitHub commit.

Usage: python scripts/fetch_scenarios.py [name ...]   (default: all resco scenarios)
"""
import importlib.util
import sys
import urllib.request
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
REGISTRY = ROOT / "configs" / "scenarios.yaml"
FETCH_DIR = ROOT / "scenarios" / "_fetched"  # git-ignored via *.xml


def _registry():
    return yaml.safe_load(REGISTRY.read_text())


def _wheel_nets():
    spec = importlib.util.find_spec("sumo_rl")
    return Path(spec.submodule_search_locations[0]) / "nets" if spec else None


def resolve(name, purpose="train", download=True):
    """Return (net_path, routes_path) for a scenario name."""
    reg = _registry()
    sc = reg["scenarios"][name]
    if purpose not in sc["use"]:
        raise ValueError(f"scenario '{name}' is not allowed for purpose '{purpose}' (use={sc['use']})")
    if sc["origin"] == "local":
        d = ROOT / "scenarios" / sc["dir"]
        paths = (d / sc["net"], d / sc["routes"])
        missing = [p for p in paths if not p.exists()]
        if missing:
            raise FileNotFoundError(f"local scenario '{name}' not built yet: {missing}")
        return paths
    wheel = _wheel_nets()
    if wheel is not None:
        paths = tuple(wheel / sc["subdir"] / sc[k] for k in ("net", "routes"))
        if all(p.exists() for p in paths):
            return paths
    if not download:
        raise FileNotFoundError(f"scenario '{name}' not in sumo-rl wheel")
    out = []
    for k in ("net", "routes"):
        dst = FETCH_DIR / name / sc[k]
        if not dst.exists():
            src = reg["source"]
            url = src["raw_url"].format(repo=src["repo"], commit=src["commit"], subdir=sc["subdir"], file=sc[k])
            dst.parent.mkdir(parents=True, exist_ok=True)
            urllib.request.urlretrieve(url, dst)
        out.append(dst)
    return tuple(out)


def main(names):
    reg = _registry()["scenarios"]
    for n in names or [k for k, v in reg.items() if v["origin"] == "resco"]:
        try:
            net, _ = resolve(n, purpose=reg[n]["use"][0])
            print(f"{n}: {'wheel' if 'site-packages' in str(net) else 'pinned commit'}  {net}")
        except FileNotFoundError as e:
            print(f"{n}: MISSING ({e})")


if __name__ == "__main__":
    main(sys.argv[1:])
