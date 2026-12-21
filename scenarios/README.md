# Scenarios

Registry: `configs/scenarios.yaml`. Loader: `scripts/fetch_scenarios.py` (`resolve(name, purpose)`).

Resolution order: nets bundled in the `sumo-rl` pip wheel, else download from the
pinned commit below. Fetched files go to `scenarios/_fetched/` (git-ignored).

| name | origin | status | use |
|---|---|---|---|
| single | ours (`scenarios/single/`) | built in phase 1, not present yet | train, eval |
| grid4x4 | RESCO, sumo-rl wheel 1.4.5 | available | train, eval |
| arterial4x4 | RESCO, sumo-rl wheel 1.4.5 | available | train, eval |
| cologne8 | RESCO, sumo-rl wheel 1.4.5 | on demand (also in wheel) | train, eval |
| ingolstadt7 | RESCO, sumo-rl wheel 1.4.5 | on demand (also in wheel) | zero-shot ONLY |

`ingolstadt7` is reserved as the zero-shot network. `resolve()` raises for any
purpose other than `zero_shot`. Never use it for training or tuning.

## Source and license
- Repo: https://github.com/LucasAlegre/sumo-rl
- Pinned commit: `f2d1d871ca79febb9a60b2b64fec2f9c6470e129` (tag v1.4.5, same as the pinned wheel)
- License: MIT (sumo-rl). RESCO networks originate from Ault & Sharon, RESCO benchmark (NeurIPS 2021 Datasets and Benchmarks); cite them when used.
