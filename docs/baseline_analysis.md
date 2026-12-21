# Phase 2 baseline analysis (scenarios/single)

## Demand calibration (fixed_time, seeds 0-2, 06:45-08:45)
`scripts/calibrate_demand.py`; `demand_scale` is applied through `sumo --scale`.

| demand_scale | W_general mean (s) | std | throughput |
|---|---|---|---|
| 0.5 | 12.4 | 0.4 | 1615 |
| 1.0 | 13.6 | 0.3 | 3228 |
| 1.5 | 17.8 | 0.3 | 4832 |
| 1.75 | 25.2 | 1.3 | 5614 |
| 2.0 | 56.4 | 4.5 | 6371 |

Chosen: **demand_scale = 1.75** (`configs/env.yaml`), the smallest scale with W_general in 20-60 s that
still flows (throughput about equals offered demand). 1.75 was added to the requested grid because
W_general jumps from 17.8 s (1.5) to 56.4 s (2.0), close to the saturation knee.

## Injection
Ambulances: Poisson process over the whole episode at 2.0/h, conditioned on at least one
(mean 4.2 per episode over the 80 runs). One school bus inside a window per episode.

## Results (10 seeds, mean ± std, ground-truth tripinfo metrics)
Produced by `scripts/run_baselines.py` into `results/baselines_single/summary.csv` (git-ignored).
`amb delay` is the per-episode mean over that episode's ambulances. Free flow = lone vehicle, signals off.

| mode | controller | amb delay (s) | amb stops | n_amb | D_bus in-window (s) | W_general (s) | throughput | switches | fairness |
|---|---|---|---|---|---|---|---|---|---|
| v2x | fixed_time | 33.13 ± 22.26 | 1.16 ± 0.77 | 4.2 | 32.60 ± 19.43 | 24.69 ± 1.25 | 5564 | 156 | ok |
| v2x | actuated | 24.96 ± 15.91 | 0.88 ± 0.60 | 4.2 | 25.70 ± 21.87 | 19.31 ± 2.21 | 5571 | 181 | ok |
| v2x | max_pressure | 22.58 ± 12.70 | 1.45 ± 0.89 | 4.2 | 24.00 ± 12.53 | 12.78 ± 1.11 | 5578 | 539 | ok |
| v2x | emergency_preemption | 11.70 ± 6.93 | 0.62 ± 0.42 | 4.2 | 23.60 ± 10.20 | 13.30 ± 1.02 | 5578 | 534 | ok |
| oracle | fixed_time | 33.13 ± 22.26 | 1.16 ± 0.77 | 4.2 | 32.60 ± 19.43 | 24.69 ± 1.25 | 5564 | 156 | ok |
| oracle | actuated | 24.96 ± 15.91 | 0.88 ± 0.60 | 4.2 | 25.70 ± 21.87 | 19.31 ± 2.21 | 5571 | 181 | ok |
| oracle | max_pressure | 22.58 ± 12.70 | 1.45 ± 0.89 | 4.2 | 24.00 ± 12.53 | 12.78 ± 1.11 | 5578 | 539 | ok |
| oracle | emergency_preemption | 10.50 ± 7.85 | 0.52 ± 0.44 | 4.2 | 23.60 ± 10.20 | 13.37 ± 1.15 | 5578 | 534 | ok |

Notes
- Only emergency_preemption reads V2X, so the other controllers are identical in both modes (sanity check).
- V2X costs preemption about 1.2 s of ambulance delay vs oracle (11.70 vs 10.50); overall message
  reception ratio in v2x mode was 0.86.
- Fairness: all controllers within 1.15x fixed-time W_general (fixed-time is actually the worst here).
- The school bus is not prioritised by any baseline yet; D_bus differences are indirect effects.
