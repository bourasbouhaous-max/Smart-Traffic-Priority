# CLAUDE.md - PhD: Liquid NN traffic signal control (SUMO + PPO)

## Goal
Traffic signal control in SUMO trained with PPO. Ambulances always get priority.
School buses get priority only during school windows.
Claim: a tiny CfC/LTC policy (ncps) matches rule-based preemption on ambulance
delay, with lower cost to normal traffic, fewer parameters, faster inference and
better robustness. Rule-based preemption is a STRONG baseline, never a weak one.

## Hard rules
- Same code on Ubuntu 24.04 and Kaggle. No apt.
- SUMO from pip only: eclipse-sumo, traci, libsumo.
- libsumo for training; traci only for GUI/debug.
- libsumo = one simulation per process (use subprocess workers, not threads).
- Always pass --time-to-teleport -1.
- Published metrics come from --tripinfo-output XML, never from the reward.
- Exclude scheduled bus-stop dwell time from bus delay.
- One experiment = one YAML + one seed.
- 5+ seeds, report mean +/- std. Identical demand seeds across all methods.
- Never hardcode paths, times or weights; they live in configs/.
- Kaggle detection only in src/utils/paths.py.
- Never commit .venv/, results/ or checkpoints.
- Never invent numbers or citations.
- Plan mode before big tasks.
- Ask before installing or upgrading anything, and before changing reward defaults.

## Layout
- configs/      YAML: experiment.yaml, reward.yaml, models, baselines
- scenarios/    SUMO networks, routes, additional files, injection definitions
- src/envs/     SUMO env (libsumo), observation, reward
- src/models/   mlp, lstm, cfc, ltc with shared heads
- src/algos/    PPO, recurrent PPO (CleanRL style)
- src/baselines/ fixed-time, actuated, max-pressure, emergency preemption
- src/eval/     tripinfo parsing, metrics, aggregation over seeds
- src/utils/    paths.py (Kaggle detection), seeding, config loading
- scripts/      smoke_test.py, train.py, evaluate.py
- tests/        pytest
- notebooks/kaggle/  thin wrappers that call scripts/
- results/      outputs (git-ignored)
- thesis/       figures and text

## School windows (configs/reward.yaml)
07:00-08:30, 11:30-12:30, 15:30-16:30, each with 15 min ramps.
Read from config only; never hardcode in code.

## Reward
r = -(alpha*W_general + beta_amb*D_amb + beta_bus(t)*D_bus + lambda_switch*switches)
- beta_bus(t) = beta_off + (beta_peak - beta_off) * s(t)
- s(t) in [0,1], smooth trapezoid per window; overlapping windows use max.
- Defaults: alpha 1.0, beta_amb 10.0, beta_off 0.2, beta_peak 3.0, lambda_switch 0.05.
- Fairness: policy FAILED if W_general > 1.15 x fixed-time baseline.

## Observation features
Per-lane or per-approach, normalized:
- queue length, halting count, mean speed, waiting time, occupancy
- ambulance: present flag, distance to stop line, lane/approach, ETA
- school bus: present flag, distance, lane, plus s(t) as input
- current phase (one-hot), time in phase, time of day (sin/cos)
Feature list and normalization constants come from config.

## V2X (src/envs/v2x.py, docs/v2x.md)
- Application-layer V2I (CAM/BSM) abstraction over libsumo ground truth; config under `v2x:` in configs/env.yaml.
- Ambulance and bus observation features (presence, distance, speed, lane, msg_age_s) come ONLY from the
  V2X channel; no message = presence 0. `v2x.enabled: false` = oracle mode.
- emergency_preemption triggers on V2I messages. Reward and published metrics stay ground truth (tripinfo).
- Report every baseline/learned result in both modes (v2x, oracle). Full-stack co-simulation is future work.

## Models (docs/architecture.md, src/models/)
Two-stream late fusion: traffic MLP encoder + V2X MLP encoder (ambulance, bus: presence, distance, speed,
lane one-hot, msg_age), each class gated by presence; concat; one core mlp | lstm | cfc | ltc; identical
actor (phase logits) and critic heads. Build via make_policy(name, obs_dims, action_n, hidden).
- dt input: ncps cells DO take elapsed time (CfCCell ts, LTCCell elapsed_time). cfc/ltc get the real decision
  interval (delta_time + yellow/min-green extension) natively, ts shape (B,1) (not via ncps wrappers: they
  squeeze ts). mlp/lstm get dt as an extra scalar feature.
- Report parameter count (trainable only) and inference ms for every model.
- Recurrent PPO (CleanRL style): reset hidden state at episode start AND at each rollout segment start;
  store initial hidden state per segment. Sequence minibatches keep time order.

## Metrics and baselines
Metrics, all from tripinfo XML:
- W_general: mean waiting time of general vehicles
- D_amb: ambulance delay (travel time minus free-flow)
- D_bus: school bus delay, excluding scheduled stop dwell
- switches per hour, parameter count, inference ms
Baselines:
- fixed-time (reference for the fairness check)
- actuated
- max-pressure
- emergency preemption: strong rule-based version, tuned and with lookahead,
  plus bus preemption restricted to school windows
Same demand seeds and same scenario for all methods.

## Order of work (do not skip; each phase has a gate)
0. Setup. Gate: smoke_test PASS and pytest green.
1. Scenario + vehicle injection. Gate: verified in SUMO-GUI.
2. Baselines (fixed-time, actuated, max-pressure, preemption). Gate: all run, tripinfo metrics parsed.
3. Env + reward + tests for s(t): ramps, overlap, midnight wrap, bounds. Gate: tests green.
4. MLP/LSTM PPO. Gate: beats fixed-time on W_general.
5. CfC/LTC PPO. Gate: fewer params and faster inference than LSTM at comparable quality.
6. Multi-intersection. Gate: single-intersection results reproduced, then scaled.
7. Full experiments, ablations, robustness. Gate: 5+ seeds, fairness check applied.
8. Figures and thesis. Gate: every number traces to a results file.

## Commands
python scripts/smoke_test.py
pytest -q
python scripts/train.py --config configs/experiment.yaml --seed 0

## Token discipline (Claude Pro)
- Terse replies: files changed + test result + one line. No code dumps.
- Explain only if I write "explain".
- Use grep/glob; read only the needed line ranges, not whole files.
- Batch work: write the file and test it in the same turn.
- Long runs write to a log file; read only `tail -n 30`. Never stream logs into chat.

## Compact instructions
Keep: file paths, config values, reward weights, test failures, decisions.
Drop: logs, code bodies.
