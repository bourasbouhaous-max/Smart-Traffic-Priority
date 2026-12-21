# V2X (V2I) layer

SUMO does not simulate the radio stack natively. `src/envs/v2x.py` therefore uses the standard
application-layer abstraction of CAM/BSM messaging on top of libsumo ground truth:

- Equipped vehicles (ambulances, school buses) broadcast at `rate_hz` (10 Hz).
- A roadside unit at the junction receives each message after `latency_ms` with probability
  `P_recv(d) = (1 - base_loss) * exp(-d / decay_m)`, and 0 beyond `range_m`
  (`loss_model: distance_exponential`, parameters in `configs/env.yaml` under `v2x:`).
  `d` is the distance to the stop line at transmission time (0 inside the junction).
- The controller side keeps only the last received message per vehicle. A message older than
  `latency + 2 periods` (0.3 s at the defaults) is discarded, so "no message" means presence 0.
- Seeded and deterministic: one RNG draw per message in sorted vehicle order, independent of outcome.
- Message content is back-extrapolated from the state at the end of each 1 s sim step to the
  transmission instant (SUMO steps at 1 s, messages are sent at 10 Hz).

## Information rule
Ambulance and bus presence, distance, speed, lane and `msg_age_s` reach the controllers ONLY through
this channel (`State.ambulances`, `State.buses`). General traffic (queues, detector gaps) comes from
infrastructure detectors (ground truth) and excludes special vehicles. Reward and all published metrics
(tripinfo XML) stay ground truth: the objective is physical, the information is not.
`enabled: false` gives the oracle mode (ground truth, zero age), used as the upper bound.

## Not modelled
Collisions/channel congestion, MAC-layer effects, multipath, antenna patterns, security overhead,
unequipped emergency vehicles. Only emergency vehicles and school buses are equipped.

## Future work
Full-stack co-simulation (Veins/OMNeT++, Eclipse MOSAIC, ns-3) would give a real PHY/MAC model, but it
needs non-pip tooling and breaks the pip-only and Kaggle rules, so it is out of scope for this thesis code.
