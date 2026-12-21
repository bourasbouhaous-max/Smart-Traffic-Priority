# Policy architecture (PPO-LNN)

```
traffic features ──► TrafficEncoder (MLP) ───────────────┐
                                                          ├─ concat ─► core (mlp|lstm|cfc|ltc) ─► actor head: phase logits
v2x features (ambulance, bus) ─► V2XEncoder (shared MLP) ─┘                 ▲                  └► critic head: value
                      each class gated by sigmoid(W e) * presence           └─ dt (elapsed time)
```
Code: `src/models/{encoders,cores,heads,policy}.py`, factory `make_policy(name, obs_dims, action_n, hidden)`.

## Inputs
- **Traffic stream** `(B, Dt)`: per-lane detector features, phase one-hot, time since last switch,
  time-of-day sin/cos, s(t). General traffic only (detectors); no special vehicles.
- **V2X stream** `(B, C=2, Dv)`: per class (ambulance, bus): presence, distance, speed, lane one-hot,
  msg_age. Feature 0 is presence. Everything is read from the V2X channel (docs/v2x.md); no message = all zeros.
- `dt` `(B,)`: real seconds since the previous decision = delta_time plus any yellow / min-green extension.
  Normalised by `dt_ref_s` (nominal decision interval, 5 s) so a nominal step is 1.0.

## Fusion
Each stream has its own small MLP encoder (Linear-tanh-Linear-tanh). The V2X encoder is shared across the
two classes (class one-hot appended). Late fusion by concatenation; each class embedding is multiplied by
`sigmoid(W e) * presence`, so an absent message contributes exactly zero (tested). msg_age is an ordinary
V2X feature: the network can learn to discount stale information.

## Core and heads
One recurrent core over the fused vector, then identical actor (phase logits) and critic (value) heads.
State handling is CleanRL style: `Policy.forward` takes `(T, B, ...)` plus `done`, and zeroes the hidden
state of every env whose episode or rollout segment starts at step t. Reset per episode AND per segment.

## Continuous-time input (checked in the installed ncps 1.0.1 source)
- `CfCCell.forward(input, hx, ts)` and `LTCCell.forward(inputs, states, elapsed_time)` DO take an elapsed
  time. CfC uses it in `sigmoid(t_a * ts + t_b)`; LTC divides the capacitance by `elapsed_time / ode_unfolds`.
  The wrappers `CfC`/`LTC` expose it as `timespans`.
- **ncps quirk:** the wrappers do `timespans[:, t].squeeze()`, giving shape `(B,)`; that broadcasts against
  `(B, units)` only if B == 1 or B == units. We therefore call the cells directly with `ts` of shape `(B, 1)`.
- cfc/ltc receive dt natively as `ts`. mlp/lstm have no time input, so for a fair comparison they get
  `dt / dt_ref_s` as one extra scalar feature appended to the fused vector. (Limitation: for them dt is only
  an input feature, not part of the dynamics.)
- msg_age enters through the V2X stream for all four cores; it is not used as `ts`.

## Parameter budget
Trainable parameters only (the frozen LTC sparsity masks are excluded). Encoders, heads and hidden size
are identical. The mlp core width and cfc backbone width are chosen to match the LSTM core's size; LTC is
fixed by `hidden` (fully connected wiring). Example (traffic 40, v2x 6, hidden 32, 2 actions):

| core | total | core only |
|---|---|---|
| mlp | 29507 | 16672 |
| lstm | 29603 | 16768 |
| cfc | 29411 | 16576 |
| ltc | 29571 | 16736 |

The thesis claim "fewer parameters" is therefore tested by shrinking `hidden` / backbone of cfc and ltc at
equal performance (phase 5), not by this matched-budget setting.
