# Stage 1, REALISTIC protocol (v2): controller-only test of C0–C4

**Branch:** `mj4` · **Protocol agreed:** 4 Dec 2026 · **Status:** planned, not run
**Code:** [`scoop_env.py`](../trossen_arm_mujoco/scoop_env.py) (perturbation hooks, force-estimate error),
[`src/scoop_controllers.py`](../trossen_arm_mujoco/src/scoop_controllers.py) (C0–C4),
[`scripts/stage1_v2.py`](../trossen_arm_mujoco/scripts/stage1_v2.py) (v2 settings on top of
[`scripts/stage1.py`](../trossen_arm_mujoco/scripts/stage1.py))
**Data:** `results/stage1_v2/` · **Figures:** `docs/figures/stage1_v2/`
**Next:** [Stage 2, REALISTIC protocol](stage2_v2.md) · **Perturbation sources:**
[`literature_controllers_perturbations.md`](literature_controllers_perturbations.md)

This is a standalone run of Stage 1 under one protocol: **the controllers are tuned and evaluated
on the same distribution, REALISTIC v2**, and Stage 2 v2 trains PPO on it too. It is not meant to be
compared with the first run ([`stage1.md`](stage1.md), "v1"). Nothing from v1 is read or overwritten.

No learning in this stage. Each controller follows the scripted reference with its own outer loop
and sends joint position setpoints only. The world is perturbed at reset without telling the
planner.

## Protocol

### One distribution: REALISTIC v2

Every episode draws **every perturbation below at once, uniformly within its range** (`sample_perturb`
in `stage1.py`). The same sampler is used for tuning, evaluation and PPO training; only the seed
blocks differ. The ranges are assumed, not measured on the real setup, and results are stated as
success averaged over this uncertainty box, not as the probability of success on a particular robot.

| Key | Perturbation | Nominal | Range | How it is applied | Source of the choice |
|---|---|---|---|---|---|
| `table_dz` | Table height | 0 | ±3 mm | `table` body and the sheet moved in z; the arm base stays. Stands for the fingertip-vs-surface height error at the scoop: arm kinematic error, sag, finger geometry, table flatness | literature: supported |
| `aim` | Aiming / placement error | ±2 mm random | ±8 mm | the planner puts the fingertip this far further out (+) or in (−); replaces the task's ±2 mm | literature: supported; range our choice |
| `mu_tip_table` | Fingertip–table friction | 0.3 | 0.2–0.6 | the scene's four fingertip–table contact pairs | literature: partly supported |
| `mu_paper_table` | Paper–table friction | 0.4 | 0.2–0.6 | table geom gets priority 2 with this friction and the paper's solref | kept by choice (no literature) |
| `mu_tip_paper` | Finger–paper friction | 0.4 | 0.2–0.6 | the paper's `flex_friction` (all gripper–paper contacts) | kept by choice (literature: not supported) |
| `young` | Sheet stiffness | 4 GPa | 2–6 GPa | `flex_bending` scaled by young / 4 GPa | literature: supported |
| `kp_scale` | Servo kp | ×1 | ±30 % | arm servo kp × s; kv unchanged | literature: partly supported; range our choice |
| `nudge_mm` | Sheet nudged during the close | 0 | 0–4 mm free slide | horizontal velocity kick on the sheet at a random time in the first 40 % of the close | literature: supported |
| `f_scale` | Force estimate: effort scale error | 0 | ±10 % | see below | sensor error budget (assumed) |
| `f_grav` | Force estimate: gravity-model error | 0 | ±5 % | see below | sensor error budget (assumed) |

**Dropped from the v1 set,** held at their nominal values (not zero): hinge stiffness ×1, joint
friction loss 0.1 N·m, joint noise 0, latency 0, gripper closed command −2 mm, push during the lift 0.
The literature review found no support for varying them
([`literature_controllers_perturbations.md`](literature_controllers_perturbations.md) §3–4).

**Force-estimate error.** All controllers that read a force use the effort signal (the servo's
`actuator_force`, like the real arm's effort reading). In the simulator that reading is exact and
excludes gravity, which the model compensates separately. A real motor's reading carries the gravity
load, and the estimate subtracts a gravity model. With `f_scale` = s and `f_grav` = g, the reading
becomes (1 + s)·(servo torque + gravity torque) and the subtracted model (1 + g)·(gravity torque). The
estimate is then off by a scale error and by a bias of roughly (g − s) times the gravity torque. At the
press pose the gravity torques are about 0.6, 6.8 and 1.7 N·m on joints 2–4, and 0.1 N·m of joint
error is 0.3–0.5 N at the fingertip, so ±5 % gravity error is about 1–1.5 N. Both are drawn once per
episode, like a calibration error; there is no taring. C0 and C1 don't read the estimate; C2, C3 and
C4 with k_i > 0 do.

### Independence from v1

The v2 protocol is set without using v1's results:

| Item | v2 choice | Why it is independent |
|---|---|---|
| Force-target grids (C3, C4) | the same for both: F_n* ∈ {2, 4, 6, 8, 10, 12} N | anchored on the Stage 0 nominal press (median peak 8.3 N, measured before any controller comparison): 0.25× to 1.5× of it in 2 N steps. Not extended from v1's tuning result |
| Other grid dimensions | as designed before v1 ran | design choices, not results |
| Seeds | every block offset by 5,000,000 from v1 | no episode is shared with v1 |
| Test set | one set of 400 episodes per controller | v1's second "fresh" set existed only because v1 picked a gain after seeing its test seeds |
| Force signal | effort throughout | the real arm's reading |
| Best controller (the bar for Stage 2 v2) | decided from v2's test set only | |

Two choices were made by the user after v1 and are kept as design decisions about realism, not tuned
values: finger–paper friction stays in the set, and the aim range is ±8 mm.

### Seeds

| Use | Block |
|---|---|
| Nominal check | 5,007,000 + |
| Tuning (each controller its own sub-block) | 5,100,000 + 10,000·index |
| One-at-a-time sweeps | 5,200,000 + |
| Test set | 5,300,000 – 5,300,399 |

Sheet placement (shift and yaw) also comes from the episode seed, so every controller sees the same
placements and perturbations on each seed.

## Setup

### Controllers

Unchanged from v1. All five are outer loops at 50 Hz that output the six joint setpoints. The gripper
setpoint is the reference's for all of them (one actuator moves both fingers). Measurements come only
through `ScoopEnv.sense()`: measured joint positions, velocities, and the force estimate at `ee_site`
(effort signal, with the error above).

| | Controller | Output |
|---|---|---|
| C0 | the scripted joint reference (the Stage 0 baseline) | q_cmd = q_ref |
| C1 | Cartesian DLS differential IK on the reference's FK pose (position and orientation, rotation rows scaled by 0.2 m) | q_cmd = q + K·J⁺(x_ref − x(q)) |
| C2 | Cartesian admittance M·δ̈ + D·δ̇ + K·δ = F_ext on the position, δ added to C1's target | as C1 |
| C3 | hybrid force/position: along the table normal D·δż = F_z − F_n* (no stiffness, δz bounded to −8 … +15 mm and held after the close); x, y and orientation by C1 | as C1 |
| C4 | setpoint-offset force: q_cmd = q_ref′ + w(t)·Kp⁻¹·Jpᵀ·[0, 0, −f_cmd], with q_ref′ the reference raised by (1 − press_frac) of the 11 mm press and f_cmd = F_n* + k_i·∫(F_n* − F̂_z) | joint offset |

Shared rules for the force estimate, as in v1: used only in the contact window (middle of the
descent to the end of the close), low-passed with τ = 50 ms, and C2 applies a dead band. Nothing
regulates the grip.

### Gain tuning

Staged search on REALISTIC v2, the same procedure as v1:
- **Rounds:** every setting gets 5 episodes, the best 10 get 10 more, the best 3 get 50 more (65 in
  total). Each round uses new seeds; every setting in a round sees the same seeds.
- **Ranking:** success rate, then grip on the weaker finger, then lower peak fingertip–table force.
- **Order:** C1 first. C2 and C3 use C1's tuned K and λ, C4 its λ.

| Controller | Grid | Settings |
|---|---|---|
| C0 | none (the reference) | — |
| C1 | K ∈ {0.5, 0.75, 1, 1.25, 1.5, 2} × λ ∈ {0.003, 0.01, 0.03, 0.06} m | 24 |
| C2 | K_adm ∈ {500, 2000, 8000} N/m × axes {z, xyz} × dead band {0.5, 1.5} N × ω_n ∈ {6, 15} rad/s, ζ = 1 | 24 |
| C3 | F_n* ∈ {2, 4, 6, 8, 10, 12} N × D ∈ {100, 300, 1000} N·s/m × start {descent, close} | 36 |
| C4 | F_n* ∈ {2, 4, 6, 8, 10, 12} N × press_frac ∈ {0, 0.5, 1} × k_i ∈ {0, 2} /s | 36 |

About 1,600 tuning episodes in total.

### Evaluation

| Test | What | Episodes |
|---|---|---|
| Nominal check | C0 over 100 seeds, tuned C1–C4 over 20, no perturbation | 180 |
| **Test set (headline)** | every v2 perturbation at once, the tuned gains, same seeds for every controller | 400 per controller |
| One at a time | each v2 perturbation alone over levels past its range, 20 seeds per level, every controller | about 7,000 |

One-at-a-time levels: table −6 … +6 mm; aim −14 … +17 mm; the three frictions 0.1–1.0, 0.1–0.8 and
0.15–0.6; Young's modulus 1–8 GPa; kp ×0.4–1.6; nudge 0–30 mm; f_scale −30 … +30 %; f_grav −15 … +15 %.

**Reported:** success with 95 % Wilson intervals, split into scooped, clamped and lifted; grip margin;
peak fingertip–table force; safety (non-finger table contact, self-collision, saturation, instability);
success by factor bin; paired McNemar tests between controllers on the same episodes. The best
controller is the one with the highest test-set success; where intervals overlap, the paired test
decides whether the difference counts.

## Results

Not run yet.

## Commands

```bash
S=trossen_arm_mujoco/scripts/stage1_v2.py
.venv/bin/python $S check                  # nominal check
.venv/bin/python $S tune --ctrl C1         # then: tune --ctrl C2 C3 C4
.venv/bin/python $S combined               # the 400-episode test set
.venv/bin/python $S oat                    # one at a time
.venv/bin/python $S report                 # summary.json and the figures
```
