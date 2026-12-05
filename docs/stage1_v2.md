# Stage 1, REALISTIC protocol (v2): controller-only test of C0–C4

**Branch:** `mj4` · **Protocol agreed:** 4 Dec 2026 · **Status:** complete (4 Dec 2026, commit 251175d); success checks audited 5 Dec 2026 (below)
**Code:** [`scoop_env.py`](../trossen_arm_mujoco/scoop_env.py) (perturbation hooks, force-estimate error),
[`src/scoop_controllers.py`](../trossen_arm_mujoco/src/scoop_controllers.py) (C0–C4),
[`scripts/stage1_v2.py`](../trossen_arm_mujoco/scripts/stage1_v2.py) (v2 settings on top of
[`scripts/stage1.py`](../trossen_arm_mujoco/scripts/stage1.py)),
[`scripts/stage1_v2_audit.py`](../trossen_arm_mujoco/scripts/stage1_v2_audit.py) (audit of the success checks)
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

Run 4 Dec 2026, 15:55–18:11, with `results/stage1_v2_chain.sh` (log `results/stage1_v2/run.log`),
sharing the machine with a v1 PPO run. Before it: the v1 regression check reproduced 36/36 stored
v1 episodes, and the training and test samplers draw the same distribution.

### Summary

> **Read with the audit below.** The success checks mislabel some episodes. Re-scored geometrically,
> **C4 (99.5 %) is significantly better than C3 (96.2 %)**, and both stay about 35 points above C0–C2
> (61–64 %). The numbers in this section are the stored checks, as run on 4 Dec.

- **The two force controllers are tied, and both are about 30 points better than the others.**
  Test set (400 episodes each): **C3 92.0 %**, C4 90.3 %, C1 62.8 %, C2 61.0 %, C0 59.3 %. On the same
  episodes, 25 succeeded only with C3 and 18 only with C4 (paired p = 0.36). The bar for Stage 2 v2 is
  C3 at 92.0 %, with C4 statistically equivalent.
- **C3 is unaffected by force-estimate error; C4 is not.** One at a time, C3 holds 100 % across
  ±30 % effort scale error and ±15 % gravity-model error. C4's tuned integral term reads the estimate,
  and C4 drops to 75–80 % at −10 % and +20–30 % scale error, and to 60–65 % at −10 to −15 % gravity
  error. On a real arm with an imperfect effort reading, C3 is the safer of the two.
- **Table height still separates the controllers.** C3 succeeds 95–100 % from −6 to +6 mm. C4 drops
  to 60–85 % below −2 mm and to 50–60 % at +4 to +6 mm. C0–C2 fail every episode from −2 mm down.
- **Position-only control gains little.** C1 and C2 tuned to their stiffest, most-tracking settings
  and stay within 4 points of C0.

### Tuning

| Controller | Tuned gains | Success, last round (65 episodes) | Runner-ups (65 episodes) |
|---|---|---|---|
| C1 | K = 2.0, λ = 0.03 m | 0.62 | λ = 0.01 and 0.003, both 0.62 |
| C2 | K_adm 8000 N/m, z axis, dead band 0.5 N, ω_n 15 rad/s (on C1's K, λ) | 0.58 | two other 8000 N/m settings, both 0.58 |
| C3 | **F_n* = 10 N**, damping 1000 N·s/m, from the descent | **0.97** | 10 N from the close 0.95; 8 N from the descent 0.91 |
| C4 | F_n* = 8 N, full press, **k_i = 2** | 0.95 | 10 N and 12 N with k_i = 0, both 0.92 |

- **C1 and C2:** every C1 setting with K = 2 tied; the ranking came down to grip. C2 picked the stiffest
  admittance, as in v1: yielding to the force lifts the fingertip.
- **C3:** 10 N sits inside the grid (2–12 N), so the grid covers its optimum. Heavy damping and an
  early start won.
- **C4:** the k_i = 2 setting led the k_i = 0 settings by 2 episodes of 65. The one-at-a-time sweeps
  show that choice costs it under force-estimate error (below).

### Test set: all perturbations together

| Controller | Success | 95 % CI | scooped / clamped / lifted | Grip margin, median | Peak fingertip–table force, median (max) |
|---|---|---|---|---|---|
| **C3** | **368/400 (92.0 %)** | 88.9–94.3 | 393 / 374 / 392 | 0.080 N | 11.6 (15.6) N |
| C4 | 361/400 (90.3 %) | 86.9–92.8 | 380 / 378 / 398 | 0.104 N | 10.9 (13.4) N |
| C1 | 251/400 (62.8 %) | 57.9–67.3 | 344 / 252 / 312 | 0.079 N | 10.4 (15.6) N |
| C2 | 244/400 (61.0 %) | 56.1–65.7 | 334 / 244 / 314 | 0.077 N | 10.3 (15.4) N |
| C0 | 237/400 (59.3 %) | 54.4–64.0 | 338 / 242 / 316 | 0.078 N | 8.5 (11.7) N |

Paired comparisons (episodes where only one of the two succeeded): C3 vs C4 25 / 18, p = 0.36;
C4 vs C1 138 / 28, p < 0.001; C1 vs C0 23 / 9, p = 0.02.

- **Failure modes:** C0–C2 mostly scoop but don't clamp (about 340 scooped, 245 clamped). C3's misses
  are clamps (374 clamped), C4's are scoops (380 scooped).
- **Safety:** across all 2,000 test episodes, no controller touched the table with a non-finger link,
  collided with itself, saturated a servo or went unstable.
- **Nominal check:** C0 100/100, tuned C1–C4 20/20 each; the paper–table friction hook at its nominal
  value also 20/20.

### One at a time

Each perturbation alone, 20 seeds per level (5,200,000–5,200,019), success in %. Levels go past the
REALISTIC v2 ranges to find where each controller breaks.

| Perturbation (v2 range) | Level | C0 | C1 | C2 | C3 | C4 |
|---|---|---|---|---|---|---|
| Table height (±3 mm) | −6 … −2 mm | 0 | 0 | 0 | **100** | 60–85 |
| | +4 / +6 mm | 70 / 45 | 100 / 100 | 100 / 95 | 100 / 100 | 50 / 60 |
| Aim (±8 mm) | +14 / +17 mm (outward) | 0 / 0 | 0 / 0 | 0 / 0 | 100 / 100 | 100 / 100 |
| Servo kp (±30 %) | ×0.4 / ×0.55 / ×0.7 | 100 | 100 | 100 | 70 / 100 / 100 | 75 / 45 / 70 |
| Finger–paper friction (0.2–0.6) | 0.15 / 0.2 / 0.25 | 0 / 15 / 40 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 50 | 0 / 85 / 85 |
| | 0.6 | 5 | 20 | 20 | 100 | 100 |
| Sheet stiffness (2–6 GPa) | 1 / 8 GPa | 100 / 100 | 100 / 100 | 100 / 100 | 50 / 100 | 0 / 80 |
| Fingertip–table friction (0.2–0.6) | 0.1–1.0 | 100 | 100 | 100 | 100 | 90–100 |
| Paper–table friction (0.2–0.6) | 0.1 | 100 | 80 | 80 | 95 | 100 |
| Nudge (0–4 mm) | up to 30 mm | 100 | 100 | 100 | 100 | 90–100 |
| Effort scale error (±10 %) | −10 / +20 / +30 % | 100 | 100 | 100 | **100** | 80 / 75 / 75 |
| Gravity-model error (±5 %) | −15 / −10 % | 100 | 100 | 100 | **100** | 65 / 60 |

C0 and C1 don't read the force estimate, so the two force-error rows can't affect them; C2 reads it
but, at its tuned stiffness, isn't affected. Figures: `docs/figures/stage1_v2/oat_success.png` and
`combined_success.png`; numbers in `results/stage1_v2/summary.json`.

### Audit of the success checks (5 Dec)

**Why.** The failure videos (`stage1_v2_videos.py`) showed episodes labelled wrongly in both
directions:
- **False scoops.** In C0–C2 the tip slides over the *top* of the sheet, yet the check credits a scoop.
  The tip sinks past the sheet's mid-plane, the contact normal flips, and the "under the sheet" test
  (force > 5 mN, normal z < −0.3, for 0.05 s) passes.
- **False failures.** In C3 and C4, good scoop-and-clamp grasps are labelled failures. Either the tip
  was under the sheet with less than 5 mN, or the anchor fingertip slid *through* the sheet during the
  close. The pass-through is a limit of the flex contact model (1 mm radius, 14.3 mm mesh). Halving the
  timestep to 1 ms didn't remove it.

**How.** [`stage1_v2_audit.py`](../trossen_arm_mujoco/scripts/stage1_v2_audit.py) replays all 2,000
test episodes; every replay reproduced its stored checks. It re-scores each episode from geometry
instead of contact normals:
- **Side of the sheet:** which side each finger is on, relative to the sheet's top face as it bends.
- **Scooped:** the tip touches the underside for ≥ 0.05 s.
- **Clamped:** the fingers are on opposite sides for ≥ 80 % of the hold.
- **Lifted:** the whole sheet is above the table, with no sheet–table contact, the sheet stays with
  the gripper, and the fingers (not the housing) carry it.
- **Skewered:** a finger deeper than 1.5 mm for over half of the hold.
- **Pass-through:** a fingertip centre crosses the sheet more than 3 mm inside its edge and goes
  ≥ 1 mm beyond it.

Every label is also computed at three thresholds each, giving 243 combinations.

**Pass-through rule**, decided before the run:
- **Headline:** an anchor pass-through still counts as a success if the rest of the grasp succeeds.
  With real paper the anchor would have stayed on top and pressed the sheet into the same grasp.
- **Strict:** any pass-through fails.
- A distal tip pushed through the sheet is never a scoop.

**One change after the run.** A flag for "underside contact within 0.2 s of a deep tip contact" was
meant to catch the tip pushing through the sheet. In 8 of 8 flagged episodes reviewed visually, it was
the sheet's edge riding up over the tip's wedge. It no longer fails the scoop and is reported only.
Before this change C0–C2 read 52–54 %; the order of C4/C3 over C0–C2 was the same.

| Controller | Stored | Audited (headline, 95 % CI) | Range over 243 threshold settings | Strict |
|---|---|---|---|---|
| **C4** | 90.2 % | **99.5 %** (98.2–99.9) | 87.2–99.5 % | 84.0 % |
| C3 | 92.0 % | 96.2 % (93.9–97.7) | 79.0–98.0 % | 75.2 % |
| C0 | 59.2 % | 64.2 % (59.4–68.8) | 58.2–64.8 % | 47.0 % |
| C2 | 61.0 % | 62.0 % (57.2–66.6) | 53.2–64.2 % | 42.2 % |
| C1 | 62.8 % | 61.0 % (56.1–65.7) | 53.0–64.8 % | 44.0 % |

The stored percentages are 400-episode rates; C4's 361/400 is 90.25 %, shown as 90.3 % in the tables
above.

- **C4 overtakes C3.**

  | Scoring | Only C3 succeeds | Only C4 succeeds | Paired p |
  |---|---|---|---|
  | Headline | 0 | 13 | 0.0002 |
  | Strict | 16 | 51 | 2 × 10⁻⁵ |

  37 of C4's stored failures are good grasps:
  - 20 had the tip under the sheet with less than 5 mN;
  - 17 were anchor pass-throughs.
- **C3/C4 against C0–C2 is unchanged:** p < 10⁻²⁶ under every scoring.
- **The C0–C2 false scoops are real but rarely decide success.** 84–94 stored scoops per controller
  are not confirmed. Nearly all of those episodes fail the clamp or lift anyway, so the rates move by
  under 5 points.
- **The order among C0–C2 is not stable.** C1 and C2 swap between headline and strict, and none of
  the differences is clearly significant.
- **Anchor pass-through is common:** 62–85 episodes per controller (16–21 %). This is why strict is
  lower everywhere.
- **Likely remaining bias against C0–C3.** The 1.5 mm skewer threshold catches some firm clamps
  (they read 0 at 2 mm), and the 0.05 s underside minimum rejects some short scoops. With a 2 mm
  threshold and no minimum, the counts are C0 260, C1 263, C2 261, C3 392, C4 398 of 400. The ranking
  is unchanged.
- **Not audited:** the one-at-a-time sweeps and the tuning rounds. They use the stored checks.

Outputs are in `results/stage1_v2/audit/`:
- `report.md` and `report.json`;
- `clips/`: 40 blind clips to label in `clips/labels.csv`, with the answer key in `clips_key.json`.

### What this means for Stage 2 v2

- **Under the audit, the bar is C4, 99.5 %** (strict: C4, 84.0 %). It was planned as C3, 92.0 %, under
  the stored checks. Stage 2 v2 reports all three scorings.
- The bar under the stored checks is **C3, 92.0 %** on the test set.
- B (residual on C4) and C (residual on C3) start from bases that are already near the bar; A and D
  start about 30 points below it.
- E's warm start clones C0, which succeeds about 55–59 % on this distribution, so E's gate can't be
  the 90 % on REALISTIC v2 that `stage2_v2.md` specified (see there).

## Commands

```bash
S=trossen_arm_mujoco/scripts/stage1_v2.py
.venv/bin/python $S check                  # nominal check
.venv/bin/python $S tune --ctrl C1         # then: tune --ctrl C2 C3 C4
.venv/bin/python $S combined               # the 400-episode test set
.venv/bin/python $S oat                    # one at a time
.venv/bin/python $S report                 # summary.json and the figures
A=trossen_arm_mujoco/scripts/stage1_v2_audit.py
.venv/bin/python $A run --workers 24       # replay and re-score the test set (about 50 min)
.venv/bin/python $A report                 # report.md / report.json
.venv/bin/python $A clips --n 8            # blind clips for hand labelling
.venv/bin/python trossen_arm_mujoco/scripts/stage1_v2_videos.py   # each controller's typical failure
```
