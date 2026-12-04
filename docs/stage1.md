# Stage 1: controller-only test of C0–C4 under perturbation

**Branch:** `mj4` · **Plan:** [`scoop_task_plan.md`](scoop_task_plan.md) §4.2 and §4.6 stage 1 ·
**Environment:** [Stage 0](stage0.md) · **Task:** [`config/scoop_task.json`](../trossen_arm_mujoco/config/scoop_task.json)
**Code:** [`scoop_env.py`](../trossen_arm_mujoco/scoop_env.py) (perturbation hooks),
[`src/scoop_controllers.py`](../trossen_arm_mujoco/src/scoop_controllers.py) (C0–C4),
[`scripts/stage1.py`](../trossen_arm_mujoco/scripts/stage1.py) (tuning, sweeps, report)
**Data:** `results/stage1/` (`tuned_gains.json`, `check_summary.json`, `summary.json`,
`supplementary_C3_fn9.json`; per-episode rows in `*.jsonl`)

No learning in this stage. Each controller follows the scripted reference with its own outer loop
and sends joint position setpoints only. The world is perturbed at reset without telling the
planner.

## Result

- **The most robust controllers are force control through setpoints: C4 as tuned, and C3 with a
  higher force target.** All perturbations drawn at once over the agreed ranges (200 episodes each,
  same seeds): **C4 92 %** (183/200), C3 72 %, C1 58 %, C2 57 %, C0 56 %. C3 with F_n* = 9 N (its
  tuning runner-up; the moderate tuning set couldn't separate its gains) reaches 94.5 % on the same
  seeds and **92 % vs C4's 90 % on 200 fresh seeds**, a statistical tie. One at a time, C3 at 9 N
  is the broadest: it succeeds 20/20 at every table offset from −6 to +6 mm, every aim error and
  every kp level tested.
- **Why: the scoop depends on how deep the arm presses, and the nominal press has only 1–2 mm of
  margin.** The compliant hinge is so soft that the fingertip bends by geometry, with almost no
  force. With the table 2 mm lower, C0–C2 bend the tip only about 40° and fail every time. C3 and
  C4 both press deeper when the table is lower: C3 by moving down until the gripper carries its
  target force, C4 through a fixed 4 N setpoint offset on top of the full reference press. Table
  height accounts for most of C0–C2's failures in the combined set (0/38 below −2 mm for C0).
- **C1 and C2 add little over C0.** Cartesian tracking of a correct reference behaves like the
  joint servo. Admittance tuned itself to the stiffest setting (8000 N/m), because yielding
  reduces the press, the opposite of what this task needs.
- **Each force controller has its own weakness.** C3's force estimate assumes the nominal kp: at
  F_n* = 3 N a servo 45 % softer than modelled makes it back off and fail (0/20). F_n* = 9 N
  tolerates kp ×0.4–1.6. C4 is open loop, so it never acts on a wrong reading, but it over-presses
  a raised table (+2 mm: 45 %). Both fail when finger–paper friction is 0.15 (as all controllers
  do). C3 at 9 N also loses at 0.2–0.25 (60 %), where C4 holds 85–100 %.
- **Most perturbations don't matter one at a time.** Hinge stiffness up to ×4, fingertip–table
  friction 0.1–1.0, paper–table friction ≥ 0.2, sheet stiffness 1–8 GPa, joint friction up to
  0.4 N·m, joint noise up to 4 mrad, latency up to 160 ms, closed command −0.5 to −4 mm, a 30 mm
  nudge and a 40 N push all leave every controller at ≥ 90 %.
- Nominal: C0 still succeeds **100/100** with the hooks in place, and every tuned controller 20/20.
  No controller made a non-finger link touch the table, collided with itself, saturated a servo or
  went unstable in any combined episode.

**Recommendation for Stage 2:** carry C3 with F_n* ≈ 9 N from the close and C4 (F_n* = 4 N, full
press, open loop) forward as the controllers to put PPO on top of. Which one transfers depends on
the real arm's force signal: C4 needs only a kp estimate, C3 needs a calibrated estimate. Before
that, consider giving the task's reference 1–2 mm more press (or a scripted downward search),
since much of what the force controllers buy here is press depth.

**Update (addendum below):** with both retuned on the realistic ranges, C3 (F_n* 9 N from the
close) beats C4 by about 4 points, 95 % against 90.5 % (paired p ≈ 0.009 on effort, 0.002 on
tracking error). The tuning ranges caused the change, not the force signal: C3 picks the same gains
on both signals.

## Setup

### Perturbation hooks

`ScoopEnv.reset(seed, options={"perturb": {...}})` plans the reference on the nominal world first,
then applies the perturbations, so the planner never knows about them. Every model array a hook
touches is restored at the next reset. A missing key means nominal, and with no perturbation the
baseline is unchanged: **C0 succeeds 100/100** at nominal (`check`). Random parts (noise,
disturbance timing and direction) come from a generator seeded by the episode seed, so every
controller sees the same draws.

| # | Key | How it is applied | Nominal | Agreed range |
|---|---|---|---|---|
| 1 | `table_dz` | `table` body moved in z, the sheet's vertices with it (the arm base stays) | 0 | ±3 mm |
| 2 | `aim` | replaces the task's ±2 mm random aim: the planner puts the fingertip this far further out (+) or in (−) | ±2 mm random | ±2 → ±8 mm |
| 3 | `hinge_scale` | `right_finger_joint` stiffness × s (0.0036 N·m/rad nominal) | 1 | ×1–×2 |
| 4a | `mu_tip_table` | sliding friction of the scene's four fingertip–table contact pairs | 0.3 | 0.2–0.6 |
| 4b | `mu_paper_table` | the table geom gets priority 2, this friction and the paper's solref (0.004 s), so paper–table contacts use it (see below) | 0.4 | 0.2–0.6 |
| 4c | `mu_tip_paper` | the paper's `flex_friction`; the paper has priority 1, so this sets every gripper–paper contact (compliant tip, its proximal part and the rigid finger) | 0.4 | 0.2–0.6 |
| 5 | `young` | `flex_bending` scaled by young / 4 GPa. Bending stiffness is linear in Young's modulus: recompiling through MjSpec at 2 GPa gives exactly half of every entry, so no rebuild is needed | 4 GPa | 2–6 GPa |
| 6 | `kp_scale` | arm servo kp × s (`gainprm` and `biasprm`); kv unchanged. The force estimate keeps the nominal kp | 1 | ±30 % |
| 7 | `frictionloss` | joint friction loss of the six arm joints | 0.1 N·m | 0.05–0.2 N·m |
| 8a | `q_noise` | Gaussian noise on the joint positions that controllers and the force estimate read through `sense()`, drawn once per 20 ms step | 0 | ~0.5 mrad |
| 8b | `latency` | the servo receives the command sent this many control steps earlier | 0 | 1–3 steps (20–60 ms) |
| 9 | `closed_m` | gripper closing profile rescaled to end at this command; the actuator's lower control limit is widened to allow it | −2 mm | −1 to −3 mm |
| 10a | `nudge_mm` | at a random time in the first 40 % of the close, every sheet vertex gets a horizontal velocity kick, in a random direction, that would slide a free sheet this far on the nominal paper–table friction | 0 | (not fixed) |
| 10b | `push_n` | force of this size in a random 3-D direction on `link_6` for 0.3 s at a random time in the lift | 0 | 2–5 N |

**Paper–table vs finger–paper friction.** The paper's `priority="1"` makes its friction (0.4) and
solref win in every paper contact, so changing `flex_friction` alone would move paper–table and
finger–paper friction together. To separate them, 4b gives the table geom a higher priority with
the paper's solref and solimp, so paper–table contacts take the table's friction while
gripper–paper contacts keep the paper's (4c). The fingertip–table contacts are explicit pairs and
stay unaffected. The side effect: any other gripper part that touches the bare table also gets this
friction (instead of 1.0) and the stiffer solref. At the nominal 0.4 this hook still gives 20/20,
but the median grip drops from 0.100 to 0.084 N, so 4b's curve includes that small offset.

**The agreed ranges are mild for this task one at a time.** Within them almost nothing fails on its
own (only table −2 to −3 mm and friction at the ends of 4c), so the one-at-a-time sweeps extend
past them to find each controller's breaking point. The figures shade the agreed range. A nudge
of 30 mm free slide moves the pinned sheet's centroid by only 4 mm, and a 25 N push on `link_6`
moves the gripper 13 mm without dropping the sheet. Together, the agreed ranges do separate the
controllers (C0 succeeds 56 %, C4 92 %).

### Controllers

All five are outer loops at 50 Hz that output the six joint setpoints. The gripper setpoint is the
reference's for all of them (one actuator moves both fingers). Measurements come only through
`ScoopEnv.sense()`: the measured joint positions (with noise when perturbed), velocities, and the
tracking-error force estimate at `ee_site`. The estimate uses the nominal kp.

| | Controller | Output |
|---|---|---|
| C0 | the scripted joint reference (the Stage 0 baseline) | q_cmd = q_ref |
| C1 | Cartesian DLS differential IK on the reference's FK pose (position and orientation, rotation rows scaled by 0.2 m) | q_cmd = q + K·J⁺(x_ref − x(q)) |
| C2 | Cartesian admittance M·δ̈ + D·δ̇ + K·δ = F_ext on the position, δ added to C1's target | as C1 |
| C3 | hybrid force/position: along the table normal D·δż = F_z − F_n* (no stiffness, δz bounded to −8 … +15 mm and held after the close); x, y and orientation by C1 | as C1 |
| C4 | setpoint-offset force: q_cmd = q_ref′ + w(t)·Kp⁻¹·Jpᵀ·[0, 0, −f_cmd], with q_ref′ the reference raised by (1 − press_frac) of the 11 mm press and f_cmd = F_n* + k_i·∫(F_n* − F̂_z) | joint offset |

Shared rules for the force estimate, which is accurate while pressing (±0.4 N), noisy while moving
(±1–2 N) and blind to the 0.1 N grip:

- It is used only in the **contact window**, from the middle of the descent to the end of the
  close. C2's force input is zero outside it, so δ relaxes back. C3 holds δz from the end of the
  close. C4's offset ramps in over the second half of the descent and out over the first 0.5 s of
  the lift.
- It is low-passed (τ = 50 ms) everywhere it is used. C2 also applies a dead band to it.
- Nothing regulates the grip. The gripper follows the reference, as in C0.

### Gain tuning

Each controller's gains were searched under the **combined moderate set** (all perturbations at
once: table ±1.5 mm, aim ±3 mm, hinge ×1–1.5, the frictions 0.25–0.5, Young's modulus 3–5 GPa, kp
±15 %, friction loss 0.07–0.15 N·m, noise 0.25 mrad, latency 0–1 step, closed −1.5 to −2.5 mm,
nudge 0–2 mm, push 0–3 N). On this set C0 succeeds 85 % and C1 88 %. The rounds are staged like
the pose sweep, with new placements and perturbation draws each round: every setting gets
5 episodes, the best 10 get 10 more, the best 3 get 50 more. Settings are ranked by success, then
grip on the weaker finger, then a lower peak fingertip–table force. C1 was tuned first; C2 and C3
use its K and λ, and C4 its λ.

| Controller | Grid (settings) | Tuned gains | Success, 65 moderate episodes | Grip, weaker finger |
|---|---|---|---|---|
| C1 | K ∈ {0.5, 0.75, 1, 1.25, 1.5, 2} × λ ∈ {0.003, 0.01, 0.03, 0.06} m (24) | K = 1.5, λ = 0.003 m | 59/65 (91 %) | 0.093 N |
| C2 | K_adm ∈ {500, 2000, 8000} N/m × axes {z, xyz} × dead band {0.5, 1.5} N × ω_n ∈ {6, 15} rad/s, ζ = 1 (24) | 8000 N/m, xyz, 1.5 N, ω_n = 6 rad/s | 60/65 (92 %) | 0.092 N |
| C3 | F_n* ∈ {3, 4.5, 6, 7.5, 9} N × D ∈ {100, 300, 1000} N·s/m × start {descent, close} (30) | F_n* = 3 N, D = 1000 N·s/m, from the descent | 65/65 (100 %) | 0.116 N |
| C4 | F_n* ∈ {2, 4, 6, 8} N × press_frac ∈ {0, 0.5, 1} × k_i ∈ {0, 2} /s (24) | F_n* = 4 N, press_frac = 1, k_i = 0 | 65/65 (100 %) | 0.148 N |

- **C1:** the moderate set barely separates the settings (80–100 % after 5 episodes, 93 % for the
  best 10 after 15).
- **C2:** the soft settings are the worst (500 N/m: 47–67 % after 15 episodes). Compliance lets
  the fingertip rise, so the stiffest setting wins and C2 behaves like C1.
- **C3:** all 30 settings went 5/5 in round 1. The grip margin decided the ranking: F_n* = 3 N
  holds the sheet with more force (0.116 N) but, as the realistic set shows, it is the setting
  most exposed to a kp error. The round-3 runner-up, F_n* = 9 N from the close (65/65, grip
  0.102 N), is the more robust one; see the combined section.
- **C4:** without the reference press (press_frac 0) it fails every time: the open-loop offset
  alone doesn't bend the tip. Every full-press setting but one (2 N with k_i = 2: 4/5) went 5/5. The
  integral term made little difference, and the simplest setting (k_i = 0) won on grip.

No tuned controller lowered the peak fingertip–table force below C0's (medians of 8–10 N in
every case; see the combined table).

## One perturbation at a time

Each perturbation is swept over its levels on the same 20 seeds for every controller and every
level (seeds 200000–200019; sheet placement randomized as in the task). The **tolerance** is the
furthest level from nominal, on each side, up to which every level still succeeds ≥ 90 % (18/20).

![One-at-a-time success](figures/stage1/oat_success.png)

Tolerance (the range of levels around nominal where every level is ≥ 90 %). The tested levels
are in the figure, and a bound equal to the last level tested means the controller never fell
below 90 %:

| Perturbation (agreed range) | C0 | C1 | C2 | C3 | C4 | C3, F_n* = 9 N |
|---|---|---|---|---|---|---|
| 1 Table height (±3 mm) | −1 … +2 mm | −1 … +6 | −1 … +4 | −3 … +6 | **−4** … 0 | **−6 … +6** |
| 2 Aiming error (±8 mm) | −14 … +11 mm | −14 … +11 | −14 … +11 | −14 … +17 | −14 … +17 | −14 … +17 |
| 3 Hinge stiffness (×1–2) | ×4 | ×4 | ×4 | ×4 | ×4 | |
| 4a Fingertip–table friction (0.2–0.6) | 0.1 … 1.0 | 0.1 … 1.0 | 0.1 … 1.0 | 0.1 … 1.0 | 0.1 … 1.0 | |
| 4b Paper–table friction (0.2–0.6) | 0.1 … 0.8 | 0.1 … 0.8 | 0.1 … 0.8 | 0.1 … 0.8 | 0.1 … 0.8 | |
| 4c Finger–paper friction (0.2–0.6) | 0.3 … 0.5 | 0.3 … 0.5 | 0.3 … 0.5 | 0.3 … 0.6 | **0.25** … 0.6 | 0.3 … 0.6 |
| 5 Sheet Young's modulus (2–6 GPa) | 1 … 8 GPa | 1 … 8 | 1 … 8 | 1 … 8 | 1 … 8 | |
| 6 Servo kp (±30 %) | ×0.4 … 1.6 | ×0.4 … 1.6 | ×0.4 … 1.6 | **×0.7** … 1.6 | ×0.4 … 1.6 | ×0.4 … 1.6 |
| 7 Joint friction loss (0.05–0.2 N·m) | 0.4 N·m | 0.4 | 0.4 | 0.4 | 0.4 | |
| 8a Joint noise (0.5 mrad) | 4 mrad | 4 | 4 | 4 | 4 | |
| 8b Latency (20–60 ms) | 160 ms | 160 | 160 | 160 | 160 | |
| 9 Closed command (−1 to −3 mm) | −4 … −0.5 mm | same | same | same | same | |
| 10a Sheet nudge | 30 mm | 30 | 30 | 30 | 30 | |
| 10b Push in the lift (2–5 N) | 40 N | 40 | 40 | 40 | 40 | |

Success rates at the levels that separate the controllers (%, 20 episodes each):

| Level | C0 | C1 | C2 | C3 | C4 | C3, F_n* = 9 N |
|---|---|---|---|---|---|---|
| table −4 mm | 0 | 0 | 0 | 0 | 90 | 100 |
| table −3 mm | 0 | 0 | 0 | 100 | 100 | 100 |
| table −2 mm | 0 | 0 | 0 | 100 | 100 | 100 |
| table +2 mm | 100 | 100 | 100 | 100 | 45 | 100 |
| table +6 mm | 60 | 100 | 65 | 100 | 80 | 100 |
| aim +14 mm (outward) | 0 | 0 | 0 | 90 | 100 | 100 |
| kp ×0.55 | 100 | 100 | 100 | 0 | 100 | 100 |
| finger–paper friction 0.2 | 15 | 20 | 0 | 0 | 85 | 60 |
| finger–paper friction 0.6 | 0 | 5 | 0 | 100 | 100 | 100 |

The F_n* = 9 N column comes from a supplementary sweep of the four factors that separate the
controllers (`results/stage1/supplementary_C3_fn9.json`). Failure modes are distinct. A lowered
table or a too-slippery finger traps the sheet without scooping it (grip 0.002–0.03 N). A raised
table or an outward aim gives a sheet that is held but not clamped across the fingers (about
0.06 N). C3 at kp ×0.55 lifts off and never scoops.

### Why: depth, not force, sets the scoop

![Force and bend traces](figures/stage1/traces_table_height.png)

*One episode per controller at table −3, 0 and +3 mm (seed 200000). Top: true vertical force on
the gripper. Bottom: compliant fingertip bend.*

- **The fingertip bends by geometry.** The hinge is so soft (0.0036 N·m/rad) that a 50° bend
  needs only about 3 mN·m. Between touchdown and the start of the close, the vertical force on the
  gripper is about 0 N while the tip sits at 40–55°. How far the tip bends, and so whether it gets
  under the edge, is set by how deep the arm presses, not by a force. This is also why hinge
  stiffness up to ×4 barely matters for any controller.
- **The nominal press has 1–2 mm of margin.** With the table 2 mm lower, C0, C1 and C2 bend
  the tip only about 40°, the sheet ends up trapped (grip 0.002–0.03 N), and they fail every time.
- **C3 works as a downward contact search.** During the descent the estimated force stays below
  F_n*, so δz moves down at (F_n* − F̂_z)/D until the close starts loading the gripper, then
  rises back toward F_n*. This recovers the bend on a lower table down to −3 mm; deeper than that,
  the 3 mm/s search (F_n* = 3 N, D = 1000 N·s/m) runs out of time.
- **With F_n* = 9 N from the close, C3 regulates the close itself.** The close loads the gripper
  with 6–15 N depending on how deep it presses (top row). Holding 9 N moves the arm down on a
  lower table and up on a higher one, which covers −6 to +6 mm. F_n* = 3 N instead lifts the arm
  through the whole close (the falling orange line), which costs bend on a high table.
- **C4 adds depth.** The open-loop 4 N offset moves the setpoint 2.7 mm lower (and 2.2 mm along x,
  through the arm's coupled compliance) on top of the full reference press. That covers a table up
  to 4 mm lower. The cost is
  over-pressing when the table is higher (see the OAT table).
- **Under the large loads of the close, the force estimate is good but biased by kp.** C3 trusts
  it to hold F_n*: with the servo kp at ×0.55 the estimate reads 1/0.55 of the true force, C3
  backs off too far, and the scoop fails (0/20). At F_n* = 9 N the same bias still leaves it
  pressing (20/20 down to ×0.4). C4 uses the estimate only through k_i, which tuned to 0, so its
  push scales with the real kp but never acts on a wrong reading.

## All perturbations together

Every perturbation is drawn at once, uniformly within its range, on the same 200 seeds for every
controller (seeds 300000–300199 realistic, 310000–310199 moderate). **Realistic** = the agreed
ranges: table ±3 mm, aim ±5 mm, hinge ×1–2, each friction 0.2–0.6, Young's modulus 2–6 GPa, kp
±30 %, friction loss 0.05–0.2 N·m, noise 0.5 mrad, latency 1–3 steps, closed −1 to −3 mm, nudge
0–4 mm, push 2–5 N. **Moderate** = the tuning set above.

![Combined success](figures/stage1/combined_success.png)

**Realistic (agreed ranges):**

| Controller | Success | 95 % CI | lifted / scooped / clamped | grip margin, median (p10) | peak fingertip–table force, median (max) |
|---|---|---|---|---|---|
| C4 | **183/200** (92 %) | 87–95 % | 192 / 199 / 184 | 0.102 (0.066) N | 9.4 (11.6) N |
| C3 | 143/200 (72 %) | 65–77 % | 166 / 180 / 143 | 0.079 (0.060) N | 9.8 (13.1) N |
| C1 | 116/200 (58 %) | 51–65 % | 150 / 174 / 116 | 0.078 (0.060) N | 9.5 (13.0) N |
| C2 | 115/200 (58 %) | 51–64 % | 151 / 173 / 115 | 0.077 (0.059) N | 9.5 (13.0) N |
| C0 | 112/200 (56 %) | 49–63 % | 156 / 170 / 113 | 0.078 (0.060) N | 8.7 (11.4) N |
| *C3, F_n* = 9 N (supplementary)* | *189/200 (94.5 %)* | *90–97 %* | | *0.080 (0.062) N* | *9.5 (13.0) N* |

**Moderate (the tuning set):** C4 200/200, C3 198/200, C1 177/200, C0 170/200, C2 169/200.

**Fresh seeds (320000–320199, realistic):** C3 with F_n* = 9 N **184/200 (92 %, CI 87–95 %)**
vs C4 **179/200 (90 %, CI 84–93 %)**. The F_n* = 9 N setting was picked after seeing the
realistic seeds above, so this run is the fair comparison: the two are statistically tied.

Grip margin is the grip on the weaker finger above the 0.02 N threshold, over successful episodes.
Across all 2,600 combined episodes, no controller made a non-finger link touch the table, collided
with itself, saturated a servo or went unstable. σ_min stayed ≥ 0.044 m and the peak setpoint rate
≤ 1.46 rad/s.

What drives the failures (realistic set, success rate by bin of one factor, all others random):

| Factor bin | C0 | C3 | C4 |
|---|---|---|---|
| table −3 … −2 mm | 0 % | 53 % | 95 % |
| table −2 … −1 mm | 22 % | 57 % | 89 % |
| table +2 … +3 mm | 88 % | 88 % | 94 % |
| finger–paper friction 0.5–0.6 | 36 % | 36 % | 83 % |
| kp ×0.7–0.85 | 53 % | 49 % | 82 % |
| kp ×1.15–1.3 | 58 % | 92 % | 96 % |
| aim +2.5 … +5 mm | 40 % | 60 % | 89 % |

For C0 the lowered table is the dominant cause. For the protocol-tuned C3 it is the kp error,
which it can't see. C4's failures spread thinly over the softer-servo and high-friction corners.

**Same test with the servo's effort signal.** Another session reran the whole stage with
`actuator_force` as the force signal (the real arm's effort reading) instead of the tracking error,
keeping these gains (`results/stage1_effort/`, commit 7850512). Combined realistic success:
C0 112, C1 116, C2 113, C3 154, C4 183 of 200. It helps C3 a little (143 → 154), as expected since
the effort reading doesn't depend on knowing kp, and leaves the ranking unchanged.

## Addendum: C3 vs C4, both retuned on REALISTIC

A separate experiment run after Stage 1, alongside Stage 2's training (`results/stage1_effort_retune/`,
`scripts/stage1_retune.py`). It asks one question: which of C3 and C4 is better when neither is
affected by the tracking-error force estimate. Nothing above is changed by it, and its numbers
don't go in the five-controller table: C1 and C2 were tuned on MODERATE, so comparing them with
controllers tuned on REALISTIC would favour the latter.

**Method.** Both controllers re-run Stage 1's tuning with the effort signal and the realistic
ranges in place of the moderate ones: the same grids, rounds (5 → 15 → 65 episodes per setting),
ranking and tuning seeds. C3 keeps C1's k and lam, C4 its lam. The winners are then evaluated on
Stage 1's combined seeds (realistic 300000–300199, moderate 310000–310199) and the fresh realistic
seeds of the F_n* = 9 N check (320000–320199), 200 episodes each.

**Retuned gains.**

| | Stage 1 (moderate, tracking error) | Retune (realistic, effort) | Success, last tuning round |
|---|---|---|---|
| C3 | F_n* 3 N, damping 1000, from the descent | **F_n* 9 N, damping 300, from the close** | 0.92 (60/65) |
| C4 | F_n* 4 N, full press, ki 0 | F_n* 8 N, full press, ki 2 | 0.95 (62/65) |

Every C3 setting with F_n* = 3 N went 3/5 in the first realistic round and was cut, so C3's
tuning depends heavily on the ranges it's tuned on. C4's doesn't: **the Stage 1 C4 gains (4 N,
ki 0) tied for first in the last round, also 62/65**, and lost only on the tie-break (grip margin).

**Results, success of 200 (95 % CI).**

| Set | C3 retuned | C4 retuned (ki 2) | C4 Stage 1 (ki 0) |
|---|---|---|---|
| Realistic | **190** (91–97 %) | 180 (85–93 %) | 183 (87–95 %) |
| Moderate | 197 (96–99.5 %) | 200 (98–100 %) | 200 |
| Realistic, fresh seeds | **188** (90–97 %) | 165 (77–87 %) | 179 (84–93 %) |

No controller touched the table with a non-finger link, collided with itself, saturated or went
unstable. C4 presses the fingertip harder (median peak 11 N against C3's 9.2–9.5 N) and grips
with more margin (0.11 N against 0.08 N).

**Which C4 to compare against.** The retuned C4 is worse on held-out seeds than the Stage 1 C4
(165 against 179 fresh), so its ki = 2 looks like tuning noise from 65 episodes: the two tied on
the tuning seeds. With ki = 0, C4 never reads the force estimate, so the Stage 1 C4 behaves the
same on either signal. And since the realistic retune rated it joint-first, it is effectively
what realistic tuning would also pick. The fair C4 is therefore the Stage 1 one: each controller
is taken at its best available version, and both versions are what realistic tuning selects. One
caveat: picking the Stage 1 C4 over the retuned one used the evaluation seeds. That favours C4,
not C3.

**Paired comparison, retuned C3 against Stage 1 C4 on the same seeds.**

| Set | C3 | C4 | Only C3 succeeded | Only C4 succeeded | McNemar p (exact) |
|---|---|---|---|---|---|
| Realistic | 190 | 183 | 12 | 5 | 0.14 |
| Realistic, fresh | 188 | 179 | 13 | 4 | 0.05 |
| Both (400 episodes) | 95 % | 90.5 % | 25 | 9 | **0.009** |

### Separating the signal from the ranges

The retune above changed two things at once: the force signal (tracking error → effort) and the
tuning ranges (MODERATE → REALISTIC). To separate them, the same retune was rerun on REALISTIC
with Stage 1's tracking-error signal (`stage1_retune.py --signal error`,
`results/stage1_error_retune/`), with the same grids, tuning seeds and evaluation seeds. The
effort-on-MODERATE cell wasn't run: on MODERATE nearly every setting goes 5/5 in the first round
whatever the signal, so the tuning can't rank them.

**What each cell picks** (last tuning round, 65 episodes):

| Tuned on | Signal | C3 | C4 |
|---|---|---|---|
| MODERATE | tracking error | 3 N, damping 1000, from the descent | 4 N, full press, ki 0 (tied with ki 2) |
| REALISTIC | tracking error | **9 N, damping 300, from the close** (0.95) | 6 N, half press, ki 2 (0.97) |
| REALISTIC | effort | **9 N, damping 300, from the close** (0.92) | 8 N, full press, ki 2 (0.95, tied with 4 N, ki 0) |

**Held-out results, success of 200:**

| Set | C3, error | C3, effort | C4 error retune | C4 effort retune | C4 Stage 1 |
|---|---|---|---|---|---|
| Realistic | 191 | 190 | 181 | 180 | 183 |
| Realistic, fresh | 189 | 188 | 183 | 165 | 179 |
| Moderate | 197 | 197 | 200 | 200 | 200 |

- **C3: the ranges decide, the signal doesn't.** Both signals pick identical gains on REALISTIC,
  and those gains score the same on either signal: 191 against 190 and 189 against 188, with
  2–3 seeds differing each way (p = 1.0).
- **C4: the pick isn't stable, but its performance is.** Each cell picks different gains, because
  the top settings are within 1–3 episodes of each other on 65 tuning episodes. On held-out seeds
  the tracking-error retune and Stage 1's C4 are statistically the same (181 vs 183, p = 0.82;
  183 vs 179, p = 0.56). Only the effort retune's pick drops on fresh seeds (165). Stage 1's C4
  remains a fair representative, so B's base stands.
- **C3 beats C4 in every pairing.** C3 (error) against C4 (error retune): 380 against 364 of 400,
  29 to 13 discordant, p = 0.02. Against Stage 1's C4: 380 against 362, 25 to 7, p = 0.002.

**Conclusion.** With both controllers tuned on realistic conditions, C3 is better in simulation
by about 4 points (95 % against 90.5 %), on either force signal. The 2×2 rules out the effort
signal as the cause: C3 picks and scores the same on both. It also rules out C4 being under-tuned:
three different C4 tunings land at 89–92 % on held-out seeds, apart from the effort retune's
overfit pick. What made the difference is C3's force target. Tuning on MODERATE picked 3 N
for C3. Under realistic variation (a lower table, less friction) C3 needs a firm press, which
only realistic tuning selects. The earlier Stage 1 result, C4 92 % against C3 72 %, came from
tuning C3 on the easier ranges.

**What it doesn't show.** C3 depends on the force estimate and C4 (ki 0) doesn't. In simulation
the effort reading is almost exact; on the real arm it comes from motor current, with bias,
scale error, noise and lag. The 4-point lead hasn't been tested against estimate error. For
Stage 2 and later, the retuned C3 is the strongest classical controller (the bar a PPO policy
has to beat), and the Stage 1 C4 is the strongest one that needs no force sensing.

**Stage 2 follow-up.** B stays a residual on the Stage 1 C4. B′ (Stage 2 combination E) is the
same residual on the retuned C3, with two seeds matched to B1/B2. It asks whether a better base
controller gives a better PPO policy. Its base is unchanged by the 2×2: both signals pick the same
C3. See `docs/stage2_plan.md`.

## Limits of this test

- **The ranking is about press depth.** Both force controllers win mainly by pressing deeper
  when the table is lower. A C0 reference with a slightly deeper press (or a scripted downward
  search) may close much of the gap to C3/C4. That is a task-definition question worth one sweep
  before Stage 2.
- **The moderate tuning set was too easy for C3 and C4.** All C3 settings and every C4 setting
  with the full press went 5/5 in the first round, so the grip margin decided. For C3 that picked
  the setting most exposed to the kp error (72 % realistic vs 92–94.5 % for F_n* = 9 N). Tuning
  on the realistic set, or ranking on the worst case, would have picked better. The addendum
  above does that: C3 then picks 9 N, and C4's Stage 1 gains tie for first.
- **20 episodes per point is coarse**, but outcomes are nearly deterministic at a given level.
  The sheet randomization barely changes them, and each failure mode has its own grip value
  (0.028 N trapped, about 0.06 N held but not clamped).
- **The force estimate is the tracking-error one** with nominal gains (the effort-signal rerun is
  summarized above). Neither has been checked on the real arm.
- The disturbances (10a, 10b) as defined here do not challenge the grasp. A stronger nudge
  (moving the sheet before the fingertip pins it) would be needed to test reaction.

## Commands

```bash
S=trossen_arm_mujoco/scripts/stage1.py
.venv/bin/python $S tune --ctrl C1         # then: tune --ctrl C2 C3 C4
.venv/bin/python $S check                  # nominal: C0 100 episodes, tuned C1-C4 20 each
.venv/bin/python $S oat                    # one at a time (resumes from results/stage1/oat.jsonl)
.venv/bin/python $S combined               # 200 episodes per controller, realistic and moderate
.venv/bin/python $S c3fn9                  # supplementary C3 with F_n* 9 N, and the fresh-seed check
.venv/bin/python $S trace                  # the force and bend figure
.venv/bin/python $S report                 # summary.json and the figures
.venv/bin/python trossen_arm_mujoco/scripts/stage1_retune.py   # addendum: C3/C4 retuned on realistic, effort
.venv/bin/python trossen_arm_mujoco/scripts/stage1_retune.py --signal error   # addendum: same, tracking error
```

The runner uses 24 worker processes; about 0.6 s per episode effective on an otherwise idle
machine. The whole stage is about 15,000 episodes (about 3 h here, part of it sharing the machine
with the effort-signal rerun).
