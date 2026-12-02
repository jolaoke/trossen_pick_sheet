# Scoop-and-lift a sheet of paper: spaces, pose generation, and experiment plan

**Branch:** `dec2branch` · **Scene:** `trossen_arm_mujoco/assets/wxai/scene_wxai_paper.xml`
**Arm:** `wxai_compliant.xml` (6 position-actuated joints + 1 position-actuated gripper)

**Task.** The 10 cm × 10 cm, 80 gsm sheet lies at x ∈ [0.25, 0.35], y ∈ [−0.05, 0.05] on the table
(z = 0). Scoop its **right edge** (y = −0.05: the robot's right, looking from the base along +x) with
the gripper ideally **perpendicular to the table**, fingers pointing down, and the **gripper's centre
on the edge**. The opening is capped at **30 mm**, so the **left finger** rests on the paper about
15 mm in from the edge and the **right (compliant) finger** rests on the table about 15 mm outside
it. Closing the gripper slides the compliant finger under the edge and pinches the sheet against
the left finger. Then lift the sheet 0.5 m off the table.

All figures and numbers below come from
[`task_space_analysis.py`](../trossen_arm_mujoco/scripts/task_space_analysis.py). Rerun it to
regenerate them:

```bash
MUJOCO_GL=egl .venv/bin/python trossen_arm_mujoco/scripts/task_space_analysis.py
```

Raw numbers are in [`figures/summary.json`](figures/summary.json).

![Scoop and lift poses found by the IK + validity pipeline](figures/scene_poses.png)

*Left: the side-pinch pose at the middle of the right edge. Middle: close-up from the far side of
the table, so the right edge is on the left of the image. The compliant finger is on the table
outside the edge and the left finger is on the paper. Right: the lift pose, 0.5 m up with the
gripper level.*

---

## 1. The three spaces

### 1.1 Joint space (configuration space)

$$\mathcal{C} = \underbrace{[q_0,\dots,q_5]}_{\text{arm}} \times \underbrace{g}_{\text{gripper}} \times \underbrace{\theta_f}_{\text{passive hinge}}$$

| Joint | Axis | Range | Actuator (kp / kv / force limit) |
|---|---|---|---|
| q0 base yaw | z | ±175° | 200 / 10 / 27 N·m |
| q1 shoulder | y | 0 … 180° | 200 / 10 / 27 N·m |
| q2 elbow | −y | 0 … 135° | 200 / 10 / 27 N·m |
| q3 wrist pitch | −y | ±90° | 100 / 5 / 7 N·m |
| q4 wrist yaw | −z | ±90° | 50 / 5 / 7 N·m |
| q5 wrist roll | x | ±180° | 50 / 5 / 7 N·m |
| g gripper | slide | joint 0 … 44 mm per carriage (mirrored); **actuator capped at 15.6 mm** = 30 mm between the finger inner faces | 1000 / 50 / 400 N |
| θ_f compliant distal finger | hinge | 0 … 80°, **unactuated** (k = 0.0036 N·m/rad) | — |

The controllable space is the 7 actuated position setpoints. θ_f is a passive state that the
policy can only observe; it is the part of the hand that deflects as it slides under the paper.
The valid subset 𝒞_free excludes self-collision, non-finger contact with the table, and
near-singular configurations (§2).

![Joint space](figures/joint_space.png)

*(a) Each joint's range, shaded by the fraction of uniform samples that are valid at that value.
q4 near ±90° is almost never valid: that is the wrist singularity, where the q5 axis lines up with
the q3 axis. (b) A 2-D slice through q1–q2 with the wrist held at the scoop pose's setting
(q3 = −0.89, q4 = q5 = 0). A nearly closed elbow (q2 ≲ 0.2 rad) self-collides, and folding the
shoulder far forward puts links on the table. The diagonal band is a singular configuration. (c) The smallest singular value of the scaled Jacobian. Of 60 000 uniform
samples, 58.5 % are valid, 7.3 % self-collide, 17.2 % put a non-finger link on the table, and
17.0 % are near-singular.*

### 1.2 Workspace

The workspace is the set of end-effector positions (`ee_site`, at the fingertip) reachable by a
**valid** configuration. Its maximum horizontal reach is 0.76 m and its maximum height is 0.84 m.
The task only uses the part above the tabletop near the sheet, plus the column above the sheet up
to z ≈ 0.55 m.

![Workspace](figures/workspace.png)

*(a) Top view of valid EE positions; the paper is the small square, and the dashed outline is the
table. (b) Side view through y ≈ 0. The lift column above the sheet (red arrow) is inside the
workspace. Points below z = 0 lie behind the table's back edge, where no table is in the way.*

### 1.3 Task space

The task is not specified as an arbitrary SE(3) pose. It is specified by a small set of
**task coordinates** that map onto an EE pose and a gripper setpoint:

| Symbol | Meaning | Nominal | Range explored |
|---|---|---|---|
| x_e | Contact point along the right edge (y = −0.05) | 0.30 (middle) | 0.15 … 0.45 m |
| h | Fingertip clearance above the table | 3 mm | — |
| pitch | Tilt about world y. 90° = pointing straight down; lower = fingertips away from the base | 90° | 45 … 135° |
| β | Lean about the edge (world x). Positive = fingertips angled in under the paper | 0° | −45 … 45° |
| ψ | Yaw of the finger-opening axis away from the edge normal | 0° | — |
| g | Gripper opening between the finger inner faces, centred on `ee_site` | 30 mm (cap) → closed | — |
| Δz, pitch(z) | Lift height and the gripper pitch along the way | 0 → 0.5 m, 90° → 0° | map in (d) |

The EE target is `R = Rz(ψ)·Rx(β)·Ry(pitch)`, with `ee_site` at (x_e, −0.05, h). `ee_site` sits
midway between the fingertips (within 0.6 mm), so this puts the gripper's centre on the edge. With
pitch = 90°, the fingers point down and the opening axis lies along world +y. That puts the
compliant (right) finger 15 mm outside the edge on the table and the left finger 15 mm inside it
on the paper.

The task runs in four phases:
1. **Approach** to a pre-pinch pose a few centimetres above the edge.
2. **Descend** until both fingertips touch: the left finger on the paper, the right finger on the
   table.
3. **Close** g while keeping light downward force. The compliant finger slides along the table,
   its distal hinge deflects, and it slips under the edge, pinching the sheet against the left
   finger.
4. **Lift** 0.5 m, rotating the gripper toward level on the way up.

![Task space](figures/task_space.png)

*(a) The task coordinates, looking from the base. (b) Feasibility of the pinch pose (IK converged
**and** the solution is valid) along the right edge, by lean β, with pitch at 90°. (c) Tilt tolerance
around perpendicular (the star) at the middle of the edge. (d) Valid gripper pitches by height
above the grasp, with a linear pitch schedule that the IK tracked continuously from the grasp to
0.5 m. The two isolated valid cells near 75° are a different arm configuration that the continuous
lift can't reach.*

**What the analysis shows:**

1. **The perpendicular pinch is feasible along the whole right edge.** Every contact point from
   x = 0.15 to 0.45 m is valid at pitch 90°, β = 0, which covers the paper's span with margin.
   That leaves room to randomize the sheet's position along x.
2. **There is a wide tolerance around perpendicular.** At the middle of the edge, pitch is valid
   from 45° to 120° and lean from −37.5° to +37.5°. Past about ±40°, the outer finger carriage or
   wrist reaches the table. Tilting in both directions at once shrinks the region, as figure (c)
   shows. "Ideally perpendicular" can therefore be a soft target, such as a reward term or
   controller setpoint, rather than a hard constraint.
3. **The lift requires re-orientation.** Pointing straight down, the gripper only stays valid up to
   about 0.15 m above the grasp. The higher it goes, the closer to level it must be: about 45° at
   0.4 m and 15° or less at 0.5 m. A linear schedule, 90° at the grasp to 0° at 0.5 m, is valid at
   every step when the IK tracks it continuously from the grasp. The lift phase should therefore
   rotate the pinch line while climbing, with the sheet hanging from the pinch.
4. **The gripper housing is no longer a constraint.** In the previous near-edge task, `link_6`'s
   ±9.4 cm collision box forced an attack angle of at least 30°. With the fingers pointing down,
   that box sits well above the table.

---

## 2. Generating valid end-effector poses

### 2.1 Validity definition (as implemented in `Arm.classify`)

A configuration q (and the EE pose it produces) is **valid** if it passes all three checks below.
Each check runs `mj_kinematics` + `mj_collision` with the gripper at the commanded aperture.

| Check | Rule | Notes |
|---|---|---|
| Self-collision | No contact between two arm bodies, except finger–finger | MuJoCo already filters parent–child pairs. Finger–finger contact is allowed because it is a closed grasp. |
| Table contact | No contact between `table` and any arm body other than the fingers (`finger_proximal_right`, `finger_distal_right`, `carriage_left/right`) or `base_link` | The base rests on the table, so its contact is expected. Paper (flex) contacts are ignored. |
| Singularity | σ_min([J_p; L·J_r]) ≥ 0.02 m, with L = 0.2 m | J is the 6×6 Jacobian of `ee_site`. Scaling by L puts rotation and translation on the same units. Add a joint-limit margin (e.g. 5°) alongside this check. |

A pose that will be **tracked**, not just reached, must also have a valid **path** to it. Interpolate
in joint space (or slerp + lerp in SE(3) followed by IK) and run the same checks every ~1 cm or
~2°. Also reject any path whose σ_min dips below the threshold along the way.

### 2.2 Pipeline

```
 task coords (x_e, h, pitch, β, ψ, g, Δz)    ──► target EE pose(s)
                    │
                    ▼
 multi-start damped-least-squares IK (seeds: library nearest neighbours, then random)
                    │  converged within 2 mm / 2°?
                    ▼
 validity checks (self-collision, table contact, σ_min, limit margin)  ──► reject + label reason
                    │
                    ▼
 path check from previous waypoint  ──► reject
                    │
                    ▼
 pose library  {q, EE pose, task coords, σ_min, limit margin, phase}   (KD-tree on q and on EE pose)
                    │
                    ▼
 consumers: episode resets · scripted/controller waypoints · PPO goal sampling · curriculum
```

Record the rejection reason for every failed sample. Those labels are what make
figures (b)–(d) in §1.3 possible, and they show which constraint to relax. In (b) and (c), for
example, it is the wrist hitting the table when the gripper leans outward.

### 2.3 Strategies the solver can pull from

1. **Joint-space rejection sampling (forward, no IK).** Sample q uniformly within the joint
   limits, run forward kinematics, and keep valid samples (about 58 % are kept). Optionally keep
   only samples whose EE lies in a task region of interest. These are valid by construction and
   cheap, so they give broad coverage. Use them for **diverse episode resets** and for seeding IK.
   The weakness is that they rarely land on the exact scoop orientation.
2. **Task-parameterized sampling + IK.** Sample the task coordinates from the feasible ranges
   found above: x_e along the right edge, pitch around 90° (e.g. ±15°), β ∈ [−15°, 30°],
   a small offset of the centre from the edge (±3 mm), h ∈ [0, 5] mm, and g ≤ 30 mm. For the lift, sample Δz ∈ [0, 0.5] m with the pitch inside the
   valid band of figure (d). Convert to an EE pose, solve multi-start IK, then validate. This
   produces exactly the poses the task needs: pre-pinch, contact, grasp, and lift **waypoints**,
   plus **goal poses** for goal-conditioned PPO. It is also where the curriculum lives. Start with
   the edge pre-lifted (or the compliant finger already under it), then move toward a flat sheet.
3. **Precomputed reachability map + experience archive.** Voxelize the region above the table
   (1 cm cells) and, for each cell, store the orientation bins (pitch, β, ψ) that have a valid solution,
   along with the q's from strategies 1–2. Lookups are then O(1) feasibility queries with warm
   starts for IK, which matters inside a training loop. Add the poses visited in **successful**
   rollouts to the archive. Perturbing and re-validating them gives "start from a state that worked"
   resets, similar to Go-Explore.

---

## 3. Plan for testing feedback controllers with PPO

### 3.1 Constraint: everything must output joint position setpoints

The actuators are MuJoCo `position` actuators (τ = kp·(q_cmd − q) − kv·q̇, clipped to the force
limit). The real arm has no torque mode. Every controller below is therefore an **outer loop**
whose output is `q_cmd` (plus `g_cmd`), and the actuator PD acts as the inner loop. Torque-level
schemes (computed torque, operational-space control, direct impedance control) are excluded.
Compliance is obtained through **admittance**: the outer loop changes the position reference in
response to measured force.

Force measurements can come from three places:

- MuJoCo contact forces on the finger geoms. This is privileged, so it is sim-only.
- Joint efforts. In sim this is `data.actuator_force`; on the real arm it is the driver's effort
  feedback.
- The tracking error q_cmd − q, which, given kp, is a proxy for external torque.

Use the joint-effort or tracking-error signal for anything meant to reach the real arm. Confirm
which effort/current signals the Trossen driver actually exposes before relying on the second and
third options.

### 3.2 Controller candidates

| ID | Controller | Output | Why it might matter for the scoop |
|---|---|---|---|
| C0 | **None.** The policy commands joint positions or Δq directly. | q_cmd | The baseline: is an outer loop worth having at all? |
| C1 | **Cartesian DLS differential IK.** This is the existing `src/controller.py`. | q_cmd = q + K·J⁺·e_x | Turns actions into the task frame (Δx, Δpitch, Δβ), so the tilt and fingertip clearance are directly controllable. |
| C2 | **Cartesian admittance** (M·ẍ_c + D·ẋ_c + K·(x_c − x_ref) = F_ext) followed by C1 | q_cmd | The fingertips yield when they press on the table and the paper instead of jamming or digging in. |
| C3 | **Hybrid force/position via admittance.** Regulate the force F_n* (about 0.5–2 N) along the table normal, and control position along the other axes. | q_cmd | The core scoop behaviour: keep both fingertips pressed lightly down while the gripper closes, so the compliant finger stays on the table and slides under the edge instead of riding over it. |
| C4 | **Setpoint-offset force control.** q_cmd = q_ref + Kp⁻¹·Jᵀ·F_des. | q_cmd | The cheapest way to get a desired contact force out of a position servo. It depends on knowing kp, so calibrate it on hardware. |
| C5 | **Task-state feedback on the sheet.** For example, PI on the measured edge-lift height or on insertion depth d, using paper vertex positions in sim or a camera on hardware. | Δx_ref fed to C1–C3 | Closes the loop on what actually matters: whether the finger is under the sheet. |

Within each controller, treat its gains as parameters to sweep, not as fixed values: the IK step
scale and damping, the admittance M/D/K, and F_n*. The actuator kp/kv belong in the domain
randomization range rather than the controller design, since the real servo's gains are fixed or
unknown.

### 3.3 Ways to combine PPO with a controller

| ID | Integration | PPO action | Notes |
|---|---|---|---|
| I0 | Controller only, with scripted phases using poses from §2 | — | A non-learning baseline that also produces demonstrations. |
| I1 | PPO through the controller | Δx_ref (and Δg) at 10–20 Hz. The controller runs at the sim rate. | The most common setup. Action-space shaping comes from the controller. |
| I2 | Residual RL | a = a_ctrl(s) + β·π(s), with β ∈ {0.1, 0.3}, optionally annealed | Learns corrections on top of a working scripted controller. Usually the most sample-efficient option. |
| I3 | PPO picks controller parameters (variable impedance) | Δx_ref **and** admittance stiffness/damping and F_n* | Lets the policy decide when to be stiff and when to be compliant. |
| I4 | Phase-hierarchical | PPO only in scoop + grasp. The controller does approach and lift. | Narrows learning to the contact-rich part of the task. |
| I5 | PPO only (joint deltas, no outer loop) | Δq | The reference point for "does the controller help?". |

### 3.4 Other variables to control or sweep

- **Action representation:** absolute vs delta, joint vs Cartesian, action scale and clipping, and
  low-pass filtering of actions.
- **Control rates:** policy frequency (5 / 10 / 20 Hz) against the sim/controller rate
  (500 Hz, timestep 0.002 s), and action repeat.
- **Observations:**
  - Proprioception: q, q̇, q_cmd − q, and θ_f.
  - Force: an effort-based force estimate.
  - Sheet state: paper keypoints, either privileged vertices or a reduced set such as corners and
    edge midpoints.
  - Phase indicator.
  - Asymmetric actor-critic: a privileged critic with a deployable actor.
- **Reward design:** dense shaping by phase (distance to the pre-scoop pose, finger under the
  sheet, edge lift, grasp detected, lift height), penalties for non-finger table contact, table
  normal force above a cap, joint-limit and σ_min margins, and action rate. Alternatively, sparse
  reward with demos from I0.
- **Initial-state distribution and curriculum:** the sheet's pose and yaw (keeping a scoopable
  edge, see §1.3), resets drawn from the pose library (§2.3), and a pre-lifted edge early in training.
- **Domain randomization:**
  - Paper: friction, bending stiffness (`young`, `thickness`), mass.
  - Table: friction.
  - Arm: actuator kp/kv and force limits, the compliant hinge stiffness (still to be tuned per the
    `wxai_compliant` commit note).
  - Sensing and actuation: observation noise, action latency.
- **Simulation fidelity:** the flex model's stiffness and timestep. The bending-matched
  `young = 5e5` with 2 mm thickness is a stand-in for real paper. Check that conclusions hold at a
  second setting.
- **PPO hyperparameters:** hold these fixed across controller comparisons (number of envs, rollout
  length, learning rate, entropy coefficient, clip range, GAE λ, network size). Retune only for
  finalists so that the comparison stays fair.

### 3.5 Metrics

| Metric | Definition |
|---|---|
| Success | The sheet's lowest vertex is above z = 0.45 m and its centroid above 0.5 m − ε for ≥ 1 s, held in the gripper. |
| Sample efficiency | Environment steps to reach 50 % and 80 % success, and area under the learning curve. |
| Time to success | Seconds per successful episode. |
| Safety | Peak finger–table normal force, any non-finger table contact, any self-collision, the minimum σ_min reached, and time within 5° of a joint limit. |
| Sheet handling | Maximum flex edge strain or crumple proxy, and slip during the lift. |
| Smoothness | Action rate, jerk, and q_cmd − q saturation (time at the force limit). |
| Robustness | Success on a held-out randomization range and under perturbations (sheet nudged mid-episode, added latency). |

### 3.6 Staged experiment design

1. **Stage 0: infrastructure.** Build a Gym-style env around `scene_wxai_paper.xml` with the
   success and safety metrics above, the pose library from §2, and logging of rejection reasons.
   Check that the scripted I0 controller can complete the task at least sometimes. If it cannot,
   fix the scene before any RL.
2. **Stage 1: controller-only sweep** (cheap, with no learning). For C1–C4 under I0, grid- or
   Bayesian-search the controller gains over about 200 randomized episodes each. This gives a
   strong non-learned baseline per controller and good default gains for the RL stages.
3. **Stage 2: screening.** Run each controller {C0, C1, C2, C3, C4} with each integration mode
   {I1, I2, I4} that makes sense for it, using a fixed short budget (e.g. 20 M steps), 3 seeds, and
   fixed PPO hyperparameters. Rank by IQM success and sample efficiency.
4. **Stage 3: finalists.** Take the top 3 combinations, plus I5 as the reference, and run them at
   the full budget with 5–10 seeds. Tune PPO hyperparameters lightly and equally for each.
5. **Stage 4: ablations on the winner.** Vary one factor at a time: action representation,
   policy rate, observation set (with or without force estimate, with or without sheet keypoints),
   reward shaping vs sparse + demos, curriculum on/off, and I3 variable impedance on/off.
6. **Stage 5: robustness and sim-to-real proxies.** Evaluate on widened randomization, a second
   flex-stiffness setting, and added latency and noise. Keep only components that help under
   these conditions, not just in the nominal case.

**Statistics.** Evaluate each seed on the same 100 held-out initial conditions. Report the
interquartile mean with 95 % stratified-bootstrap confidence intervals and performance profiles
(e.g. using `rliable`). Treat a difference as real only if the confidence intervals separate. Fix
and log all seeds, scene parameters, and git SHAs per run.

---

## 4. Open items

- The 30 mm cap lives in the gripper actuator's `ctrlrange` in `wxai_compliant.xml`, so it applies
  to every controller using that model. The real arm needs the same limit set in its driver or
  controller.
- Check that the compliant distal hinge bends the right way to slip **under** the edge when the
  carriage closes, rather than folding up over it. Tune its stiffness before Stage 1.
- Confirm which effort/current signals the real Trossen driver exposes. That decides whether
  C2–C4 can run on hardware or need a wrist F/T sensor.
