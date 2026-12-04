# Scoop-and-lift a sheet of paper: spaces, pose and trajectory generation, and experiment plan

**Branch:** `mj4` (MuJoCo 4.1) · **Scene:** `trossen_arm_mujoco/assets/wxai/scene_wxai_paper.xml`
**Arm:** `wxai_compliant.xml` (6 position-actuated joints + 1 position-actuated gripper)

> **Task for the controller tests ([`pose_sweep.md`](pose_sweep.md), 3 Dec 2026).** **80°
> approach** (10° lean, compliant fingertip leading), **34 mm per carriage** (67 mm between the
> finger faces), compliant fingertip starting **12 mm outside** the sheet's right edge and pressed
> **11.0 mm** below the table so it bends **50°**, gripper closed to −2 mm while the arm lowers by
> half the tip's rise, lifted until `ee_site` is **200 mm** above the table, held 1 s,
> fingertip–table friction 0.3. Success: lifted (both fingers ≥ 0.02 N throughout the hold),
> scooped (the tip goes under the sheet during the close) and clamped (paper forces along the
> closing direction from both sides). 50/50 in the pose sweep. This replaces the 85° choice of
> §3.4, which only trapped the sheet, and the original 30 mm, perpendicular, 0.5 m definition
> below, which is kept for the analysis it produced. The task lives in
> [`config/scoop_task.json`](../trossen_arm_mujoco/config/scoop_task.json); the fingertip–table
> friction is set in the scene.

**Original task.** The 10 cm × 10 cm, 80 gsm sheet lies at x ∈ [0.25, 0.35], y ∈ [−0.05, 0.05] on the table
(z = 0). Scoop its **right edge** (y = −0.05: the robot's right, looking from the base along +x) with
the gripper ideally **perpendicular to the table**, fingers pointing down, and the **gripper's centre
on the edge**. The opening is capped at **30 mm**, so the **left finger** rests on the paper about
15 mm in from the edge and the **right (compliant) finger** rests on the table about 15 mm outside
it. Closing the gripper slides the compliant finger under the edge and pinches the sheet against
the left finger. Then lift the sheet 0.5 m off the table.

The figures and numbers in §1–2 come from
[`task_space_analysis.py`](../trossen_arm_mujoco/scripts/task_space_analysis.py), and those in §3
from [`scoop_trajectories.py`](../trossen_arm_mujoco/scripts/scoop_trajectories.py). Rerun them to
regenerate everything (about 2 and 3 minutes):

```bash
MUJOCO_GL=egl .venv/bin/python trossen_arm_mujoco/scripts/task_space_analysis.py
MUJOCO_GL=egl .venv/bin/python trossen_arm_mujoco/scripts/scoop_trajectories.py
```

Raw numbers are in [`figures/summary.json`](figures/summary.json) and
[`figures/trajectories_summary.json`](figures/trajectories_summary.json).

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
(q0 = −0.17, q3 = −0.89, q4 = 0, q5 = −0.17); the star is that pose. A nearly closed elbow
(q2 ≲ 0.2 rad) self-collides, and leaning the shoulder further forward than the pinch pose puts
the forearm or wrist on the table, so the pinch sits about 0.3 rad of q1 from that boundary. The
yellow diagonal band is a singular surface. It splits the slice into two valid regions, and only the
right-hand one contains the pinch (this matters for trajectories, §3). (c) The smallest singular
value of the scaled Jacobian. Of 60 000 uniform
samples, 58.5 % are valid, 7.3 % self-collide, 17.2 % put a non-finger link on the table, and
17.0 % are near-singular.*

### 1.2 Workspace

The workspace is the set of end-effector positions (`ee_site`, at the fingertip) reachable by a
**valid** configuration. Its maximum horizontal reach is 0.76 m and its maximum height is 0.84 m.
The task only uses the part above the tabletop near the sheet, plus the column above the sheet up
to z ≈ 0.55 m.

![Workspace](figures/workspace.png)

*(a) Top view of valid EE positions; the paper is the small square, the scooped right edge is
red, and the star is the side-pinch point. (b) Side view through the plane of the right edge
(y = −0.05 ± 0.03 m). (c) Cross-section across the edge at x = 0.30 ± 0.03 m, seen from the base.
In both (b) and (c) the lift column (red arrow) from the pinch point to +0.5 m stays inside the
sampled workspace, and the lift target sits below the top of the workspace (about 0.84 m), so
the lift is not at the edge of reach. Points below z = 0 in (b) lie behind the table's back edge,
where no table is in the way.*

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

The singularity check matters only where the controller works in task space: descending,
closing, and lifting the sheet. In the free-space approach, joint-space motion through a
singularity is harmless for position servos, so a trajectory can apply the check per phase
(§3.3).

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

## 3. Trajectory generation

§2 gives valid **keyposes**. A trajectory connects them in time and is what the position actuators
actually track: q_ref(t) for the six arm joints plus g_ref(t) for the gripper. Every method below
produces the same output and goes through the same phases:

| Phase | From → to | Duration | What matters |
|---|---|---|---|
| Approach | start → pre-pinch, 6 cm above the edge, pointing down | 2.5 s | Free space: stay valid, arrive in the right orientation |
| Descend | pre-pinch → pinch, fingertips at the table | 1.5 s | Straight down, perpendicular, no sideways drift |
| Close | gripper 30 mm → 0 (+0.3 s settle) | 1.3 s | Arm held still |
| Lift | pinch → +0.5 m, gripper rotating from pointing down to level | 3.0 s | Peel the edge up first, stay valid with the sheet |
| Hold | — | 1.0 s | — |

Durations are the same for every method so that only the path differs. All segments use a
minimum-jerk time profile (10τ³ − 15τ⁴ + 6τ⁵), so velocity and acceleration are zero at each
keypose.

### 3.1 Methods

1. **Joint-space interpolation** (`joint`). Solve IK once for each keypose, chained so they share
   one arm branch, and interpolate q with the min-jerk profile between them. This is the cheapest
   method (≈ 30 ms per plan) and the smoothest for the servos. The EE path is not controlled
   between keyposes: it is a curve, not a line.
2. **Cartesian straight lines** (`cartesian`). Interpolate the EE position linearly and the
   orientation by slerp, then track each 20 ms sample with damped-least-squares IK warm-started
   from the previous one. That is what the C1 controller would do online. The lift becomes a
   vertical line with the pitch moving linearly from 90° to 0°, the schedule found feasible in
   §1.3(d).
3. **Sampling-based planning + Cartesian contact moves** (`rrt`). RRT-Connect in the valid joint
   space plus random shortcutting, retimed with min-jerk along joint arc length. It is used for
   the free-space segments: the approach, and the lift after a 5 cm vertical Cartesian peel. The
   descent is a straight Cartesian line, because that is where task-space control matters. The
   approach planner may cross near-singular configurations, as noted in §2.1, but the lift
   planner may not.

Two further methods are worth adding once the environment exists. They were not run here:

4. **Trajectory optimization** (CHOMP / TrajOpt style). Optimize the joint knots of the `joint` or
   `rrt` trajectory to minimize jerk plus penalties on σ_min, table clearance and tilt during
   contact, with the keyposes as constraints. This makes the strict-validity and smoothness
   trade-offs explicit and tunable.
5. **Learned or demonstration-based.** Fit dynamic movement primitives (DMPs) or a
   probabilistic movement primitive to successful rollouts, so the trajectory generalizes over the
   grasp point and the sheet pose. A further option is to let the PPO policy generate the
   trajectory directly: I1 and I5 in §4.3, with a §3 trajectory as the residual base for I2.

### 3.2 How they compare

Each method planned from 5 start configurations × 5 grasp points along the right edge
(x = 0.26–0.34 m). The starts were the home pose and 4 random valid configurations with the EE at
least 10 cm above the table, standing in for "wherever the last attempt ended". Each plan was
checked at every 20 ms sample with `Arm.classify`. The plan for the home start and the middle of
the edge was also played on the position actuators in the full scene with the paper.

![Trajectory comparison](figures/trajectories.png)

*(a, b) EE paths for the nominal plan (start at home, grasp at the middle of the edge), from the
side and from the base. (c) Distance from singularity along the nominal plan. (d) Tilt of the
finger axis from straight down; it is ~0° through descend and close, and 90° at the top, where the
gripper is level. (e) Joint tracking error of the position actuators when the plan is played in
sim. (f) The sweep. "Strict" applies every validity check at every sample; "phase" skips the
near-singular check in the free-space approach only.*

**What the comparison shows:**

1. **Joint space has separate regions, and that decides which planners work.** From the 3 random
   starts that ended up on the other side of a singular surface (figure 1.1(b)), no plan was
   strictly valid. Joint interpolation passes through σ_min ≈ 0.001–0.004 m, and RRT-Connect cannot
   find a strictly valid path at all; with the singularity check removed, it finds one every time.
   So a strict singularity check over the whole trajectory makes those starts unreachable.
   Applying it per phase fixes this. With the phase-aware check, `joint` and `rrt` are valid for
   all 25 plans.
2. **Cartesian interpolation is local.** It failed on the same 15 plans: differential IK cannot
   follow a straight line through a singularity, or across a large reorientation from a far start.
   It is the right tool for the short descend and lift segments, and the wrong tool for getting
   there.
3. **In contact, the Cartesian segments are cleaner.** All three methods keep the gripper within
   0.2° of perpendicular during descend and close. Sideways drift of the fingertips during the
   descent is a median of 1.6 mm for joint interpolation, against 0.7 mm (`cartesian`) and 0.2 mm
   (`rrt`'s Cartesian descent). At a 30 mm opening centred on a 50 mm half-width, 1.6 mm is
   tolerable, but it grows with the descent height and with grasp points further from the base.
4. **The lift paths differ a lot even though the endpoints are the same.** The Cartesian lift goes
   straight up. Joint interpolation and the RRT lift swing out to x ≈ 0.37 m on the way up (a), which
   drags the sheet sideways while it is still peeling off the table. That is the case for the
   peel-first segment, and for the Cartesian or task-coordinate lift in general.
5. **The servos track every plan.** In the nominal rollouts, no link other than the fingers
   touched the table, and the peak joint tracking error was 0.06 rad (`joint`, `rrt`) to
   0.075 rad (`cartesian`), largest during the fast part of the approach (e). The Cartesian plan
   also has the highest peak joint speed (2.6 rad/s against 1.6), from the large reorientation
   during the approach.
6. **No plan lifted the sheet, and the trajectory is not the cause.** In all three rollouts the
   fingers closed fully without capturing the edge. The compliant finger did not get under the
   sheet: its hinge barely deflected, and the sheet was pushed about 3 mm instead. Commanding the
   pinch 3, 6 and 10 mm below the table surface (with the `joint` method) did not change this. This
   is the open item in §5 about the compliant finger and the hinge direction, and the reason C3
   (force-regulated pressing) is in the controller plan. It has to be solved before the trajectory
   or controller comparisons can be scored on success instead of kinematics.

### 3.3 Recommendation

Use a **hybrid**: plan free-space motion in joint space, and generate the contact and lift
segments in task space.

- **Approach:** joint interpolation from a start on the same side of the singular surface as the
  pinch, and RRT-Connect otherwise, with the singularity check off in this phase only.
- **Descend:** a Cartesian straight line, perpendicular, under C1 or C3.
- **Lift:** a 5 cm vertical peel, then a Cartesian or task-coordinate lift that rotates the pitch
  toward level inside the band of §1.3(d).
- The optimization method (4) is worth adding only if the jerk, clearance or σ_min margins of this
  hybrid turn out to matter in Stage 1. The learned method (5) is what §4 tests.

For the PPO experiments, these trajectories give the scripted baseline (I0), the residual base
(I2), and the phase structure for I4.

### 3.4 Task-definition sweep (3 Dec 2026, `mj4`)

> **Superseded by [`pose_sweep.md`](pose_sweep.md).** Traced in detail, the 85° configuration
> chosen here does not scoop: the rigid finger drags the sheet edge into the compliant tip, which
> rides on top, and the sheet is only trapped between the overlapping fingertip ends. The success
> test below couldn't tell the difference. The pose sweep adds the tip's start distance and scores
> the scoop and the clamp directly.

Run with [`task_sweep.py`](../trossen_arm_mujoco/scripts/task_sweep.py); everything it wrote is in
`results/task_sweep/` (calibration, per-episode logs of grip force and lift height every 0.1 s,
summaries, and `sweep_review.png`).

**Setup.** Gripper centre on the right edge (offset 0). Swept: opening 20–36 mm per carriage
(2 mm steps), approach angle 55–90° (5° steps; below about 46° the gripper housing reaches the
table), and fingertip angle 30–90° (10° steps). The fingertip angle is set through the press depth,
measured at the compliant fingertip's lowest point and calibrated per (opening, approach). A press
was rejected once other gripper parts pushed on the table or paper with more than 2 N. Phases use
the timings that lifted the sheet: joint-space approach 2.5 s, Cartesian descent 1.5 s, close to
−2 mm over 2 s while the arm lowers by half the fingertip's rise, 1 s squeeze, 5 cm peel over 2 s,
then up to 200 mm at 2.3 cm/s with the pitch turning 40 % of the way to level (pointing straight
down, IK runs out at 13–18 cm), and a 1 s hold. Ten episodes per configuration, each with the
sheet shifted ±10 mm along the edge and turned ±5° (the same 10 placements for every
configuration), with the planner aiming at the placed edge.

**Results.** 273 of 504 combinations are reachable (144 ask for a fingertip steeper than the
approach; the rest exceed the fingertip's bend). Of the 2,730 episodes, 81 % never got the sheet
between the fingers and 17 % lost it as the peel started. Only six configurations ever succeeded;
rerun with 100 new placements each:

| Opening | Approach | Fingertip | Success | Hold grip (weaker finger) |
|---|---|---|---|---|
| 30, 32, 34, 36 mm | 90° | 90° (no bend) | 100/100 each | 0.038–0.039 N |
| **36 mm** | **85°** | **50° (54° measured)** | **100/100** | 0.028 N |
| 32 mm | 80° | 30° | 18/100 | 0.033 N |

The 85°/50° configuration is the only one that both succeeds every time and bends the fingertip.

**Checks on the chosen configuration** (20 episodes each, new placements):

- Neighbouring openings: 32 and 34 mm also succeed 20/20 at the same 8 mm press. The sweep marked
  them unreachable only because other gripper parts pushed with 2.0 and 2.2 N there, just over the
  2 N cut-off.
- Aiming error of ±1 and ±2 mm in the offset: 20/20 each.
- Press depth is the sensitive parameter: 7 mm → 0/20 (fingertip at 60°), 7.5 mm → 19/20 (57°),
  8 mm → 20/20 (54°), 8.5 mm → 20/20 (51°), 9 mm → 20/20 (50°).

**Caveats.**

- At 85° the fingertip stops bending at about 35°, which is the bend a 50° fingertip angle needs,
  so the chosen press sits where other parts of the gripper start touching (1.1 N at 8 mm). On the
  real arm, a stiffer or softer hinge moves this point.
- The grasp holds with 0.028 N on the weaker finger, close to the 0.02 N threshold. The same
  opening and approach with the gripper centred 20 mm in from the edge held with 0.13–0.17 N.
- The sheet placements barely change the outcome: almost every configuration scored 0/10 or 10/10,
  so the success rates mostly reflect geometry, not robustness to placement.
- Validity (§2.1) was checked only at the grasp pose, not along the path. Every episode started at
  home.

---

## 4. Plan for testing feedback controllers with PPO

### 4.1 Constraint: everything must output joint position setpoints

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

### 4.2 Controller candidates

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

### 4.3 Ways to combine PPO with a controller

| ID | Integration | PPO action | Notes |
|---|---|---|---|
| I0 | Controller only, with scripted phases using poses from §2 | — | A non-learning baseline that also produces demonstrations. |
| I1 | PPO through the controller | Δx_ref (and Δg) at 10–20 Hz. The controller runs at the sim rate. | The most common setup. Action-space shaping comes from the controller. |
| I2 | Residual RL | a = a_ctrl(s) + β·π(s), with β ∈ {0.1, 0.3}, optionally annealed | Learns corrections on top of a working scripted controller. Usually the most sample-efficient option. |
| I3 | PPO picks controller parameters (variable impedance) | Δx_ref **and** admittance stiffness/damping and F_n* | Lets the policy decide when to be stiff and when to be compliant. |
| I4 | Phase-hierarchical | PPO only in scoop + grasp. The controller does approach and lift. | Narrows learning to the contact-rich part of the task. |
| I5 | PPO only (joint deltas, no outer loop) | Δq | The reference point for "does the controller help?". |

### 4.4 Other variables to control or sweep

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

### 4.5 Metrics

| Metric | Definition |
|---|---|
| Success | The sheet's lowest vertex is above z = 0.45 m and its centroid above 0.5 m − ε for ≥ 1 s, held in the gripper. |
| Sample efficiency | Environment steps to reach 50 % and 80 % success, and area under the learning curve. |
| Time to success | Seconds per successful episode. |
| Safety | Peak finger–table normal force, any non-finger table contact, any self-collision, the minimum σ_min reached, and time within 5° of a joint limit. |
| Sheet handling | Maximum flex edge strain or crumple proxy, and slip during the lift. |
| Smoothness | Action rate, jerk, and q_cmd − q saturation (time at the force limit). |
| Robustness | Success on a held-out randomization range and under perturbations (sheet nudged mid-episode, added latency). |

### 4.6 Staged experiment design

> **Superseded for this project (3 Dec 2026):** the two-day plan actually run is in
> [`stage2_plan.md`](stage2_plan.md): 4 combinations × 2 seeds × 5M steps, no Stage 3, sensor
> ablations in Stage 4. The design below is the original full-scale version.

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

## 5. Open items

- The 30 mm cap lives in the gripper actuator's `ctrlrange` in `wxai_compliant.xml`, so it applies
  to every controller using that model. The real arm needs the same limit set in its driver or
  controller.
- ~~**Blocking:** in sim, the compliant finger does not get under the sheet.~~ Resolved on `mj4`:
  with real paper bending stiffness (MuJoCo 4.1) and a tilted approach, the pressed fingertip bends
  and the grasp lifts the sheet (§3.4). Straight down, the rigid left finger reaches the table
  first and the fingertip cannot bend.
- The chosen task's grip margin is small (0.028 N against a 0.02 N threshold) and its press depth
  sits where other gripper parts start touching the table (§3.4). C3/C4 force regulation during
  the close may widen both; re-check the task once they exist.
- Confirm which effort/current signals the real Trossen driver exposes. That decides whether
  C2–C4 can run on hardware or need a wrist F/T sensor.
