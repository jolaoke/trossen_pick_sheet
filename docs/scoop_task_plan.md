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
> below. §1 was recomputed for this task on 4 Dec 2026; §2 and §3.2 still describe the original
> one. The task lives in
> [`config/scoop_task.json`](../trossen_arm_mujoco/config/scoop_task.json); the fingertip–table
> friction is set in the scene.

**Original task.** The 10 cm × 10 cm, 80 gsm sheet lies at x ∈ [0.25, 0.35], y ∈ [−0.05, 0.05] on the table
(z = 0). Scoop its **right edge** (y = −0.05: the robot's right, looking from the base along +x) with
the gripper ideally **perpendicular to the table**, fingers pointing down, and the **gripper's centre
on the edge**. The opening is capped at **30 mm**, so the **left finger** rests on the paper about
15 mm in from the edge and the **right (compliant) finger** rests on the table about 15 mm outside
it. Closing the gripper slides the compliant finger under the edge and pinches the sheet against
the left finger. Then lift the sheet 0.5 m off the table.

The figures and numbers in §1 were **recomputed on 4 Dec 2026 for the configured task** (80°
approach, 34 mm per carriage, lift to 200 mm) by
[`task_space_analysis.py`](../trossen_arm_mujoco/scripts/task_space_analysis.py); the versions for
the original task (perpendicular pinch, 30 mm opening, 0.5 m lift) are in git history before that
date. §3.2's figures still come from
[`scoop_trajectories.py`](../trossen_arm_mujoco/scripts/scoop_trajectories.py) and the original
task. Rerun with (about 5 and 3 minutes):

```bash
MUJOCO_GL=egl .venv/bin/python trossen_arm_mujoco/scripts/task_space_analysis.py
MUJOCO_GL=egl .venv/bin/python trossen_arm_mujoco/scripts/scoop_trajectories.py
```

Raw numbers are in [`figures/summary.json`](figures/summary.json) and
[`figures/trajectories_summary.json`](figures/trajectories_summary.json).

![Grasp and lift poses of the nominal plan](figures/scene_poses.png)

*Left: the grasp pose of the nominal plan (sheet centred, no aiming error), with the compliant
fingertip pressed into the table outside the edge. Middle: close-up. Right: the top of the lift,
`ee_site` at 200 mm with the gripper turned 40 % of the way to level (kinematics only; the sheet is
not simulated in these renders).*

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
| g gripper | slide | joint 0 … 44 mm per carriage (mirrored). The XML caps the actuator at −2 … 15.6 mm; `ScoopEnv` widens the cap to the task's **34 mm** (67 mm between the finger faces), and the task closes to **−2 mm** | 1000 / 50 / 400 N |
| θ_f compliant distal finger | hinge | 0 … 80°, **unactuated** (k = 0.0036 N·m/rad) | — |

The controllable space is the 7 actuated position setpoints. θ_f is a passive state that the policy
can only observe; it bends about 50° when the fingertip is pressed 11 mm into the table at the
grasp. The valid subset 𝒞_free excludes self-collision, non-finger contact with the table, and
near-singular configurations (§2.1). Every episode starts at the home configuration (q = 0).

![Joint space](figures/joint_space.png)

*(a) Each joint's range, shaded by the fraction of uniform samples that are valid at that value,
with the gripper open at the task's 34 mm per carriage. q4 near ±90° is almost never valid: that is
the wrist singularity. (b) A 2-D slice through q1–q2 with the other joints held at the nominal grasp
pose (q0 = −0.20, q3 = −0.89, q4 = −0.17, q5 = −0.20; the star). A nearly closed elbow
(q2 ≲ 0.2–0.5 rad) self-collides; leaning the shoulder further forward puts a non-finger link on the
table, and the grasp sits about 0.2 rad of q1 inside that boundary. The yellow band is a singular
surface; the grasp is on its right-hand side, the same side as home. (c) The smallest singular value
of the scaled Jacobian. Of 60 000 uniform samples, **57.6 % are valid**, 7.3 % self-collide, 18.3 %
put a non-finger link on the table and 16.9 % are near-singular. (At the original 30 mm opening:
58.5 %, 7.3 %, 17.2 %, 17.0 %; the wider opening costs about 1 % to table contact.)*

### 1.2 Workspace

The workspace is the set of `ee_site` positions (midway between the fingertips) reachable by a
**valid** configuration: maximum horizontal reach 0.76 m, maximum height 0.84 m. The task uses a
small part of it. The grasp puts `ee_site` at (0.301, −0.028, −0.005) m: 22 mm inside the sheet's
right edge, because the compliant fingertip lands 12 mm outside the edge at an 80° approach, and
5 mm below the table surface, because the fingertip is pressed 11 mm into it. The lift is a
vertical column from there to `ee_site` at 200 mm.

![Workspace](figures/workspace.png)

*(a) Top view of valid EE positions, with the planned `ee_site` path from home and the grasp point
(star). (b) Side view through the grasp point's y. (c) Cross-section across the edge at the grasp
point's x, seen from the base. The lift column to 200 mm (dashed line) is well inside the sampled
workspace and about 0.64 m below its top, so the lift is far from the edge of reach. The path's
curved part is the joint-space approach from home; the straight vertical part is the descent, peel
and lift.*

### 1.3 Task space

The task is specified by a small set of **task coordinates**, which the scripted planner
(`plan_scoop`, §3) turns into a grasp pose, a lift and a gripper schedule. Values from
[`config/scoop_task.json`](../trossen_arm_mujoco/config/scoop_task.json):

| Symbol | Meaning | Nominal | Varied in the experiments |
|---|---|---|---|
| α | Approach angle: finger axis below horizontal (90° = straight down), leaning about the edge with the compliant fingertip leading | **80°** | — |
| g_open | Opening per carriage before the close | **34 mm** | — |
| d_out | Where the unbent compliant fingertip lands, outside the sheet's right edge | **12 mm** | aiming error: ±2 mm (task), ±8 mm (REALISTIC v2), ±5 mm (v1 REALISTIC) |
| d_press | Fingertip's lowest point commanded below the table (gives the 50° bend) | **11.0 mm** | table height ±3 mm (REALISTIC) changes the real press |
| g_closed | Gripper closed command per carriage | **−2 mm** | −3 … −1 mm in v1 REALISTIC only |
| Δz_close | Arm lowered while closing: half the fingertip's rise along the tilted closing axis | 0.5 × 34 mm × sin 10° ≈ 3 mm | — |
| Sheet placement | Shift along the edge, yaw | ±10 mm, ±5° | the same in every protocol |
| z_lift | `ee_site` height at the top of the lift | **200 mm** | — |
| Lift orientation | slerp from the grasp orientation toward level, in proportion to height, reaching level at 0.5 m | 40 % at 200 mm: finger angle 80° → 53° | — |
| t_hold | Hold at the top | **1 s** | — |

Success is scored on the physics, not on the plan: lifted (both fingers ≥ 0.02 N throughout the
hold), scooped (the tip goes under the sheet during the close) and clamped (paper forces along the
closing direction from both sides).

![Task space](figures/task_space.png)

*(a) The nominal plan sample by sample: distance from singularity (σ_min), finger angle and
`ee_site` height. (b) Whether the scripted planner finds a complete plan (every IK along it) by
sheet shift along the edge and approach angle. (c) The same by sheet yaw and aiming error.
(d) Lift: validity of `ee_site` heights above the table, at the grasp point's x and y, against the orientation along the
planner's slerp from the grasp orientation (left) to level (right), with the planned lift.*

**What the analysis shows:**

1. **The nominal plan is valid at every 20 ms sample** (no self-collision, no non-finger table
   contact, never near-singular, with the gripper at its planned opening). σ_min is lowest at the
   start of the approach from home, 0.033 m (threshold 0.02 m), and ≥ 0.081 m from the descent on.
2. **The planner is feasible far beyond the ranges used.** It finds a complete plan for every sheet
   shift from −30 to +30 mm at every approach angle from 55° to 90°, and for every yaw from −10° to
   +10° with aiming errors from −14 to +17 mm (task: ±10 mm, ±5°; REALISTIC v2: ±8 mm). Consistent
   with this, none of the 2,000 Stage 1 v2 test episodes failed to plan. Kinematics is not what
   limits the task; contact is (Stage 1).
3. **The lift needs the partial re-orientation.** At the grasp orientation (80°), valid poses reach
   only 175 mm above the table; at 200 mm the gripper must turn at least to about 78°, and higher up
   it must turn further toward level (about 60° at 0.3 m, 45° at 0.4 m). The planner's slerp, 40 % of
   the way to level at 200 mm (53°), stays inside the valid band all the way up, with margin on both
   sides.
4. **The lift is straight.** The peel and lift are Cartesian: `ee_site` moves 0.04 mm in x and
   0.01 mm in y over the climb to 200 mm, so the sheet isn't dragged sideways while it peels.
5. **The gripper housing is not a constraint at 80°.** As in the original analysis, the link_6
   collision box stays above the table at this approach; the pose sweep found the housing reaches
   the table only below about 46°.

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
(§3.2).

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
   a small offset of the centre from the edge (±3 mm), h ∈ [0, 5] mm, and g ≤ 30 mm (original task;
   the configured task's grasp is fixed by §1.3's coordinates). For the lift, sample heights up to
   the 200 mm target with the orientation inside the valid band of figure 1.3(d). Convert to an EE pose, solve multi-start IK, then validate. This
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
track: q_ref(t) for the six arm joints plus g_ref(t) for the gripper, sampled every 20 ms (50 Hz).

**One method throughout.** Every experiment on this branch (Stage 0, Stage 1 v1 and v2, Stage 2 v1
and v2) uses the same scripted planner, `plan_scoop` in
[`src/scoop_planner.py`](../trossen_arm_mujoco/src/scoop_planner.py). **The trajectory-generation
method was not varied in any experiment.** Controllers C0–C4 follow its reference (C0 replays it,
C1–C4 track it with their own outer loops), PPO combinations A–D add a bounded residual to a
controller that follows it, and E is warm-started by cloning it. The results are therefore
conditional on this reference; §3.3 lists what was not tested.

### 3.1 The trajectory used

A hybrid of joint-space and Cartesian segments, re-planned at every reset for the placed sheet
(about 0.17 s), always from home. Durations from
[`config/scoop_task.json`](../trossen_arm_mujoco/config/scoop_task.json); the nominal plan is
16.8 s long.

| Phase (code label) | Segment | Generation | Duration |
|---|---|---|---|
| approach | home → pre-grasp, 5 cm back along the finger axis from the grasp pose | joint-space, minimum-jerk (10τ³ − 15τ⁴ + 6τ⁵) | 2.5 s |
| descend | pre-grasp → grasp: fingertip 12 mm outside the edge, pressed 11 mm below the table, 80° approach | Cartesian straight line, damped-least-squares IK every 20 ms | 1.5 s |
| close | gripper 34 → −2 mm per carriage (minimum-jerk) while the arm lowers by half the fingertip's rise (≈ 3 mm) | Cartesian | 2.0 s |
| close (squeeze) | hold, gripper closed | — | 1.0 s |
| lift (peel) | 5 cm straight up | Cartesian | 2.0 s |
| lift | up to `ee_site` at 200 mm at 2.33 cm/s, orientation slerped 40 % of the way to level | Cartesian | 6.8 s |
| hold | hold at the top | — | 1.0 s |

- **Grasp pose:** multi-start IK on the arm model, accepted only if valid by §2.1's checks. The
  pre-grasp and every Cartesian sample are warm-started from the previous IK solution; the plan is
  rejected if any IK step fails (it never did in the 2,000 Stage 1 v2 test episodes, §1.3).
- **Validity along the plan:** checked after the fact in §1.3 (every sample valid, σ_min ≥ 0.033 m).
  Note that the planner's own validity checks use the library's default 15.6 mm opening, not the
  task's 34 mm; §1.3's sample-by-sample check uses the planned opening.
- **Perturbations aren't known to the planner.** It plans on the nominal world for the placed sheet
  (with the aiming error added to where the fingertip lands); table height, friction, servo gains
  and the other perturbations are applied after planning.

### 3.2 How the method was chosen (original task, kinematics only)

Before the task was settled, three generators were compared on the original task (perpendicular
pinch, 30 mm opening, 0.5 m lift) with [`scoop_trajectories.py`](../trossen_arm_mujoco/scripts/scoop_trajectories.py):
joint-space interpolation, Cartesian straight lines, and RRT-Connect for free-space segments with
Cartesian contact moves. Each planned from 5 starts × 5 grasp points and was checked sample by
sample; the home-start plans were also played in simulation. **This comparison scored kinematics
only: no method lifted the sheet then**, because the compliant fingertip didn't get under the sheet
in that task (resolved later by the pose sweep). It was not repeated on the configured task, and
success was never compared across methods.

![Trajectory comparison (original task)](figures/trajectories.png)

What it showed, and why the hybrid was chosen:

1. **Joint space has separate regions.** From starts on the far side of a singular surface
   (figure 1.1(b)), only joint interpolation and RRT found paths, and only with the singularity
   check off in free space. Cartesian interpolation is local and failed there. With every episode
   starting at home, on the same side as the grasp, this no longer arises.
2. **Cartesian segments are cleaner in contact.** Sideways fingertip drift during the descent was
   1.6 mm (joint interpolation) against 0.2–0.7 mm (Cartesian), and the Cartesian lift goes straight
   up instead of swinging out about 7 cm.
3. **The servos tracked every plan** (peak joint tracking error 0.06–0.075 rad), so the choice
   didn't hinge on trackability.

Hence the hybrid in §3.1: joint-space for the free-space approach from home, Cartesian for the
descent, close, peel and lift.

### 3.3 Not tested

- **No alternative trajectory on the configured task.** Joint-only or RRT-based plans,
  trajectory optimization (CHOMP / TrajOpt style, trading jerk, clearance and σ_min), and learned
  or demonstration-based generators (DMPs, ProMPs) were not run. Whether they would change
  success is unknown.
- **The reference's own parameters were fixed by the pose sweep** ([`pose_sweep.md`](pose_sweep.md))
  and not re-tuned per controller: approach angle, opening, press depth, timings, lift speed and the
  orientation schedule. Stage 1 found the nominal press has only 1–2 mm of margin, so a deeper
  press or a scripted downward search would likely change C0–C2's numbers (`stage1.md`, Limits).
- **Starts other than home** were out of scope, so the joint-space-region issue of §3.2 is untested
  on the configured task.
- **Learned trajectories:** E (v2) / D (v1) replace the reference with a policy's own setpoints,
  but start from a clone of it, so they don't test an independent generator either.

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
| Success | As configured (§1.3): the sheet scooped and clamped during the close, and lifted with `ee_site` at 200 mm and both fingers ≥ 0.02 N throughout the 1 s hold. (The original definition was a 0.5 m lift.) |
| Sample efficiency | Environment steps to reach 50 % and 80 % success, and area under the learning curve. |
| Time to success | Seconds per successful episode. |
| Safety | Peak finger–table normal force, any non-finger table contact, any self-collision, the minimum σ_min reached, and time within 5° of a joint limit. |
| Sheet handling | Maximum flex edge strain or crumple proxy, and slip during the lift. |
| Smoothness | Action rate, jerk, and q_cmd − q saturation (time at the force limit). |
| Robustness | Success on a held-out randomization range and under perturbations (sheet nudged mid-episode, added latency). |

### 4.6 Staged experiment design

> **Superseded for this project (3 Dec 2026):** the two-day plan actually run is in
> [`stage2.md`](stage2.md) (v1: 4 combinations × 2 seeds × 3M steps, plus B′) and, under the
> REALISTIC protocol, [`stage1_v2.md`](stage1_v2.md) and [`stage2_v2.md`](stage2_v2.md) (5
> combinations × 3 seeds); no Stage 3, sensor ablations in Stage 4. The design below is the
> original full-scale version.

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

- The gripper's actuator cap in `wxai_compliant.xml` is still 15.6 mm per carriage (30 mm between
  the finger faces); `ScoopEnv` widens it to the task's 34 mm at run time. The real arm needs the
  task's opening and closed command (−2 mm) set in its driver or controller.
- ~~**Blocking:** in sim, the compliant finger does not get under the sheet.~~ Resolved on `mj4`:
  with real paper bending stiffness (MuJoCo 4.1) and a tilted approach, the pressed fingertip bends
  and the grasp lifts the sheet (§3.4). Straight down, the rigid left finger reaches the table
  first and the fingertip cannot bend.
- The chosen task's grip margin is small (0.028 N against a 0.02 N threshold) and its press depth
  sits where other gripper parts start touching the table (§3.4). C3/C4 force regulation during
  the close may widen both; re-check the task once they exist.
- Confirm which effort/current signals the real Trossen driver exposes. That decides whether
  C2–C4 can run on hardware or need a wrist F/T sensor.
