# Stage 0: environment and scripted baseline

**Branch:** `mj4` · **Plan:** [`scoop_task_plan.md`](scoop_task_plan.md) §4.6 stage 0 · **Task:**
[`config/scoop_task.json`](../trossen_arm_mujoco/config/scoop_task.json), chosen by the
[pose sweep](pose_sweep.md)

Stage 0 builds the environment every controller and policy runs in, checks that the scripted
baseline completes the task, and checks that a force signal is available without a force sensor.

## Result

- The scripted baseline (the task's reference trajectory sent as joint setpoints: I0 with C0)
  **succeeds 100/100** with the task's randomization: lifted, scooped and clamped in every
  episode, with no table contact by non-finger links, no self-collision, no servo saturation and
  no instability.
- The **tracking-error force estimate** follows the true contact force on the gripper with a
  median RMS error of 0.78 N in the vertical direction (correlation 0.97) over the 100 episodes.
  It is accurate under the large, slow loads of pressing and closing and noisy while the arm
  moves; it cannot resolve the 0.1 N grip.

## Environment: `ScoopEnv`

[`trossen_arm_mujoco/scoop_env.py`](../trossen_arm_mujoco/scoop_env.py), Gymnasium-style
(`reset` → `(obs, info)`, `step` → `(obs, reward, terminated, truncated, info)`). It builds on three
library modules shared with the sweep scripts:

| Module | Contents |
|---|---|
| [`src/arm_kinematics.py`](../trossen_arm_mujoco/src/arm_kinematics.py) | `Arm` (FK, DLS IK, pose validity), `gripper_rotation`, `solve_valid`, scene constants |
| [`src/trajectory.py`](../trossen_arm_mujoco/src/trajectory.py) | min-jerk timing, joint and Cartesian segments |
| [`src/scoop_planner.py`](../trossen_arm_mujoco/src/scoop_planner.py) | `ScoopSim` (scene and contact bookkeeping), `PlanParams.from_task`, `plan_scoop`, `placement` |

| | |
|---|---|
| Task | `config/scoop_task.json`, loaded with `src/scoop_task.py`; the fingertip–table friction (0.3) is in the scene |
| Actions | 6 joint position setpoints + 1 gripper setpoint (per carriage), clipped to the actuator ranges, at 50 Hz. Each setpoint ramps linearly over the 20 ms step; physics runs at 2 ms. This is the C0 interface; C1–C5 wrap it |
| Reset | home pose; sheet shifted ±10 mm along the edge, turned ±5°, aiming error ±2 mm (seeded); the task's reference trajectory is planned for that placement |
| Observation (44) | joint positions and velocities, tracking error (setpoint − position), gripper position, fingertip hinge angle, estimated force at `ee_site` (3), sheet keypoints relative to `ee_site` (4 corners + edge midpoint, privileged), reference phase (one-hot, 5), time left |
| Episode | as long as the reference (16.8 s, 839 steps); terminates early only if the sim goes unstable |
| Success | the task's three checks: lifted (both fingers ≥ 0.02 N through the 1 s hold at 200 mm), scooped (paper above the fingertip during the close), clamped (paper forces along the closing direction from both sides) |
| Reward | placeholder (success bonus only); shaping is a later-stage decision |
| `reference_action()` | the scripted setpoint, so the baseline is `env.step(env.reference_action())` |

**Metrics** reported at the end of each episode (`info["metrics"]`): minimum grip on each finger
during the hold, time with the tip under the sheet, clamp direction, time any non-finger link
touches the table, self-collision time, peak fingertip–table force, minimum distance from
singularity σ_min, time within 5° of a joint limit, time any servo is at its force limit, peak
setpoint rate, and the force estimate's error against the true force.

### Force signal from the tracking error

The arm stays purely position-controlled. The estimate uses only the setpoint, the measured joint
position and velocity, the servo gains and the model:

τ_ext ≈ (qfrc_bias − qfrc_gravcomp) − (kp·(q_cmd − q) − kv·q̇)

the torque the servo produces beyond what the model's uncompensated gravity and Coriolis terms
explain. The end-effector force is the least-squares solution of Jᵀ·F = τ_ext. For comparison,
`info` carries the true net contact force on the gripper from the table and paper (sim only;
finger-on-finger contacts are internal and excluded).

![Force estimate](figures/stage0/force_estimate.png)

*One baseline episode. Left and middle: true (blue) and estimated (orange) contact force on the
gripper. Right: vertical estimate against the truth.*

| Phase | Vertical, true / estimated | Across the edge, true / estimated |
|---|---|---|
| Descend (arm moving, brief table contact) | 1.0 / 1.6 N (RMS error 1.3 N) | −0.3 / −0.7 N |
| Close (pressing, squeezing) | 6.3 / 6.2 N (RMS error 0.4 N) | 5.7 / 5.5 N |
| Lift (arm moving) | 0.6 / 0.7 N (RMS error 0.7 N, ±1–2 N oscillation) | 0.6 / 0.7 N |
| Hold (static, sheet only) | 0.0 / 0.1 N | 0.0 / 0.4 N |

What this means for the controllers:

- **C3 (force-regulated pressing) and C4 are feasible on this signal.** The press happens in the
  close phase, where the estimate is within about 0.4 N of loads of 6–9 N.
- **The estimate is unreliable while the arm moves**, from accelerations and the joints' 0.1 N·m
  friction, which the quasi-static formula ignores. A controller that uses it during motion needs
  filtering, a dead band, or the model's inertia term (which needs accelerations).
- **Grip force is invisible to it.** 0.1 N at the fingers is below the noise. Grip regulation
  would need the gripper's own tracking error, not the arm's.
- **On the real arm**, check whether the Trossen servo has integral action (it would hide steady
  contact forces) and calibrate kp; both decide whether this carries over.

## Baseline (I0 with C0): 100 episodes

| | |
|---|---|
| Success | **100/100** (lifted 100, scooped 100, clamped 100) |
| Grip on the weaker finger during the hold | median 0.100 N, minimum 0.0996 N |
| Peak fingertip–table force | median 8.3 N, max 8.7 N |
| Non-finger links on the table / self-collision | 0 / 0 episodes |
| Minimum σ_min | 0.044 m (threshold 0.02 m) |
| Time near a joint limit | 0.58 s, all at the start: the home pose has joints 1 and 2 at their limits |
| Servo saturation | none |
| Peak setpoint rate | 1.37 rad/s |
| Wall time | 57 s for 100 episodes on 30 cores (about 3× faster than real time per core) |

The environment reproduces the pose sweep: with the same sheet placements as the sweep's final
round it gives the same outcomes and grip forces (to 0.0001 N).

**Things the baseline shows that matter for Stage 1:**

- **The press is forceful.** The close phase puts about 9 N vertically and 9 N across the edge
  through the gripper, while the sheet is held with only 0.1 N. Most of the effort goes into
  pressing the fingertip into the table and dragging along it. Force-regulated pressing (C3) is
  the obvious place to reduce it.
- **The fingertips squeeze each other.** With the −2 mm closed command, the finger tips press on
  each other with about 1 N during the hold, beyond the sheet; the sheet itself gets 0.1 N.
- **The baseline has no margin to show.** At nominal settings it succeeds every time, so Stage 1
  can only separate controllers under perturbation (press or aiming error, hinge stiffness,
  friction, servo gains, sheet stiffness).

## Commands

```bash
# Baseline: 100 episodes, summary in results/stage0/, force figure in docs/figures/stage0/
.venv/bin/python trossen_arm_mujoco/scripts/stage0_baseline.py --episodes 100

# The configured task in the viewer
PYGLFW_LIBRARY=$PWD/.venv/lib/python3.12/site-packages/glfw/x11/libglfw.so .venv/bin/python trossen_arm_mujoco/scripts/task_sweep.py view --task --speed 0.25
```

## Known gaps

- Episodes always start at the home pose (by choice for now). Random starts (pose strategy 1) need
  the RRT approach for starts on the other side of the singular surface; they belong to the
  robustness tests at the end of the design process.
- Sheet keypoints in the observation are privileged (vertex positions); the real robot would need
  a camera or another estimate.

## Next: Stage 1 perturbation set (agreed 3 Dec 2026)

At nominal settings the scripted baseline never fails, so Stage 1 compares controllers under
perturbation. Each one is applied at reset (the planner is not told about it), swept one at a time
over 5–7 levels with the same seeds for every controller, then all drawn together at realistic
ranges for the overall ranking (staged 5 / 10 / 50 episodes, as in the pose sweep).

| # | Perturbation | Range | Tests |
|---|---|---|---|
| 1 | Table height offset | ±3 mm | the press margin (about 1 mm); force feedback C2–C4 |
| 2 | Aiming error perpendicular to the edge | ±2 → ±8 mm | where the tip lands; C5 |
| 3 | Fingertip hinge stiffness | ×1 – ×2 | the bend a given press produces (50° is near the limit); C3 |
| 4 | Friction: fingertip–table, paper–table, fingertip–paper | 0.2–0.6 each | sheet drag and tip sliding; all |
| 5 | Sheet bending stiffness | 2–6 GPa | how the edge rises; C5 |
| 6 | Servo gains kp (estimator assumes nominal) | ±30 % | bias in the tracking-error force estimate; C2–C4 |
| 7 | Joint friction loss | 0.05–0.2 N·m | noise in the force estimate; C2–C4 |
| 8 | Sensing noise and latency | ~0.5 mrad; 1–3 control steps | force loops' sensitivity to delay |
| 9 | Gripper closed command | −1 to −3 mm | the squeeze; all |
| 10 | Mid-episode disturbance | sheet nudged during the close, or a 2–5 N push during the lift | reaction vs calibration; C1–C5 vs C0 |

Report per controller and perturbation the success-rate curve and the tolerance (largest
magnitude still at ≥ 90 % success). Priority if the budget is tight: 1, 3, 2, 6, 4.
