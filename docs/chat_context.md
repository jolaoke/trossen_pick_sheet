# Chat context: scoop-and-lift paper with the WXAI compliant gripper

Hand-off notes to start a new thread with this chat's history. Written 3 Dec 2026, on branch
`mj4`. This is a structured transcript of the decisions, findings and current state, not a
verbatim log (the raw log is `~/.claude/projects/-home-charlotte-trossen-pick-sheet/f4c22827-6566-4b4b-acb9-2c1e87ede3a8.jsonl`).

## 1. Goal and constraints

- **Project:** a Trossen WXAI 6-DOF arm with a compliant (hinged) right fingertip picks a
  10 × 10 cm sheet of 80 gsm paper in MuJoCo by **scooping its right edge** with the fingertip,
  **clamping** it between the fingers and **lifting** it. The end goal is to compare feedback
  controllers (C0–C4), then combine the best with PPO.
- **Deadline:** two days to finish the project (from 3 Dec 2026).
- **Hard constraints from the user:**
  - The real arm is **position-controlled only** (no torque mode): every controller must output
    joint position setpoints. The gripper fingers move **symmetrically** (one actuator; one finger
    can't close alone).
  - Commit/push only when asked. Keep `MUJOCO_LOG.TXT` out of commits.
  - Episodes start at the home pose; random arm starts are an end-of-project robustness test, out
    of scope for now.
  - C5 (sheet-state feedback) was **cut** from the controller test: only C0–C4.

## 2. Setup facts

- Repo: `/home/charlotte/trossen_pick_sheet`, remote `github.com/jolaoke/trossen_pick_sheet`.
- Branches: `dec2branch` (MuJoCo 3.2.3 era work, pushed), **`mj4`** (current: MuJoCo 4.1.0;
  4 commits ahead of `origin/mj4`, not pushed), `main`, `charlotte`.
- Python env: `.venv` (uv). `mj4` pins `mujoco==4.1.0`, `dm_control>=1.0.53`, Python ≥ 3.11.
  Switching to `dec2branch` needs `uv sync` (back to 3.2.3).
- Viewer on this Wayland machine needs:
  `PYGLFW_LIBRARY=$PWD/.venv/lib/python3.12/site-packages/glfw/x11/libglfw.so` (Wayland
  warnings are harmless).
- Machine: 36 cores, 123 GB RAM, RTX 3060 (12 GB). `gymnasium`, `stable-baselines3`, `torch` are
  **not installed**.

## 3. Model and scene (current, `mj4`)

- Arm: `trossen_arm_mujoco/assets/wxai/wxai_compliant.xml`, position actuators (joint kp 200/200/200/100/50/50, kv 10/10/10/5/5/5; gripper kp 1000).
  Gripper command and carriage joints reach **−2 mm** (negative closed offset like the real
  robot); the actuator's open limit is 15.6 mm per carriage (30 mm gap) but the task raises it at
  runtime. `--grip-open` / "opening" values are **per carriage**; gap ≈ 2x − 1.3 mm.
  Compliant fingertip hinge `right_finger_joint`: range 0–80°, stiffness 0.0036.
- Scene: `assets/wxai/scene_wxai_paper.xml`. Defaults: **CG solver** (tol 1e-6, 400 iterations),
  **elliptic cone, impratio 10** (the pyramidal cone made the light paper vertices bounce), 2 ms
  step, `discrete` integrator (required by MuJoCo 4 flex elasticity). **Fingertip–table friction
  0.3** via explicit contact pairs (geoms `finger_distal_right_geom_0..3`); fingertip–paper and
  paper–table 0.4 (paper has `priority="1"`).
- Paper: `assets/paper.xml`, 8 × 8 flex grid, 0.8 g, 2 mm collision thickness, **real bending
  stiffness** (`young 4e9, thickness 1e-4, elastic2d="bend"`, MuJoCo 4.1). Under 3.2.3 elasticity
  did nothing for 2-D flex, so the sheet behaved like a napkin; that was the main reason for the
  upgrade.

## 4. How we got here (key findings, in order)

1. **Early grasps (3.2.3):** the compliant fingertip never got under the sheet; paper jitter came
   from the pyramidal friction cone (fixed with elliptic, impratio 10); fingers passed through the
   paper until `priority="1"` on the paper contact.
2. **Main branch's OSC demo succeeded** only with the full opening, soft (OSC) arm and CG solver;
   it was fragile (switching to Newton broke it).
3. **Pinch-slide on position control** worked with a wide opening and offset; an **80° approach**
   lets the fingertip bend (straight down, the rigid left finger hits the table first).
4. **Squeeze-out at lift** in 3.2.3: the rigid finger stalled on the table, then the gripper
   snapped shut.
5. **MuJoCo 4.1 upgrade** (branch `mj4`): real paper stiffness at 2 ms, faster than 3.2.3. A
   bug made `task_space_analysis` 200× slower (flex vertices not placed by `mj_kinematics`;
   fixed with `mj_flex`). dm_control had to go to 1.0.53.
6. **First task sweep** (gripper centred on the edge, success = both fingers touching): chose
   85°/36 mm/50° fingertip angle, but tracing showed it **did not scoop**; the sheet was only
   trapped between overlapping fingertip ends (0.03 N). The success test couldn't tell.
7. **The offset was decisive:** the compliant tip must start close to the edge so it gets under
   it before the rigid finger drags the sheet into it (a "race").
8. **Pose sweep** (`docs/pose_sweep.md`): swept opening 20–36 mm/carriage, approach 70–85°,
   fingertip **bend** 30–80°, tip start 4–20 mm outside the edge; success = lifted + scooped +
   clamped; staged 5/10/50 episodes. Bend 50° is what matters (30–40° ride over the edge); 85°
   can't bend enough; 70° can't land the rigid finger on the paper. 24 configurations went
   50/50.
9. **Adopted task:** 34 mm per carriage (67 mm gap), **80° approach**, **50° bend** (fingertip
   pressed **11.04 mm** below the table), compliant tip **12 mm outside** the edge, close to −2 mm
   over 2 s while the arm lowers half the tip's rise, 1 s squeeze, 5 cm peel, lift to **200 mm**
   (pitch turns 40 % toward level), hold 1 s. Stored in `trossen_arm_mujoco/config/scoop_task.json`.
10. **Stage 0** (`docs/stage0.md`): `ScoopEnv` + scripted baseline → **100/100**. Force estimate
    from tracking error: 0.78 N RMS vertical (r = 0.97); accurate while pressing (±0.4 N on
    6–9 N), noisy while moving (±1–2 N), blind to the 0.1 N grip. The close presses ~9 N down and
    ~9 N across; the fingertips squeeze each other with ~1 N during the hold.

## 5. Code map (`mj4`)

| Path | What |
|---|---|
| `trossen_arm_mujoco/config/scoop_task.json` | the adopted task (grasp, phases, lift, randomization, success thresholds) |
| `src/scoop_task.py` | `load_task()` → frozen dataclasses |
| `src/arm_kinematics.py` | `Arm` (FK, DLS IK, `classify` validity), `gripper_rotation`, `solve_valid`, scene constants |
| `src/trajectory.py` | `DT=0.02`, `min_jerk`, `joint_segment`, `cartesian_segment` |
| `src/scoop_planner.py` | `ScoopSim` (scene + contact bookkeeping: `contact_detail`, `place_paper`, `tip_geometry`), `PlanParams.from_task`, `plan_scoop`, `placement`, `tip_table_model` |
| `scoop_env.py` | `ScoopEnv` (Gymnasium-style; 50 Hz joint+gripper setpoints; obs 44; `reference_action()`; `force_estimate()`; `true_gripper_force()`; metrics in `info` at episode end) |
| `scripts/stage0_baseline.py` | runs the baseline, writes `results/stage0/`, draws `docs/figures/stage0/force_estimate.png` |
| `scripts/task_sweep.py` | sweeps: `calibrate`/`sweep`/`rerun` (first sweep), `calibrate2`/`stage` (pose sweep), `episode`, `view`, `task` (run the config), `view --task` |
| `scripts/pose_sweep_figures.py` | figures for `docs/pose_sweep.md` |
| `scripts/view_scoop_trajectory.py` | older viewer for leaned/fold plans (`--cg/--no-cg`, `--impratio`, `--lift-s`, `--close-offset-mm`) |
| `docs/scoop_task_plan.md` | the overall plan (spaces, pose/trajectory generation, controllers C0–C5, PPO integration modes I0–I5, staged experiment design §4.6); top note records the adopted task |
| `docs/pose_sweep.md`, `docs/stage0.md` | the pose sweep and Stage 0 write-ups |
| `results/task_sweep/`, `results/stage0/` | calibration/summary JSONs (per-episode `.jsonl` logs are gitignored) |

Commits on `mj4` (newest first): `49545f6` Stage 0 + planner library · `ce43813` task config +
scene friction · `f028fa8` pose sweep · `2220c5a` CG/elliptic defaults · `ce18565` MuJoCo 4.1
upgrade · `163e08e` (dec2branch) gripper offset and viewer options.

## 6. Useful commands

```bash
# Watch the adopted task
PYGLFW_LIBRARY=$PWD/.venv/lib/python3.12/site-packages/glfw/x11/libglfw.so .venv/bin/python trossen_arm_mujoco/scripts/task_sweep.py view --task --speed 0.25
# Run it for 20 sheet placements
.venv/bin/python trossen_arm_mujoco/scripts/task_sweep.py task --episodes 20
# Stage 0 baseline
.venv/bin/python trossen_arm_mujoco/scripts/stage0_baseline.py --episodes 100
```

## 7. In progress: Stage 1 (controllers, no learning)

A separate Claude session, **"Stage 1: controllers C0–C4 and perturbation tests"**
(`stage1-controllers`, id `local_dcb1f251-36b7-4550-8313-74036ed0024a`), is working in this
checkout on `mj4` (≤ 24 workers). At hand-off it had modified `scoop_env.py` and created
`src/scoop_controllers.py` (uncommitted). Its brief:

- **Perturbation hooks** in `ScoopEnv` (planner not told): (1) table height ±3 mm; (2) aiming
  error ±2→±8 mm; (3) fingertip hinge stiffness **×1 to ×2**; (4) friction 0.2–0.6 for
  fingertip–table, paper–table, fingertip–paper; (5) sheet stiffness 2–6 GPa; (6) servo kp ±30 %
  (estimator assumes nominal); (7) joint friction loss 0.05–0.2 N·m; (8) sensing noise ~0.5 mrad,
  latency 1–3 control steps; (9) gripper closed command −1 to −3 mm; (10) mid-episode disturbance
  (sheet nudge during the close, 2–5 N push during the lift).
- **Controllers** (all output joint setpoints): C0 scripted setpoints; C1 Cartesian DLS
  differential IK; C2 Cartesian admittance → C1 using the tracking-error force estimate; C3 hybrid
  force/position (regulate the fingertip normal force during descend/close); C4 setpoint offset
  q_cmd = q_ref + Kp⁻¹ Jᵀ F_des.
- **Tests:** gain tuning (staged 5/10/50), one-at-a-time perturbations (5–7 levels × C0–C4 × 20
  episodes; priority 1, 3, 2, 6, 4), combined ranking (200 episodes per controller). Results to
  `results/stage1/`, write-up `docs/stage1.md`.
- **Estimate:** about 2 h compute; most of day 1 including the build.

## 8. PPO plan (stages 2–5): agreed

The PPO plan was discussed and agreed after this file was first written. It's in
[`stage2_plan.md`](stage2_plan.md): read that, not the earlier draft. In short:

- 4 combinations (A: I2 on C0; B: I2 on the best force controller; C: I1 through C1; D: I5 with
  a behaviour-cloning warm start), 2 seeds each, 5M steps each, at 50 Hz. No Stage 3.
- Asymmetric actor-critic: the actor keeps the hinge angle (the real fingertip is assumed to have
  a sensor) and wrist-camera keypoints; the critic gets privileged sim state.
- Milestone + potential-based reward, γ 0.998; fixed PPO settings, no tuning; small initial
  action noise.
- Randomization: `MODERATE` → `TRAIN` curriculum; evaluation on `REALISTIC` with Stage 1's seeds.
- Task stays 200 mm / 1 s hold for training and evaluation.
- Overnight queue launched from the Claude session, checked hourly, checkpoints every 500k steps,
  resumable.
- Stage 4: sensor ablations (hinge, force estimate, keypoints), budget 2.5M vs 5M still open.

## 9. Open items and caveats

- Press depth has the least margin: at 11.04 mm the rigid finger is only 0.8 mm below the paper
  top; bend 50° is 4° from the fingertip's limit.
- Grip is 0.10 N (about 12× the sheet weight); the fingertips also squeeze each other with ~1 N.
- Whether the real Trossen servo has integral action (would hide steady contact force from the
  tracking error) and its kp are unknown; both decide whether C2–C4 transfer.
- The 2 mm paper collision thickness, 14 mm flex grid and fingertip–table friction 0.3 are model
  choices, not measurements. The user wanted the 2 mm thickness kept.
- Validity is checked only at the grasp pose, not along the path.
