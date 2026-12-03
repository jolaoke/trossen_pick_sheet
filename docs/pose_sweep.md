# Pose sweep: choosing the scoop grasp for the controller test

**Branch:** `mj4` (MuJoCo 4.1, real paper bending stiffness) · **Date:** 3 Dec 2026
**Scene:** `trossen_arm_mujoco/assets/wxai/scene_wxai_paper.xml` · **Arm:** position actuators only
**Code:** [`task_sweep.py`](../trossen_arm_mujoco/scripts/task_sweep.py) (`calibrate2`, `stage`, `view`),
figures from [`pose_sweep_figures.py`](../trossen_arm_mujoco/scripts/pose_sweep_figures.py)
**Data:** `results/task_sweep/v2/` (calibration, per-episode logs per round, `summary.json`)

## Result

**Adopted for the controller test:** 34 mm per carriage (67 mm between the finger faces), **80°
approach**, compliant fingertip bent **50°** (pressed 11.0 mm below the table), compliant tip
starting **12 mm outside** the sheet's right edge. It succeeded 50/50 in the final round, holding
the sheet with about 0.10 N per finger, and sits in the middle of the widest region of the sweep
where every neighbouring setting also succeeds.

![Recommended grasp](figures/pose_sweep/pose_sweep_recommended.png)

*Top: the recommended grasp in the sim. (1) The fingertip is pressed onto the table 12 mm
outside the edge and bends 49°, with the rigid finger on the sheet. (2) Early in the close the
bent tip slides under the edge and lifts it. (3) At the end of the close the sheet stands between
the finger faces. (4) Held at 200 mm. Bottom: the same episode (orange) against the previous
choice, 85° with the gripper centred on the edge (grey), which only traps the sheet. Left: paper
force on the compliant tip, positive when the paper is above the tip. Middle: grip on the weaker
finger. Right: how much of the rigid finger's paper force points along the closing direction.*

Watch it:

```bash
PYGLFW_LIBRARY=$PWD/.venv/lib/python3.12/site-packages/glfw/x11/libglfw.so .venv/bin/python trossen_arm_mujoco/scripts/task_sweep.py view --opening 34 --approach 80 --bend 50 --tip-out-mm 12 --tip-table-mu 0.3 --speed 0.25
```

The viewer loops and prints each phase and the outcome (minimum grip during the hold). Add
`--seed N` to see one of the randomized sheet placements.

The adopted task is stored in
[`config/scoop_task.json`](../trossen_arm_mujoco/config/scoop_task.json) (loaded by
[`src/scoop_task.py`](../trossen_arm_mujoco/src/scoop_task.py)); the fingertip–table friction of 0.3
is part of the scene (`scene_wxai_paper.xml`). Run or watch the configured task with:

```bash
.venv/bin/python trossen_arm_mujoco/scripts/task_sweep.py task --episodes 20
PYGLFW_LIBRARY=$PWD/.venv/lib/python3.12/site-packages/glfw/x11/libglfw.so .venv/bin/python trossen_arm_mujoco/scripts/task_sweep.py view --task --speed 0.25
```

## Why this sweep

The first sweep (§3.4 of [`scoop_task_plan.md`](scoop_task_plan.md)) fixed the gripper centre on
the edge and counted any lift that kept both fingers touching the paper as a success. Its winner
(85° approach, 36 mm, 50° fingertip angle) turned out not to scoop: the rigid finger dragged the
sheet edge outward into the compliant tip, the tip rode up on top, and the sheet ended up trapped
between the overlapping fingertip ends with 0.03 N. Tracing the earlier grasp that did work
(34 mm, 80°, gripper centre 20 mm in from the edge) showed the difference: when the compliant tip
starts close to the edge, it gets under it before the rigid finger has moved the sheet. This sweep
therefore adds where the tip starts and scores the scoop and the clamp directly.

## Swept parameters

| Parameter | Values | Definition |
|---|---|---|
| Gripper opening | 20–36 mm per carriage, 2 mm steps (39–71 mm gap) | Per-carriage command; gap between the finger faces ≈ 2x − 1.3 mm |
| Approach angle | 70°, 75°, 80°, 85° | Gripper angle to the table; 90° = fingers straight down. Leaning lowers the compliant fingertip |
| Fingertip bend | 30°, 40°, 50°, 60°, 70°, 80° | Rotation of the compliant fingertip's hinge when the close starts, set by how far the tip is pressed into the table (calibrated per opening and approach) |
| Tip start distance | 4, 8, 12, 16, 20 mm | How far outside the sheet edge the unbent compliant fingertip's lowest point lands, measured perpendicular to the edge |

A combination of opening, approach and bend is **reachable** if some press depth gives that bend
while the rigid left finger rests on the paper and no other part of the gripper (housing, rigid
finger, proximal part of the compliant finger) pushes on the table or paper with more than 2 N.
Bends of 60° and above were never reachable: the fingertip stops bending at about 50–54° before
other parts reach the table.

## Fixed parameters

| | Value |
|---|---|
| Sheet | 10 × 10 cm, 0.8 g, 8 × 8 flex grid; 2 mm collision thickness; bending stiffness of 80 gsm paper (4 GPa, 0.1 mm) |
| Friction | fingertip–table 0.3, fingertip–paper 0.4, paper–table 0.4 (elliptic cone, impratio 10) |
| Solver | CG, tolerance 1e-6, 400 iterations, 2 ms step, `discrete` integrator |
| Gripper close | open → −2 mm per carriage (the real robot's negative closed offset) over 2 s, then 1 s squeeze |
| Arm during the close | lowers by half the compliant tip's rise along the tilted closing direction; no extra push-down |
| Phases | joint-space approach 2.5 s → Cartesian descent 1.5 s → close 2 s + squeeze 1 s → 5 cm vertical peel over 2 s → lift to 200 mm at 2.3 cm/s with the pitch turning 40 % of the way to level → hold 1 s |
| Lift target | `ee_site` 200 mm above the table |
| Grasp point | middle of the sheet's right edge; gripper yaw square to the edge |
| Fingertip hinge | stiffness 0.0036, range 0–80° (model default) |
| Sheet placement per episode | shifted ±10 mm along the edge, turned ±5°, aiming error ±2 mm perpendicular to the edge; the planner aims at the placed edge |

**Success** needs all three:

1. **Lifted:** both fingers touch the paper with ≥ 0.02 N throughout the 1 s hold at 200 mm.
2. **Scooped:** during the close, the paper presses down on the compliant fingertip (contact force
   pointing at least 0.3 downward) for at least 0.05 s, so the tip was under the sheet.
3. **Clamped:** during the hold, the paper force on each finger points along the closing
   direction (force-weighted, at least 0.5), the two in opposite directions. This is a side clamp,
   not a sheet trapped between overlapping fingertips.

The thresholds were set from two traced episodes: the grasp that scooped (0.3 s with the tip
under the sheet, closing-direction share 0.71 / −0.94) and the trapped 85° grasp (no time under
the sheet, closing-direction share 0.06 / 0.06).

**Rounds.** Every reachable configuration ran 5 episodes; those with at least 2 successes ran
10 new episodes; those with at least 5 of 10 ran 50 new episodes, and ranking uses only that last
round. Each round uses new sheet placements, the same set for every configuration in it.

## Why the approach angle stays between 70° and 85°

**Not above 85°.** The scoop needs a bent fingertip (at least 30°), and a steeper approach can't
bend it. Straight down (90°), the rigid left finger reaches the table first: pressing 10 mm puts
16 N through it while the fingertip hinge moves less than 3°. At 85° the fingertip bends at most
19–36° (narrow to wide opening) before other parts touch the table, so only a 30° bend is
reachable, at openings of 28 mm and up, and it never scooped (0 of 125 episodes in round 1). The
rigid finger reaches the paper at the moment the unbent tip first touches the table only above
about 87–88°, where the tip can't bend at all.

**Not below 70°.** Leaning further puts the rigid finger higher: at 80° it already starts
5–10 mm above the paper when the tip touches the table, and the tip has to be pressed in until the
rigid finger comes down onto the sheet. At 70° that takes a press of 12 mm or more (it never
happens at 36 mm per carriage), by which point the fingertip is at its 50° limit. So no bend is
reachable at 70° (panel (a) below), and lower angles are worse. Earlier, below about 45–48° the
gripper housing itself reaches the table, and below about 55° there is no valid grasp pose.

## Results

![Pose sweep results](figures/pose_sweep/pose_sweep_results.png)

*(a) Fingertip bends reachable per opening and approach angle. (b) Configurations through the
rounds. (c) Round-1 success rate by setting, over all reachable configurations. (d–f) Round-1
successes for every opening and tip start distance at 75°, 80° and 85°; the recommended
configuration has an orange outline. (g) The 28 finalists in round 3, with 95 % intervals and the
median grip on the weaker finger. (h) Episode outcomes per round.*

**Calibration.** 19 of the 216 (opening, approach, bend) combinations are reachable, which gives
95 configurations with the five tip start distances. 49 combinations fail because the rigid finger
doesn't reach the paper before the tip runs out of bend, 146 because the bend is beyond the tip's
maximum, and 2 because other parts push on the table.

**Rounds** (2,155 episodes, about 18 minutes on 30 cores):

| Round | Configurations | Episodes each | Outcome |
|---|---|---|---|
| 1 | 95 | 5 | 30 had a success; 28 passed (≥ 2/5) |
| 2 | 28 | 10 | all 28 passed (≥ 5/10); 274 of 280 episodes succeeded |
| 3 | 28 | 50 | **24 configurations succeeded 50/50** (95 % interval 93–100 %) |

**What decides success** (round 1, all reachable configurations):

| Setting | Success rate |
|---|---|
| Bend 30° / 40° / **50°** | 0 % / 3 % / **87 %** |
| Approach 75° / 80° / 85° | 49 % / 33 % / 0 % |
| Tip 4 / 8 / 12 / 16 / 20 mm outside the edge | 35 / 33 / 32 / 26 / 17 % |

The fingertip bend decides it: at 30–40° the tip rides over the edge, at 50° it slides under. The
approach angle matters through the bend it allows (85° can't reach 50°). The tip start distance
matters much less, and only starts failing at 16–20 mm, where the rigid finger has time to drag
the sheet before the tip arrives.

**Finalists (round 3, 50 episodes each):**

| Approach | Openings | Tip start | Result | Grip (weaker finger) |
|---|---|---|---|---|
| 80°, bend 50° | 32, 34, 36 mm | 4–16 mm (34 and 36 mm also at 20 mm) | 50/50 each | 0.099–0.103 N |
| 75°, bend 50° | 22, 24, 26 mm | 4–12 mm (26 mm also at 16 mm) | 50/50 each | 0.100–0.113 N |
| 75°, bend 50° | 24 mm at 16 mm; 26 mm at 20 mm | | 47/50; 46/50 | 0.100–0.105 N |
| 80°, bend 50° | 32 mm at 20 mm | | 28/50 | 0.100 N |
| 80°, bend 40° | 24 mm at 4 mm | | 27/50 | 0.106 N |

Every finalist that succeeded held with about 0.10 N, three to four times the trapped grasp, with
the paper force along the closing direction from both sides.

**Choice.** 80° with 32–36 mm and tips 4–20 mm out is the widest block in which every setting
works (one exception: 32 mm at 20 mm out). 34 mm with the tip 12 mm out is its centre, so it
tolerates opening and placement errors in every direction. At this press the calibration leaves 4°
of bend before the fingertip stops bending (50° vs 54°), and no other part touches the table up to
a 12 mm press. The 75° block has slightly more grip (up to 0.113 N) but is narrower in tip start
distance.

## Caveats

- **Rigid finger contact is marginal.** At the chosen 11.0 mm press the rigid finger's lowest point
  is only 0.8 mm below the paper top; 1 mm shallower leaves it just above. The arm's lowering
  during the close still brings it down, but the press depth is the setting with least margin.
- **Bend 50° is near the fingertip's limit.** The hinge stiffness on the real gripper sets that
  limit; a stiffer or softer hinge than the model moves the whole map.
- **Grip is modest.** 0.10 N is about 12× the sheet's weight but small in absolute terms.
  Disturbances during a faster lift are not tested.
- **Simulation stand-ins.** The 2 mm paper collision thickness, the 14 mm flex grid and the
  fingertip–table friction of 0.3 are model choices, not measurements.
- **Validity** (§2.1 of the plan) is checked at the grasp pose only, and every episode starts at
  the home pose.
- **Reproducibility.** The run used `task_sweep.py` on top of commit `2220c5a` with the sweep code
  not yet committed; the summary records the seeds and every fixed value.
