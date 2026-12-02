"""Open the paper scene in the MuJoCo viewer with the arm holding a task pose.

The pose comes from the same IK + validity check as task_space_analysis.py; the
position actuators are commanded to it so the arm holds it while the sim runs.

    .venv/bin/python trossen_arm_mujoco/scripts/view_scoop_pose.py            # side pinch
    .venv/bin/python trossen_arm_mujoco/scripts/view_scoop_pose.py --pose lift
    .venv/bin/python trossen_arm_mujoco/scripts/view_scoop_pose.py --edge-x 0.27 --lean 15
"""

import argparse
import sys
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from task_space_analysis import (  # noqa: E402
    GRIP_OPEN, LIFT_HEIGHT, PAPER_CENTER, RIGHT_EDGE_Y, Arm, gripper_rotation, scoop_target,
    solve_valid,
)

parser = argparse.ArgumentParser()
parser.add_argument("--pose", choices=["scoop", "lift"], default="scoop")
parser.add_argument("--edge-x", type=float, default=PAPER_CENTER[0], help="contact point along the right edge (m)")
parser.add_argument("--lean", type=float, default=0.0, help="lean about the edge (deg)")
parser.add_argument("--pitch", type=float, default=90.0, help="pitch at the scoop (deg, 90 = straight down)")
args = parser.parse_args()

arm = Arm()
rng = np.random.default_rng(0)
p, R = scoop_target(args.edge_x, pitch=np.deg2rad(args.pitch), lean=np.deg2rad(args.lean))
q, label = solve_valid(arm, p, R, rng, starts=30)
if q is None:
    sys.exit(f"No valid scoop pose for these parameters (last rejection label {label}).")
if args.pose == "lift":
    q, label = solve_valid(arm, p + np.array([0, 0, LIFT_HEIGHT]), gripper_rotation(pitch=0.0), rng,
                           starts=30, seed=q)
    if q is None:
        sys.exit(f"No valid lift pose (last rejection label {label}).")
print("q =", np.round(q, 3))

# Fresh model/data for the live sim, with the arm placed at q and the actuators holding it.
model, data = arm.m, mujoco.MjData(arm.m)
data.qpos[:6] = q
data.qpos[6] = data.qpos[8] = GRIP_OPEN
data.ctrl[:6] = q
data.ctrl[6] = GRIP_OPEN
mujoco.mj_forward(model, data)

with mujoco.viewer.launch_passive(model, data) as viewer:
    # Look at the right edge from outside it (the -y side), slightly from the front.
    viewer.cam.lookat[:] = [args.edge_x, RIGHT_EDGE_Y, 0.08 if args.pose == "scoop" else 0.3]
    viewer.cam.distance = 0.6 if args.pose == "scoop" else 1.4
    viewer.cam.azimuth, viewer.cam.elevation = 60, -20
    while viewer.is_running():
        mujoco.mj_step(model, data)
        viewer.sync()
