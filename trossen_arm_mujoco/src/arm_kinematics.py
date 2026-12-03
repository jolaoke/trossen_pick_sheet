"""Kinematics, IK and pose validity for the WXAI compliant arm in the paper scene.

Moved here from scripts/task_space_analysis.py so the planner, the environment and the analysis
scripts share one implementation.
"""

from __future__ import annotations

from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SCENE = ROOT / "trossen_arm_mujoco/assets/wxai/scene_wxai_paper.xml"

ARM_DOF = 6
GRIP_OPEN = 0.0156  # per carriage: 30 mm between the finger inner faces (actuator ctrlrange cap)
# Bodies allowed to touch the table (the fingers) and the base, which rests on it.
FINGER_BODIES = {"finger_proximal_right", "finger_distal_right", "carriage_left", "carriage_right"}
ARM_BODIES = {
    "base_link", "link_1", "link_2", "link_3", "link_4", "link_5", "link_6",
} | FINGER_BODIES
# Rotational rows of J are scaled by this length so position and orientation are comparable.
CHAR_LENGTH = 0.2
SIGMA_MIN = 0.02  # m: below this the scaled Jacobian is treated as near-singular

# Paper: 10 cm square centred at (0.30, 0) on the table (z = 0).
PAPER_CENTER = np.array([0.30, 0.0])
PAPER_HALF = 0.05
# The task scoops the sheet's right edge: the robot's right (-y) looking from the base along +x.
RIGHT_EDGE_Y = PAPER_CENTER[1] - PAPER_HALF


class Arm:
    def __init__(self, scene: str | Path | None = None):
        self.m = mujoco.MjModel.from_xml_path(str(scene or SCENE))
        self.d = mujoco.MjData(self.m)
        m = self.m
        self.lo = m.jnt_range[:ARM_DOF, 0].copy()
        self.hi = m.jnt_range[:ARM_DOF, 1].copy()
        self.site = m.site("ee_site").id
        self.table = m.body("table").id
        body_names = [m.body(i).name for i in range(m.nbody)]
        self.arm_body = np.array([n in ARM_BODIES for n in body_names])
        self.finger_body = np.array([n in FINGER_BODIES for n in body_names])
        self.base = m.body("base_link").id
        self.jp = np.zeros((3, m.nv))
        self.jr = np.zeros((3, m.nv))

    def set_q(self, q, grip=GRIP_OPEN):
        self.d.qpos[:ARM_DOF] = q
        self.d.qpos[6] = grip  # right carriage
        self.d.qpos[8] = grip  # left carriage (mirrored by the equality constraint)
        self.d.qpos[7] = 0.0  # compliant distal hinge at rest

    def fk(self, q):
        self.set_q(q)
        mujoco.mj_kinematics(self.m, self.d)
        mujoco.mj_comPos(self.m, self.d)
        return self.d.site_xpos[self.site].copy(), self.d.site_xmat[self.site].reshape(3, 3).copy()

    def jac(self):
        mujoco.mj_jacSite(self.m, self.d, self.jp, self.jr, self.site)
        return np.vstack([self.jp[:, :ARM_DOF], CHAR_LENGTH * self.jr[:, :ARM_DOF]])

    def classify(self, q):
        """0 valid, 1 self-collision, 2 non-finger link touches table, 3 near-singular."""
        self.fk(q)
        # MuJoCo 4 doesn't place flex (paper) vertices in mj_kinematics; without this they all sit
        # at the origin and mj_collision makes ~4,600 vertex contacts (40 ms instead of 0.2 ms).
        mujoco.mj_flex(self.m, self.d)
        mujoco.mj_collision(self.m, self.d)
        m, d = self.m, self.d
        for c in d.contact[: d.ncon]:
            if c.geom1 < 0 or c.geom2 < 0:  # flex (paper) contacts
                continue
            b1, b2 = m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]
            if self.arm_body[b1] and self.arm_body[b2]:
                if not (self.finger_body[b1] and self.finger_body[b2]):
                    return 1
            elif self.table in (b1, b2):
                other = b2 if b1 == self.table else b1
                if self.arm_body[other] and not self.finger_body[other] and other != self.base:
                    return 2
        sigma = np.linalg.svd(self.jac(), compute_uv=False)
        return 3 if sigma[-1] < SIGMA_MIN else 0

    def ik(self, p_tgt, R_tgt, q0, iters=200, damping=0.02):
        q = q0.copy()
        for _ in range(iters):
            p, R = self.fk(q)
            e_rot = 0.5 * (np.cross(R[:, 0], R_tgt[:, 0]) + np.cross(R[:, 1], R_tgt[:, 1])
                           + np.cross(R[:, 2], R_tgt[:, 2]))
            err = np.concatenate([p_tgt - p, CHAR_LENGTH * e_rot])
            if np.linalg.norm(err[:3]) < 2e-3 and np.linalg.norm(e_rot) < np.deg2rad(2):
                return q, True
            J = self.jac()
            dq = J.T @ np.linalg.solve(J @ J.T + damping**2 * np.eye(6), err)
            q = np.clip(q + dq, self.lo, self.hi)
        return q, False


def _rot(axis, a):
    c, s = np.cos(a), np.sin(a)
    if axis == "x":
        return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
    if axis == "y":
        return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def gripper_rotation(pitch=np.pi / 2, lean=0.0, yaw=0.0):
    """EE frame for the side pinch at the right edge.

    pitch = 90 deg points the fingers (EE x-axis) straight down with the opening axis
    (EE y-axis) along world +y. Centred on the right edge, the compliant right finger
    sits on the table outside it and the left finger sits on the paper. pitch = 0 is level,
    fingers pointing away from the base. lean tilts the gripper about the edge (world x;
    positive angles the fingertips in under the paper), yaw turns the opening axis off
    the edge normal."""
    return _rot("z", yaw) @ _rot("x", lean) @ _rot("y", pitch)


def scoop_target(edge_x, pitch=np.pi / 2, lean=0.0, yaw=0.0, clearance=0.003):
    """EE pose with the gripper centre (ee_site, midway between the fingertips) on the
    right edge at height `clearance`: at 30 mm open each finger is 15 mm to one side."""
    R = gripper_rotation(pitch, lean, yaw)
    return np.array([edge_x, RIGHT_EDGE_Y, clearance]), R


def solve_valid(arm, p, R, rng, starts=12, seed=None):
    """Multi-start IK. Returns (q, 0) on a valid solution, else (None, label) with the
    label of the last converged-but-invalid solution, or -1 if IK never converged."""
    label = -1
    for k in range(starts):
        q0 = seed if (k == 0 and seed is not None) else rng.uniform(arm.lo, arm.hi)
        q, ok = arm.ik(p, R, q0)
        if ok:
            label = arm.classify(q)
            if label == 0:
                return q, 0
    return None, label
