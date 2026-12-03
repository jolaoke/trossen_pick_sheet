"""Scripted plan for the scoop-and-lift task, and the scene helpers it needs.

``plan_scoop`` turns the task's grasp (approach angle, opening, fingertip press, where the
compliant fingertip lands relative to the sheet edge) into joint and gripper setpoints through the
section-3.3 hybrid: joint-space approach from home, Cartesian descent, close while lowering the
arm, a vertical peel, and a Cartesian lift that turns the pitch toward level. ``ScoopSim`` holds
the model and the contact bookkeeping (which finger touches the paper, in which direction).

Moved here from scripts/task_sweep.py; the sweep, ScoopEnv and the controllers share it.

Usage:
    from trossen_arm_mujoco.src.scoop_planner import PlanParams, ScoopSim, placement, plan_scoop
    from trossen_arm_mujoco.src.scoop_task import load_task
    task = load_task()
    sim = ScoopSim()
    shift, yaw, aim_mm = placement(seed=0, task=task)
    edge = sim.place_paper(shift, yaw)
    (q_ref, g_ref, phase), why = plan_scoop(sim, PlanParams.from_task(task, aim_m=aim_mm / 1e3), edge, yaw)
"""

from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from trossen_arm_mujoco.src.arm_kinematics import ARM_DOF, PAPER_HALF, SCENE, Arm, gripper_rotation, solve_valid
from trossen_arm_mujoco.src.trajectory import DT, cartesian_segment, joint_segment, min_jerk

PHASES = ["approach", "descend", "close", "lift", "hold"]


def tip_table_model(mu, scene=SCENE):
    """Scene with the compliant fingertip's sliding friction against the table set to `mu`. The
    scene sets it to 0.3 with explicit fingertip-table contact pairs; this changes those pairs.
    (The first task sweep ran before the pairs existed, at the geoms' default of 1.0: pass 1.0 to
    reproduce it.) Fingertip-paper friction is unchanged (the paper's priority="1" value, 0.4)."""
    m = mujoco.MjModel.from_xml_path(str(scene))
    distal = m.body("finger_distal_right").id
    rows = [i for i in range(m.npair) if m.geom_bodyid[m.pair_geom1[i]] == distal]
    if not rows:
        raise RuntimeError("scene has no fingertip-table contact pairs")
    m.pair_friction[rows, :2] = mu
    return m


class ScoopSim:
    """Model plus contact bookkeeping. IK runs on arm.d, physics on its own MjData.

    :param tip_table_mu: Override the scene's fingertip-table sliding friction (None = scene's 0.3)
    """

    def __init__(self, tip_table_mu=None):
        self.arm = Arm()
        if tip_table_mu is not None:
            self.arm.m = tip_table_model(tip_table_mu)
            self.arm.d = mujoco.MjData(self.arm.m)
        m = self.m = self.arm.m
        self.d = mujoco.MjData(m)
        body = lambda n: m.body(n).id  # noqa: E731
        self.left = {g for g in range(m.ngeom) if m.geom_bodyid[g] == body("carriage_left")}
        self.right = {g for g in range(m.ngeom)
                      if m.geom_bodyid[g] in (body("finger_proximal_right"), body("finger_distal_right"))}
        self.distal = {g for g in range(m.ngeom) if m.geom_bodyid[g] == body("finger_distal_right")}
        gripper = {body(n) for n in ["link_6", "carriage_left", "finger_proximal_right"]}
        self.other = {g for g in range(m.ngeom) if m.geom_bodyid[g] in gripper}
        self.table = m.geom("table_top").id
        self.hinge = m.jnt_qposadr[m.joint("right_finger_joint").id]
        verts = m.flex_vertbodyid
        self.paper_qadr = np.array([m.jnt_qposadr[m.body_jntadr[b]] for b in verts])
        self.paper_rest = m.body_pos[verts].copy()
        self.ctrl_max0 = m.actuator_ctrlrange[6, 1]
        self._f = np.zeros(6)

    def tip_drop(self, open_m, R, p):
        """Height of ee_site above the compliant fingertip's lowest point (unbent), with the
        gripper at orientation R and opened to open_m per carriage."""
        geo = self.tip_geometry(open_m, R, p)
        return None if geo is None else geo[0]

    def tip_geometry(self, open_m, R, p):
        """(height of ee_site above the unbent compliant fingertip's lowest point,
        horizontal vector from ee_site to that point) at orientation R, opened to open_m."""
        arm, m = self.arm, self.m
        q0 = solve_valid(arm, p + [0, 0, 0.05], R, np.random.default_rng(0), starts=30)[0]
        if q0 is None:
            return None
        d = arm.d
        arm.set_q(q0, grip=open_m)
        mujoco.mj_kinematics(m, d)
        pts = []
        for g in self.distal:
            if m.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH or not m.geom_contype[g]:
                continue
            mid = m.geom_dataid[g]
            v = m.mesh_vert[m.mesh_vertadr[mid]:m.mesh_vertadr[mid] + m.mesh_vertnum[mid]]
            pts.append(v @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g])
        pts = np.vstack(pts)
        low = pts[pts[:, 2] < pts[:, 2].min() + 0.001].mean(axis=0)
        ee = d.site_xpos[arm.site]
        return float(ee[2] - pts[:, 2].min()), np.array([low[0] - ee[0], low[1] - ee[1], 0.0])

    def left_low_z(self):
        """Lowest point of the rigid left finger's collision boxes (world z)."""
        m, d = self.m, self.d
        corners = np.array([[a, b, c] for a in (-1, 1) for b in (-1, 1) for c in (-1, 1)])
        z = np.inf
        for g in self.left:
            if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX and m.geom_contype[g]:
                z = min(z, ((corners * m.geom_size[g]) @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g])[:, 2].min())
        return z

    def contact_detail(self):
        """Paper contacts per finger part as {part: [force, force-weighted paper->finger normal]},
        parts L (rigid left), tip (compliant distal), prox (compliant proximal); plus the
        table/paper force on parts that should not touch: the gripper housing, the rigid finger
        or the proximal part on the table, and the housing on the paper."""
        m, d = self.m, self.d
        parts = {"L": [0.0, np.zeros(3)], "tip": [0.0, np.zeros(3)], "prox": [0.0, np.zeros(3)]}
        other = 0.0
        for i in range(d.ncon):
            c = d.contact[i]
            g1, g2 = c.geom[0], c.geom[1]
            paper = g1 < 0 or g2 < 0
            if paper:
                g = g2 if g1 < 0 else g1
                if g in self.left:
                    key = "L"
                elif g in self.distal:
                    key = "tip"
                elif g in self.right:
                    key = "prox"
                elif g in self.other:
                    mujoco.mj_contactForce(m, d, i, self._f)
                    other += abs(self._f[0])
                    continue
                else:
                    continue
                mujoco.mj_contactForce(m, d, i, self._f)
                n = c.frame[:3] * (1.0 if g1 < 0 else -1.0)  # paper -> finger
                parts[key][0] += abs(self._f[0])
                parts[key][1] += abs(self._f[0]) * n
            elif self.table in (g1, g2):
                g = g2 if g1 == self.table else g1
                if g in self.other:  # housing, rigid finger, proximal part on the table
                    mujoco.mj_contactForce(m, d, i, self._f)
                    other += abs(self._f[0])
        return parts, other

    def place_paper(self, shift, yaw):
        """Sheet moved along x by `shift` and turned by `yaw` about its centre; returns the
        midpoint of its right edge."""
        c = self.paper_rest.mean(axis=0)
        rz = Rotation.from_euler("z", yaw).as_matrix()
        placed = (self.paper_rest - c) @ rz.T + c + [shift, 0, 0]
        for k, adr in enumerate(self.paper_qadr):
            self.d.qpos[adr:adr + 3] = placed[k] - self.paper_rest[k]
        edge = c + [shift, 0, 0] + rz @ [0, -PAPER_HALF, 0]
        return np.array([edge[0], edge[1], 0.0])

    def forces(self):
        """Paper normal force on each finger, and table/paper force on gripper parts other than
        the compliant fingertip."""
        m, d = self.m, self.d
        left = right = other = 0.0
        for i in range(d.ncon):
            c = d.contact[i]
            g1, g2 = c.geom[0], c.geom[1]
            paper = g1 < 0 or g2 < 0
            g = g2 if g1 < 0 or g1 == self.table else g1
            if not paper and self.table not in (g1, g2):
                continue
            if g not in self.left and g not in self.right and g not in self.other:
                continue
            mujoco.mj_contactForce(m, d, i, self._f)
            fn = abs(self._f[0])
            if paper:
                if g in self.left:
                    left += fn
                elif g in self.right:
                    right += fn
            if g in self.other or (paper and g in self.left):
                other += fn
        return left, right, other


def placement(seed, task=None, shift_mm=None, yaw_deg=None, aim_mm=None):
    """Sheet shift along the edge (m), yaw (rad) and aiming error perpendicular to the edge (mm),
    uniform within the task's randomization (or the given half-ranges)."""
    if task is not None:
        r = task.randomization
        shift_mm, yaw_deg, aim_mm = r.shift_along_edge_m * 1e3, r.yaw_deg, r.aim_error_m * 1e3
    rng = np.random.default_rng(seed)
    return (rng.uniform(-shift_mm, shift_mm) / 1e3, np.deg2rad(rng.uniform(-yaw_deg, yaw_deg)),
            rng.uniform(-aim_mm, aim_mm))


@dataclass(frozen=True)
class PlanParams:
    opening_m: float  # per-carriage open command
    approach_deg: float  # 90 = fingers straight down
    press_m: float  # compliant fingertip's lowest point commanded below the table
    tip_out_m: float | None  # unbent fingertip lands this far outside the edge; None = ee_site on the edge
    closed_m: float  # closed command per carriage
    lower_while_closing: float  # fraction of the fingertip's rise along the tilted closing axis
    close_push_m: float  # extra descent while closing
    t_approach: float
    t_descend: float
    t_close: float
    t_squeeze: float
    peel_m: float
    t_peel: float
    lift_z: float  # ee_site above the table at the top
    lift_speed: float
    level_at: float  # the pitch turns toward level in proportion to height, reaching it here
    t_hold: float

    @classmethod
    def from_task(cls, task, aim_m=0.0):
        """The configured task, with an aiming error added to where the fingertip lands."""
        g, ph = task.grasp, task.phases
        return cls(opening_m=g.opening_per_carriage_m, approach_deg=g.approach_deg, press_m=g.fingertip_press_m,
                   tip_out_m=g.tip_outside_edge_m + aim_m, closed_m=task.gripper.closed_m,
                   lower_while_closing=task.arm.lower_while_closing_fraction,
                   close_push_m=task.arm.extra_push_while_closing_m, t_approach=ph.approach_s,
                   t_descend=ph.descend_s, t_close=task.gripper.close_s, t_squeeze=task.gripper.squeeze_s,
                   peel_m=ph.peel_m, t_peel=ph.peel_s, lift_z=task.lift.ee_height_m,
                   lift_speed=ph.lift_speed_m_s, level_at=task.lift.pitch_level_at_m, t_hold=ph.hold_s)


def plan_scoop(sim, p: PlanParams, edge, yaw, through="all"):
    """((q_ref [N,6], g_ref [N], phase [N]), None), or (None, reason) if IK fails.

    through="descend" stops after the descent (plus 0.2 s), for press calibration."""
    arm = sim.arm
    lean = np.deg2rad(90 - p.approach_deg)
    R = gripper_rotation(lean=lean, yaw=yaw)
    geo = sim.tip_geometry(p.opening_m, R, edge)
    if geo is None:
        return None, "no valid grasp pose"
    drop, lateral = geo
    target = edge.copy()
    if p.tip_out_m is not None:
        outward = Rotation.from_euler("z", yaw).as_matrix() @ [0, -1.0, 0]
        target = edge + outward * p.tip_out_m - lateral
    pin = target + [0, 0, drop - p.press_m]
    q_pin, _ = solve_valid(arm, pin, R, np.random.default_rng(0), starts=30)
    if q_pin is None:
        return None, "no valid grasp pose"
    p_pre = pin - 0.05 * R[:, 0]
    q_pre, ok = arm.ik(p_pre, R, q_pin)
    if not ok:
        return None, "no pre-grasp pose"
    hold = lambda q, T: np.repeat(q[None], int(round(T / DT)), axis=0)  # noqa: E731
    approach = joint_segment(np.zeros(ARM_DOF), q_pre, p.t_approach)
    descend = cartesian_segment(arm, q_pre, p_pre, R, pin, R, p.t_descend)
    if descend is None:
        return None, "IK lost the descent"
    if through == "descend":
        segs = [approach, descend, hold(descend[-1], 0.2)]
    else:
        p_down = pin - [0, 0, p.lower_while_closing * p.opening_m * np.sin(lean) + p.close_push_m]
        down = cartesian_segment(arm, descend[-1], pin, R, p_down, R, p.t_close)
        peel = None if down is None else cartesian_segment(
            arm, down[-1], p_down, R, p_down + [0, 0, p.peel_m], R, p.t_peel)
        if peel is None:
            return None, "IK lost the close or peel"
        p_top = np.array([pin[0], pin[1], p.lift_z])
        frac = min(1.0, p.lift_z / p.level_at)
        R_top = Slerp([0, 1], Rotation.from_matrix([R, gripper_rotation(pitch=0.0, yaw=yaw)]))([frac]).as_matrix()[0]
        t_lift = (p.lift_z - (p_down[2] + p.peel_m)) / p.lift_speed
        lift = cartesian_segment(arm, peel[-1], p_down + [0, 0, p.peel_m], R, p_top, R_top, t_lift)
        if lift is None:
            return None, "IK lost the lift"
        segs = [approach, descend, np.vstack([down, hold(down[-1], p.t_squeeze)]),
                np.vstack([peel, lift]), hold(lift[-1], p.t_hold)]
    q_ref = np.vstack(segs)
    phase = np.concatenate([np.full(len(s), i) for i, s in enumerate(segs)])
    n_open = len(segs[0]) + len(segs[1])
    n_close = int(round(p.t_close / DT))
    g_ref = np.full(len(q_ref), p.opening_m)
    if through != "descend":
        g_ref[n_open:n_open + n_close] = p.opening_m + min_jerk(n_close) * (p.closed_m - p.opening_m)
        g_ref[n_open + n_close:] = p.closed_m
    return (q_ref, g_ref, phase), None
