"""Sweep the scoop task definition: gripper opening x approach angle x fingertip angle.

Each episode plays the leaned edge grasp that lifted the sheet (view_scoop_trajectory.py --lean
... --keep-tip-down 0.5 --slow) on the position actuators, with the gripper centre on the sheet's
right edge, and scores it:

    approach  2.5 s  joint space, home -> 5 cm back along the finger axis
    descend   1.5 s  Cartesian line onto the edge, pressed `press` below the table so the
                     compliant fingertip bends to the target angle
    close     3.0 s  gripper open -> -2 mm over 2 s while the arm lowers by half the fingertip's
                     rise along the tilted closing direction, then 1 s squeeze
    lift      8.5 s  5 cm vertical peel over 2 s, then up to LIFT_Z (ee_site above the table) at
                     the same speed as the working 5 -> 12 cm lift, turning the pitch toward level
                     as in plan section 3 (pointing down, IK runs out at 13-18 cm)
    hold      1.0 s

Success: both fingers touch the paper with >= 0.02 N (contact normal force, summed per finger)
throughout the hold.

Terms:
    opening   per-carriage command (mm); the gap between the finger faces is about 2x - 1.3 mm
    approach  gripper angle to the table (deg); 90 = fingers straight down (lean = 90 - approach)
    tip       compliant fingertip angle to the table when the close starts (deg) = approach - bend.
              Set through the press depth, from a calibration table (`calibrate`).

Each configuration runs the same N sheet placements (shift along the edge +-10 mm, yaw +-5 deg,
seeded per episode index), and the planner aims at the placed edge.

Usage:
    .venv/bin/python trossen_arm_mujoco/scripts/task_sweep.py calibrate
    .venv/bin/python trossen_arm_mujoco/scripts/task_sweep.py episode --opening 34 --approach 80 --tip 50
    .venv/bin/python trossen_arm_mujoco/scripts/task_sweep.py task --episodes 20
    .venv/bin/python trossen_arm_mujoco/scripts/task_sweep.py view --task --speed 0.25
    .venv/bin/python trossen_arm_mujoco/scripts/task_sweep.py sweep --episodes 10
    .venv/bin/python trossen_arm_mujoco/scripts/task_sweep.py rerun --top 10 --episodes 100
"""

from __future__ import annotations

import argparse
import itertools
import json
import multiprocessing as mp
import subprocess
import sys
import time
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

sys.path.insert(0, str(Path(__file__).resolve().parent))
from scoop_trajectories import DT, cartesian_segment, joint_segment, min_jerk  # noqa: E402
from task_space_analysis import ARM_DOF, PAPER_HALF, ROOT, SCENE, Arm, gripper_rotation, solve_valid  # noqa: E402

sys.path.insert(0, str(ROOT))
from trossen_arm_mujoco.src.scoop_task import DEFAULT_PATH as TASK_PATH, load_task  # noqa: E402

OUT = ROOT / "results" / "task_sweep"

OPENINGS_MM = list(range(20, 37, 2))
APPROACHES_DEG = list(range(55, 91, 5))
TIPS_DEG = list(range(30, 91, 10))
PRESS_GRID_MM = np.arange(-2.0, 14.01, 1.0)  # compliant fingertip below the table

LIFT_Z = 0.20  # m, ee_site above the table at the top
CLOSED = -0.002  # m per carriage: negative closed offset, as on the real robot
KEEP_TIP_DOWN = 0.5
CLOSE_PUSH_MM = 0.0  # extra descent while closing, on top of KEEP_TIP_DOWN (set per run)
T_APPROACH, T_DESCEND, T_CLOSE, T_SQUEEZE, T_PEEL, T_HOLD = 2.5, 1.5, 2.0, 1.0, 2.0, 1.0
PEEL_M = 0.05
LIFT_SPEED = 0.07 / 3.0  # m/s: the working lift went 5 -> 12 cm in 3 s
LEVEL_AT = 0.5  # m: pitch reaches level at this height (plan section 3), so 40 % of the way at 0.2 m
SHIFT_MM, YAW_DEG = 10.0, 5.0
GRIP_MIN_N = 0.02
MAX_OTHER_FORCE_N = 2.0  # calibration: press no deeper once other gripper parts push this hard
PHASES = ["approach", "descend", "close", "lift", "hold"]


# ------------------------------------------------------------------------------------ setup

class Sim:
    """One model per worker: IK on arm.d, physics on its own MjData."""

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
        midpoint of its right edge and the edge yaw."""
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


def tip_table_model(mu):
    """Scene with the compliant fingertip's sliding friction against the table set to `mu`. The
    scene sets it to 0.3 with explicit fingertip-table contact pairs; this changes those pairs.
    (The first sweep ran before the pairs existed, at the geoms' default of 1.0: pass 1.0 to
    reproduce it.) Fingertip-paper friction is unchanged (the paper's priority="1" value, 0.4)."""
    m = mujoco.MjModel.from_xml_path(str(SCENE))
    distal = m.body("finger_distal_right").id
    rows = [i for i in range(m.npair) if m.geom_bodyid[m.pair_geom1[i]] == distal]
    if not rows:
        raise RuntimeError("scene has no fingertip-table contact pairs")
    m.pair_friction[rows, :2] = mu
    return m


SIM: Sim | None = None


def _init_worker(tip_table_mu=None, close_push_mm=0.0, task_path=None):
    global SIM, CLOSE_PUSH_MM
    SIM = Sim(tip_table_mu)
    CLOSE_PUSH_MM = close_push_mm
    if task_path is not None:
        apply_task(load_task(task_path))


def apply_task(task):
    """Set this module's phase, lift, randomization and success constants from a ScoopTask, so
    plan/simulate2/_episode2_job run exactly the configured task."""
    g = globals()
    g.update(CLOSED=task.gripper.closed_m, T_CLOSE=task.gripper.close_s, T_SQUEEZE=task.gripper.squeeze_s,
             KEEP_TIP_DOWN=task.arm.lower_while_closing_fraction,
             CLOSE_PUSH_MM=task.arm.extra_push_while_closing_m * 1e3,
             T_APPROACH=task.phases.approach_s, T_DESCEND=task.phases.descend_s, PEEL_M=task.phases.peel_m,
             T_PEEL=task.phases.peel_s, LIFT_SPEED=task.phases.lift_speed_m_s, T_HOLD=task.phases.hold_s,
             LIFT_Z=task.lift.ee_height_m, LEVEL_AT=task.lift.pitch_level_at_m,
             SHIFT_MM=task.randomization.shift_along_edge_m * 1e3, YAW_DEG=task.randomization.yaw_deg,
             AIM_MM=task.randomization.aim_error_m * 1e3, GRIP_MIN_N=task.success.grip_min_n,
             SCOOP_NZ=task.success.scoop_normal_z, SCOOP_S=task.success.scoop_min_s,
             CLAMP_ALONG=task.success.clamp_along)
    if task.scene.resolve() != Path(SCENE).resolve():
        raise ValueError(f"task scene {task.scene} differs from {SCENE}")


def task_job(task, seed):
    """Episode job tuple for the configured task (mm / deg units, as the sweep uses)."""
    gr = task.grasp
    return (round(gr.opening_per_carriage_m * 1e3), gr.approach_deg, gr.fingertip_bend_deg,
            gr.tip_outside_edge_m * 1e3, gr.fingertip_press_m * 1e3, seed)


def run_task(task_path, episodes, seed0, workers):
    """Run the configured task for `episodes` sheet placements and print the success checks."""
    task = load_task(task_path)
    jobs = [task_job(task, seed0 + i) for i in range(episodes)]
    with mp.Pool(min(workers, episodes), _init_worker, (None, 0.0, task_path)) as pool:
        rows = pool.map(_episode2_job, jobs, chunksize=1)
    s = summarize2(rows)[0]
    print(f"{task.name}: {s['success']}/{s['n']} success [{s['ci95'][0]:.2f}-{s['ci95'][1]:.2f}]; lifted {s['lifted']}, "
          f"scooped {s['scooped']}, clamped {s['clamped']}; median grip {s['grip_median']} N; outcomes {s['outcomes']}")
    return s


# ------------------------------------------------------------------------------------ plan

def plan(sim, opening_mm, approach_deg, press_mm, edge, yaw, through="all", tip_out_mm=None):
    """q_ref [N,6], g_ref [N], phase [N]; None (with a reason) if IK fails.

    With tip_out_mm, the gripper is placed so the unbent compliant fingertip's lowest point lands
    tip_out_mm outside the edge (perpendicular to it); otherwise ee_site goes on `edge`."""
    arm = sim.arm
    lean = np.deg2rad(90 - approach_deg)
    R = gripper_rotation(lean=lean, yaw=yaw)
    geo = sim.tip_geometry(opening_mm / 1e3, R, edge)
    if geo is None:
        return None, "no valid grasp pose"
    drop, lateral = geo
    target = edge.copy()
    if tip_out_mm is not None:
        outward = Rotation.from_euler("z", yaw).as_matrix() @ [0, -1.0, 0]
        target = edge + outward * tip_out_mm / 1e3 - lateral
    # press_mm is how far the compliant fingertip's lowest point is commanded below the table.
    p = target + [0, 0, drop - press_mm / 1e3]
    q_pin, _ = solve_valid(arm, p, R, np.random.default_rng(0), starts=30)
    if q_pin is None:
        return None, "no valid grasp pose"
    p_pre = p - 0.05 * R[:, 0]
    q_pre, ok = arm.ik(p_pre, R, q_pin)
    if not ok:
        return None, "no pre-grasp pose"
    hold = lambda q, T: np.repeat(q[None], int(round(T / DT)), axis=0)  # noqa: E731
    approach = joint_segment(np.zeros(ARM_DOF), q_pre, T_APPROACH)
    descend = cartesian_segment(arm, q_pre, p_pre, R, p, R, T_DESCEND)
    if descend is None:
        return None, "IK lost the descent"
    if through == "descend":
        segs = [approach, descend, hold(descend[-1], 0.2)]
    else:
        open_m = opening_mm / 1e3
        p_down = p - [0, 0, KEEP_TIP_DOWN * open_m * np.sin(lean) + CLOSE_PUSH_MM / 1e3]
        down = cartesian_segment(arm, descend[-1], p, R, p_down, R, T_CLOSE)
        peel = None if down is None else cartesian_segment(
            arm, down[-1], p_down, R, p_down + [0, 0, PEEL_M], R, T_PEEL)
        if peel is None:
            return None, "IK lost the close or peel"
        # Pitch toward level in proportion to height, as in plan section 3 (level at LEVEL_AT).
        p_top = np.array([p[0], p[1], LIFT_Z])
        frac = min(1.0, LIFT_Z / LEVEL_AT)
        R_top = Slerp([0, 1], Rotation.from_matrix([R, gripper_rotation(pitch=0.0, yaw=yaw)]))([frac]).as_matrix()[0]
        t_lift = (LIFT_Z - (p_down[2] + PEEL_M)) / LIFT_SPEED
        lift = cartesian_segment(arm, peel[-1], p_down + [0, 0, PEEL_M], R, p_top, R_top, t_lift)
        if lift is None:
            return None, "IK lost the lift"
        segs = [approach, descend, np.vstack([down, hold(down[-1], T_SQUEEZE)]),
                np.vstack([peel, lift]), hold(lift[-1], T_HOLD)]
    q_ref = np.vstack(segs)
    phase = np.concatenate([np.full(len(s), i) for i, s in enumerate(segs)])
    open_m = opening_mm / 1e3
    n_open = len(segs[0]) + len(segs[1])
    n_close = int(round(T_CLOSE / DT))
    g_ref = np.full(len(q_ref), open_m)
    if through != "descend":
        g_ref[n_open:n_open + n_close] = open_m + min_jerk(n_close) * (CLOSED - open_m)
        g_ref[n_open + n_close:] = CLOSED
    return (q_ref, g_ref, phase), None


def simulate(sim, q_ref, g_ref, phase, opening_mm, log_every=0.1, stop_at_phase=None):
    m, d = sim.m, sim.d
    m.actuator_ctrlrange[6, 1] = max(sim.ctrl_max0, opening_mm / 1e3)
    d.qpos[:ARM_DOF] = q_ref[0]
    d.qpos[6] = d.qpos[8] = g_ref[0]
    d.ctrl[:ARM_DOF], d.ctrl[6] = q_ref[0], g_ref[0]
    mujoco.mj_forward(m, d)
    t_ref = np.arange(len(q_ref)) * DT
    log, hold_min, tip_at_close, unstable = [], [np.inf, np.inf], None, False
    next_log = 0.0
    while d.time < t_ref[-1]:
        t = d.time
        k = min(int(t / DT), len(phase) - 1)
        if stop_at_phase is not None and phase[k] >= stop_at_phase:
            break
        d.ctrl[:ARM_DOF] = [np.interp(t, t_ref, q_ref[:, j]) for j in range(ARM_DOF)]
        d.ctrl[6] = np.interp(t, t_ref, g_ref)
        mujoco.mj_step(m, d)
        if not np.isfinite(d.qpos).all() or d.warning[mujoco.mjtWarning.mjWARN_BADQACC].number:
            unstable = True
            break
        if tip_at_close is None and phase[k] == 2:
            tip_at_close = float(np.degrees(d.qpos[sim.hinge]))
        if phase[k] == 4:
            fl, fr, _ = sim.forces()
            hold_min = [min(hold_min[0], fl), min(hold_min[1], fr)]
        if t >= next_log:
            next_log += log_every
            fl, fr, fo = sim.forces()
            v = d.flexvert_xpos
            log.append([round(t, 2), int(phase[k]), d.site_xpos[sim.arm.site][2], v[:, 2].max(),
                        v[:, 2].mean(), fl, fr, fo, float(np.degrees(d.qpos[sim.hinge]))])
    return dict(log=log, hold_min=hold_min, bend_at_close=tip_at_close, unstable=unstable)


# ------------------------------------------------------------------------------------ calibrate

def _calib_job(job):
    opening, approach, press = job
    sim = SIM
    mujoco.mj_resetData(sim.m, sim.d)
    edge = sim.place_paper(0.0, 0.0)
    res, why = plan(sim, opening, approach, press, edge, 0.0, through="descend")
    if res is None:
        return dict(opening=opening, approach=approach, press=press, error=why)
    q_ref, g_ref, phase = res
    simulate(sim, q_ref, g_ref, phase, opening)
    _, _, other = sim.forces()
    return dict(opening=opening, approach=approach, press=press,
                bend=float(np.degrees(sim.d.qpos[sim.hinge])), other_n=other)


def calibrate(workers):
    jobs = list(itertools.product(OPENINGS_MM, APPROACHES_DEG, PRESS_GRID_MM.tolist()))
    with mp.Pool(workers, _init_worker) as pool:
        rows = pool.map(_calib_job, jobs, chunksize=4)
    table = {}
    for opening, approach in itertools.product(OPENINGS_MM, APPROACHES_DEG):
        pts = sorted((r for r in rows if r["opening"] == opening and r["approach"] == approach),
                     key=lambda r: r["press"])
        ok = [r for r in pts if "error" not in r and r["other_n"] <= MAX_OTHER_FORCE_N]
        for tip in TIPS_DEG:
            key = f"{opening},{approach},{tip}"
            want = approach - tip  # bend needed
            if want < 0:
                table[key] = dict(feasible=False, reason="tip steeper than the approach")
                continue
            if not ok:
                errs = {r.get("error", "other parts on the table") for r in pts}
                table[key] = dict(feasible=False, reason="; ".join(sorted(errs)))
                continue
            presses = np.array([r["press"] for r in ok])
            bends = np.maximum.accumulate(np.array([r["bend"] for r in ok]))
            if bends[-1] < want - 2.0:
                table[key] = dict(feasible=False, reason=f"max bend {bends[-1]:.0f} deg < {want} deg")
                continue
            i = int(np.searchsorted(bends, want - 1e-9))
            if i == 0:
                press = float(presses[0])
            else:
                b0, b1 = bends[i - 1], bends[min(i, len(bends) - 1)]
                p0, p1 = presses[i - 1], presses[min(i, len(presses) - 1)]
                press = float(p0 if b1 == b0 else p0 + (want - b0) / (b1 - b0) * (p1 - p0))
            table[key] = dict(feasible=True, press_mm=round(press, 2), bend_target=want)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "calibration_raw.json").write_text(json.dumps(rows))
    (OUT / "calibration.json").write_text(json.dumps(table, indent=1))
    n = sum(v["feasible"] for v in table.values())
    print(f"calibration: {n} of {len(table)} (opening, approach, tip) combinations reachable -> {OUT / 'calibration.json'}")


# ------------------------------------------------------------------------------------ episodes

def placement(seed):
    rng = np.random.default_rng(seed)
    return rng.uniform(-SHIFT_MM, SHIFT_MM) / 1e3, np.deg2rad(rng.uniform(-YAW_DEG, YAW_DEG))


def _episode_job(job):
    opening, approach, tip, press, seed, offset_mm = job
    sim = SIM
    mujoco.mj_resetData(sim.m, sim.d)
    shift, yaw = placement(seed)
    edge = sim.place_paper(shift, yaw)
    # Gripper centre moved in from the edge (0 in the sweep), perpendicular to the placed edge.
    edge = edge + Rotation.from_euler("z", yaw).as_matrix() @ [0, offset_mm / 1e3, 0]
    out = dict(opening=opening, approach=approach, tip=tip, press=press, seed=seed, offset_mm=offset_mm,
               shift_mm=round(shift * 1e3, 2), yaw_deg=round(np.degrees(yaw), 2))
    res, why = plan(sim, opening, approach, press, edge, yaw)
    if res is None:
        return out | dict(outcome="unreachable", detail=why, success=False)
    q_ref, g_ref, phase = res
    r = simulate(sim, q_ref, g_ref, phase, opening)
    log = np.array(r["log"])
    bend = r["bend_at_close"]
    out.update(tip_at_close=None if bend is None else round(approach - bend, 1), log=r["log"])
    if r["unstable"]:
        return out | dict(outcome="unstable", success=False)
    both = (log[:, 5] >= GRIP_MIN_N) & (log[:, 6] >= GRIP_MIN_N)
    success = bool(min(r["hold_min"]) >= GRIP_MIN_N)
    grasped_after_close = bool(both[log[:, 1] == 3][:3].any()) if (log[:, 1] == 3).any() else False
    if success:
        outcome = "success"
    elif not grasped_after_close:
        outcome = "not grasped"
    else:
        lift = log[log[:, 1] >= 3]
        lost = lift[~((lift[:, 5] >= GRIP_MIN_N) & (lift[:, 6] >= GRIP_MIN_N))]
        outcome = "lost in lift" if len(lost) and lost[0, 1] == 3 else "lost in hold"
        if len(lost):
            out["lost_at_ee_z_mm"] = round(float(lost[0, 2]) * 1e3, 1)
    return out | dict(outcome=outcome, success=success,
                      hold_min_force=[round(float(f), 4) for f in r["hold_min"]],
                      paper_max_z_mm=round(float(log[:, 3].max()) * 1e3, 1))


def git_sha():
    return subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"],
                          capture_output=True, text=True).stdout.strip()


def run_configs(configs, episodes, seed0, workers, name, offset_mm=0.0, press_mm=None, tip_table_mu=None,
                close_push_mm=0.0):
    calib = json.loads((OUT / "calibration.json").read_text())
    jobs, skipped = [], []
    for opening, approach, tip in configs:
        c = calib[f"{opening},{approach},{tip}"]
        if press_mm is not None:
            c = dict(feasible=True, press_mm=press_mm)
        if not c["feasible"]:
            skipped.append(dict(opening=opening, approach=approach, tip=tip, reason=c["reason"]))
            continue
        jobs += [(opening, approach, tip, c["press_mm"], seed0 + i, offset_mm) for i in range(episodes)]
    print(f"{name}: {len(configs) - len(skipped)} reachable configurations x {episodes} episodes = "
          f"{len(jobs)} episodes ({len(skipped)} unreachable), {workers} workers", flush=True)
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"{name}_episodes.jsonl"
    rows = []
    with mp.Pool(workers, _init_worker, (tip_table_mu, close_push_mm)) as pool, path.open("w") as f:
        for i, row in enumerate(pool.imap_unordered(_episode_job, jobs, chunksize=1)):
            rows.append(row)
            f.write(json.dumps(row) + "\n")
            if (i + 1) % 100 == 0:
                print(f"  {i + 1}/{len(jobs)} episodes, {time.time() - t0:.0f} s", flush=True)
    summary = summarize(rows, skipped)
    meta = dict(git=git_sha(), episodes=episodes, seed0=seed0, offset_mm=offset_mm, tip_table_mu=tip_table_mu,
                close_push_mm=close_push_mm,
                lift_z=LIFT_Z, closed=CLOSED,
                keep_tip_down=KEEP_TIP_DOWN, timings=dict(approach=T_APPROACH, descend=T_DESCEND,
                close=T_CLOSE, squeeze=T_SQUEEZE, peel=T_PEEL, lift_speed=LIFT_SPEED, hold=T_HOLD),
                placement=dict(shift_mm=SHIFT_MM, yaw_deg=YAW_DEG), grip_min_n=GRIP_MIN_N,
                wall_s=round(time.time() - t0))
    (OUT / f"{name}_summary.json").write_text(json.dumps(dict(meta=meta, configs=summary, unreachable=skipped), indent=1))
    print(f"{name}: done in {time.time() - t0:.0f} s -> {OUT / (name + '_summary.json')}", flush=True)
    return summary


def summarize(rows, skipped):
    by = {}
    for r in rows:
        by.setdefault((r["opening"], r["approach"], r["tip"]), []).append(r)
    out = []
    for (o, a, t), rs in by.items():
        k = sum(r["success"] for r in rs)
        n = len(rs)
        outcomes = {}
        for r in rs:
            outcomes[r["outcome"]] = outcomes.get(r["outcome"], 0) + 1
        tips = [r["tip_at_close"] for r in rs if r.get("tip_at_close") is not None]
        grips = [min(r["hold_min_force"]) for r in rs if r["success"]]
        out.append(dict(opening=o, approach=a, tip=t, press=rs[0]["press"], n=n, success=k,
                        rate=k / n, ci95=wilson(k, n), outcomes=outcomes,
                        tip_at_close_mean=round(float(np.mean(tips)), 1) if tips else None,
                        hold_grip_min_median=round(float(np.median(grips)), 3) if grips else None))
    out.sort(key=lambda s: (-s["rate"], -(s["hold_grip_min_median"] or 0)))
    return out


def wilson(k, n, z=1.96):
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return [round(max(0.0, c - h), 3), round(min(1.0, c + h), 3)]


# ------------------------------------------------------------------------------------ scoop sweep (v2)
#
# Second sweep: the swept angle is the fingertip's bend (hinge rotation), the gripper is placed by
# how far the compliant fingertip starts outside the edge, and success needs all three of
#   lifted   both fingers touch the paper with >= GRIP_MIN_N throughout the hold
#   scooped  during the close the paper presses down on the compliant fingertip (force-weighted
#            normal z < -SCOOP_NZ) for >= SCOOP_S: the tip is under the sheet
#   clamped  at the hold, each side's paper force points mostly along the closing axis
#            (|mean| >= CLAMP_ALONG), opposite each other: a side clamp, not a sheet trapped
#            between overlapping fingertips
# Rounds: 5 episodes for every reachable configuration, >= 2/5 -> 10 new episodes,
# >= 5/10 -> 50 new episodes, ranked on the last round only.

V2_APPROACHES_DEG = [70, 75, 80, 85]
V2_BENDS_DEG = [30, 40, 50, 60, 70, 80]
V2_TIP_OUT_MM = [4, 8, 12, 16, 20]
V2_CALIB_TIP_OUT_MM = 12.0
V2_TIP_TABLE_MU = 0.3
AIM_MM = 2.0
LEFT_ON_PAPER_Z = 0.0025  # m: rigid finger's lowest point at or below the paper top (2 mm) + 0.5 mm
SCOOP_NZ, SCOOP_S, CLAMP_ALONG = 0.3, 0.05, 0.5  # set from the run that scooped vs the trapped grasp
V2_ROUNDS = [(5, 2, 0), (10, 5, 100), (50, None, 1000)]  # (episodes, pass if >= k, seed0)
V2_OUT = OUT / "v2"


def _calib2_job(job):
    opening, approach, press = job
    sim = SIM
    mujoco.mj_resetData(sim.m, sim.d)
    edge = sim.place_paper(0.0, 0.0)
    res, why = plan(sim, opening, approach, press, edge, 0.0, through="descend",
                    tip_out_mm=V2_CALIB_TIP_OUT_MM)
    if res is None:
        return dict(opening=opening, approach=approach, press=press, error=why)
    q_ref, g_ref, phase = res
    r = simulate(sim, q_ref, g_ref, phase, opening)
    if r["unstable"]:
        return dict(opening=opening, approach=approach, press=press, error="unstable")
    _, other = sim.contact_detail()
    return dict(opening=opening, approach=approach, press=press, other_n=other,
                bend=float(np.degrees(sim.d.qpos[sim.hinge])), left_z=float(sim.left_low_z()))


def calibrate2(workers):
    jobs = list(itertools.product(OPENINGS_MM, V2_APPROACHES_DEG, PRESS_GRID_MM.tolist()))
    with mp.Pool(workers, _init_worker, (V2_TIP_TABLE_MU,)) as pool:
        rows = pool.map(_calib2_job, jobs, chunksize=4)
    table = {}
    for opening, approach in itertools.product(OPENINGS_MM, V2_APPROACHES_DEG):
        pts = sorted((r for r in rows if r["opening"] == opening and r["approach"] == approach
                      and "error" not in r), key=lambda r: r["press"])
        for bend in V2_BENDS_DEG:
            key = f"{opening},{approach},{bend}"
            if not pts:
                table[key] = dict(feasible=False, reason="no valid grasp pose")
                continue
            presses = np.array([r["press"] for r in pts])
            bends = np.maximum.accumulate(np.array([r["bend"] for r in pts]))
            i = int(np.searchsorted(bends, bend - 1e-9))
            if i >= len(pts):
                table[key] = dict(feasible=False, reason=f"max bend {bends[-1]:.0f} deg")
                continue
            if i == 0:
                press = float(presses[0])
            else:
                b0, b1, p0, p1 = bends[i - 1], bends[i], presses[i - 1], presses[i]
                press = float(p1 if b1 == b0 else p0 + (bend - b0) / (b1 - b0) * (p1 - p0))
            at = pts[i]  # first grid point at or past the target bend: conservative checks
            if at["other_n"] > MAX_OTHER_FORCE_N:
                table[key] = dict(feasible=False, reason=f"other parts push {at['other_n']:.1f} N")
            elif at["left_z"] > LEFT_ON_PAPER_Z:
                table[key] = dict(feasible=False, reason=f"left finger {1e3 * (at['left_z'] - 0.002):.1f} mm above the paper")
            else:
                table[key] = dict(feasible=True, press_mm=round(press, 2))
    V2_OUT.mkdir(parents=True, exist_ok=True)
    (V2_OUT / "calibration_raw.json").write_text(json.dumps(rows))
    (V2_OUT / "calibration.json").write_text(json.dumps(table, indent=1))
    n = sum(v["feasible"] for v in table.values())
    print(f"calibration v2: {n} of {len(table)} (opening, approach, bend) combinations reachable "
          f"-> {V2_OUT / 'calibration.json'}", flush=True)


def placement2(seed):
    """Sheet shift along the edge, yaw, and aiming error perpendicular to the edge."""
    rng = np.random.default_rng(seed)
    return (rng.uniform(-SHIFT_MM, SHIFT_MM) / 1e3, np.deg2rad(rng.uniform(-YAW_DEG, YAW_DEG)),
            rng.uniform(-AIM_MM, AIM_MM))


def simulate2(sim, q_ref, g_ref, phase, opening_mm, log_every=0.1):
    """Play the plan; returns the log plus the three success checks."""
    m, d = sim.m, sim.d
    m.actuator_ctrlrange[6, 1] = max(sim.ctrl_max0, opening_mm / 1e3)
    d.qpos[:ARM_DOF] = q_ref[0]
    d.qpos[6] = d.qpos[8] = g_ref[0]
    d.ctrl[:ARM_DOF], d.ctrl[6] = q_ref[0], g_ref[0]
    mujoco.mj_forward(m, d)
    jl = m.joint("left_carriage_joint").id
    t_ref = np.arange(len(q_ref)) * DT
    log, bend_at_close, unstable = [], None, False
    hold_min = [np.inf, np.inf]
    under_s, along = 0.0, {"L": [0.0, 0.0], "R": [0.0, 0.0]}
    next_log = 0.0
    while d.time < t_ref[-1]:
        t = d.time
        k = min(int(t / DT), len(phase) - 1)
        d.ctrl[:ARM_DOF] = [np.interp(t, t_ref, q_ref[:, j]) for j in range(ARM_DOF)]
        d.ctrl[6] = np.interp(t, t_ref, g_ref)
        mujoco.mj_step(m, d)
        if not np.isfinite(d.qpos).all() or d.warning[mujoco.mjtWarning.mjWARN_BADQACC].number:
            unstable = True
            break
        if bend_at_close is None and phase[k] == 2:
            bend_at_close = float(np.degrees(d.qpos[sim.hinge]))
        logging = t >= next_log
        if phase[k] in (2, 4) or logging:
            parts, other = sim.contact_detail()
            fl = parts["L"][0]
            fr = parts["tip"][0] + parts["prox"][0]
            if phase[k] == 2 and parts["tip"][0] > 0.005 and parts["tip"][1][2] / parts["tip"][0] < -SCOOP_NZ:
                under_s += m.opt.timestep
            if phase[k] == 4:
                hold_min = [min(hold_min[0], fl), min(hold_min[1], fr)]
                ax = d.xmat[m.jnt_bodyid[jl]].reshape(3, 3) @ m.jnt_axis[jl]  # rigid finger opening
                along["L"][0] += fl
                along["L"][1] += parts["L"][1] @ ax
                along["R"][0] += fr
                along["R"][1] += (parts["tip"][1] + parts["prox"][1]) @ ax
            if logging:
                next_log += log_every
                v = d.flexvert_xpos
                log.append([round(t, 2), int(phase[k]), d.site_xpos[sim.arm.site][2], v[:, 2].max(),
                            v[:, 2].mean(), fl, fr, other, float(np.degrees(d.qpos[sim.hinge])),
                            parts["tip"][0], float(parts["tip"][1][2] / max(parts["tip"][0], 1e-9))])
    a_l = along["L"][1] / along["L"][0] if along["L"][0] > 0 else 0.0
    a_r = along["R"][1] / along["R"][0] if along["R"][0] > 0 else 0.0
    return dict(log=log, unstable=unstable, bend_at_close=bend_at_close,
                lifted=bool(min(hold_min) >= GRIP_MIN_N), hold_min=hold_min,
                scooped=bool(under_s >= SCOOP_S), under_s=round(under_s, 3),
                clamped=bool(a_l >= CLAMP_ALONG and a_r <= -CLAMP_ALONG), along=[round(a_l, 2), round(a_r, 2)])


def _episode2_job(job):
    opening, approach, bend, tip_out, press, seed = job
    sim = SIM
    mujoco.mj_resetData(sim.m, sim.d)
    shift, yaw, aim = placement2(seed)
    edge = sim.place_paper(shift, yaw)
    out = dict(opening=opening, approach=approach, bend=bend, tip_out=tip_out, press=press, seed=seed,
               shift_mm=round(shift * 1e3, 2), yaw_deg=round(np.degrees(yaw), 2), aim_mm=round(aim, 2))
    res, why = plan(sim, opening, approach, press, edge, yaw, tip_out_mm=tip_out + aim)
    if res is None:
        return out | dict(outcome="unreachable", detail=why, success=False, lifted=False,
                          scooped=False, clamped=False)
    r = simulate2(sim, *res, opening)
    out.update({k: r[k] for k in ["lifted", "scooped", "clamped", "under_s", "along", "unstable", "log"]},
               bend_at_close=None if r["bend_at_close"] is None else round(r["bend_at_close"], 1),
               hold_min=[round(float(f), 4) for f in r["hold_min"]])
    success = r["lifted"] and r["scooped"] and r["clamped"] and not r["unstable"]
    if r["unstable"]:
        outcome = "unstable"
    elif success:
        outcome = "success"
    elif not r["lifted"]:
        outcome = "dropped"
    else:
        outcome = "lifted, " + ("not scooped" if not r["scooped"] else "") + \
                  (" and " if not r["scooped"] and not r["clamped"] else "") + ("not clamped" if not r["clamped"] else "")
    return out | dict(success=success, outcome=outcome)


def summarize2(rows):
    by = {}
    for r in rows:
        by.setdefault((r["opening"], r["approach"], r["bend"], r["tip_out"]), []).append(r)
    out = []
    for (o, a, b, t), rs in by.items():
        n, k = len(rs), sum(r["success"] for r in rs)
        oc = {}
        for r in rs:
            oc[r["outcome"]] = oc.get(r["outcome"], 0) + 1
        grips = [min(r["hold_min"]) for r in rs if r.get("success")]
        out.append(dict(opening=o, approach=a, bend=b, tip_out=t, press=rs[0]["press"], n=n, success=k,
                        rate=k / n, ci95=wilson(k, n), outcomes=oc,
                        lifted=sum(r["lifted"] for r in rs), scooped=sum(r["scooped"] for r in rs),
                        clamped=sum(r["clamped"] for r in rs),
                        bend_at_close_mean=round(float(np.mean([r["bend_at_close"] for r in rs if r.get("bend_at_close") is not None] or [np.nan])), 1),
                        grip_median=round(float(np.median(grips)), 3) if grips else None))
    out.sort(key=lambda s: (-s["rate"], -(s["grip_median"] or 0)))
    return out


def stage_sweep(workers):
    calib = json.loads((V2_OUT / "calibration.json").read_text())
    configs = [(o, a, b, t) for o, a, b in itertools.product(OPENINGS_MM, V2_APPROACHES_DEG, V2_BENDS_DEG)
               if calib[f"{o},{a},{b}"]["feasible"] for t in V2_TIP_OUT_MM]
    unreachable = [dict(opening=o, approach=a, bend=b, reason=calib[f"{o},{a},{b}"]["reason"])
                   for o, a, b in itertools.product(OPENINGS_MM, V2_APPROACHES_DEG, V2_BENDS_DEG)
                   if not calib[f"{o},{a},{b}"]["feasible"]]
    meta = dict(git=git_sha(), tip_table_mu=V2_TIP_TABLE_MU, lift_z=LIFT_Z, closed=CLOSED,
                keep_tip_down=KEEP_TIP_DOWN, close_push_mm=0.0, aim_mm=AIM_MM,
                placement=dict(shift_mm=SHIFT_MM, yaw_deg=YAW_DEG), grip_min_n=GRIP_MIN_N,
                scoop=dict(nz=SCOOP_NZ, seconds=SCOOP_S), clamp_along=CLAMP_ALONG, rounds=V2_ROUNDS)
    rounds = []
    with mp.Pool(workers, _init_worker, (V2_TIP_TABLE_MU,)) as pool:
        for r_i, (episodes, keep, seed0) in enumerate(V2_ROUNDS, 1):
            jobs = [(o, a, b, t, calib[f"{o},{a},{b}"]["press_mm"], seed0 + i)
                    for o, a, b, t in configs for i in range(episodes)]
            print(f"round {r_i}: {len(configs)} configurations x {episodes} episodes = {len(jobs)}", flush=True)
            t0 = time.time()
            rows = []
            with (V2_OUT / f"round{r_i}_episodes.jsonl").open("w") as f:
                for i, row in enumerate(pool.imap_unordered(_episode2_job, jobs, chunksize=1)):
                    rows.append(row)
                    f.write(json.dumps(row) + "\n")
                    if (i + 1) % 200 == 0:
                        print(f"  {i + 1}/{len(jobs)}, {time.time() - t0:.0f} s", flush=True)
            summ = summarize2(rows)
            rounds.append(dict(round=r_i, episodes=episodes, wall_s=round(time.time() - t0), configs=summ))
            (V2_OUT / "summary.json").write_text(json.dumps(dict(meta=meta, unreachable=unreachable, rounds=rounds), indent=1))
            passed = [s for s in summ if keep is not None and s["success"] >= keep]
            print(f"round {r_i}: done in {time.time() - t0:.0f} s; "
                  f"{sum(s['success'] > 0 for s in summ)} configurations with any success"
                  + (f", {len(passed)} pass (>= {keep}/{episodes})" if keep is not None else ""), flush=True)
            if keep is None or not passed:
                break
            configs = [(s["opening"], s["approach"], s["bend"], s["tip_out"]) for s in passed]
    print(f"-> {V2_OUT / 'summary.json'}", flush=True)


def view(opening, approach, tip, seed, offset_mm, press_mm, tip_table_mu, speed, close_push_mm=0.0,
         bend=None, tip_out_mm=None, task_path=None):
    """Play one episode in the MuJoCo viewer, looping; prints each phase and the outcome."""
    import mujoco.viewer
    _init_worker(tip_table_mu, close_push_mm, task_path)
    if task_path is not None:
        gr = load_task(task_path).grasp
        opening, approach = round(gr.opening_per_carriage_m * 1e3), gr.approach_deg
        bend, tip_out_mm, press_mm = gr.fingertip_bend_deg, gr.tip_outside_edge_m * 1e3, gr.fingertip_press_m * 1e3
    sim = SIM
    m, d = sim.m, sim.d
    if press_mm is None and bend is not None:
        c = json.loads((V2_OUT / "calibration.json").read_text())[f"{opening},{approach},{bend}"]
        if not c["feasible"]:
            sys.exit(f"Unreachable: {c['reason']}")
        press_mm = c["press_mm"]
    if press_mm is None:
        c = json.loads((OUT / "calibration.json").read_text())[f"{opening},{approach},{tip}"]
        if not c["feasible"]:
            sys.exit(f"Unreachable: {c['reason']}")
        press_mm = c["press_mm"]
    shift, yaw = placement(seed) if seed is not None else (0.0, 0.0)
    if task_path is not None and seed is not None:  # the task's randomization, aiming error included
        shift, yaw, aim = placement2(seed)
        tip_out_mm += aim

    def reset():
        mujoco.mj_resetData(m, d)
        edge = sim.place_paper(shift, yaw)
        edge = edge + Rotation.from_euler("z", yaw).as_matrix() @ [0, offset_mm / 1e3, 0]
        res, why = plan(sim, opening, approach, press_mm, edge, yaw, tip_out_mm=tip_out_mm)
        if res is None:
            sys.exit(f"No plan: {why}")
        q_ref, g_ref, phase = res
        m.actuator_ctrlrange[6, 1] = max(sim.ctrl_max0, opening / 1e3)
        d.qpos[:ARM_DOF] = q_ref[0]
        d.qpos[6] = d.qpos[8] = g_ref[0]
        d.ctrl[:ARM_DOF], d.ctrl[6] = q_ref[0], g_ref[0]
        mujoco.mj_forward(m, d)
        return q_ref, g_ref, phase, edge

    q_ref, g_ref, phase, edge = reset()
    t_ref = np.arange(len(q_ref)) * DT
    mu = "0.3 (scene)" if tip_table_mu is None else f"{tip_table_mu:g}"
    what = f"bend {bend} deg" if bend is not None else f"tip {tip} deg"
    where = f"tip {tip_out_mm:.1f} mm outside the edge" if tip_out_mm is not None else f"offset {offset_mm:g} mm"
    print(f"opening {opening} mm/carriage, approach {approach} deg, {what} (press {press_mm:g} mm), {where}, "
          f"sheet shift {shift * 1e3:+.1f} mm yaw {np.degrees(yaw):+.1f} deg, "
          f"fingertip-table friction {mu}, extra push while closing {close_push_mm:g} mm: "
          f"{t_ref[-1]:.1f} s per loop at {speed:g}x")
    with mujoco.viewer.launch_passive(m, d) as viewer:
        viewer.cam.lookat[:] = [edge[0], edge[1], 0.03]
        viewer.cam.distance, viewer.cam.azimuth, viewer.cam.elevation = 0.35, 200, -12
        last, hold_min = -1, [np.inf, np.inf]
        while viewer.is_running():
            wall0 = time.perf_counter()
            t = d.time
            if t >= t_ref[-1]:
                print(f"  -> {'success' if min(hold_min) >= GRIP_MIN_N else 'fail'} (hold grip min "
                      f"L {hold_min[0]:.3f} N, R {hold_min[1]:.3f} N); restarting")
                q_ref, g_ref, phase, edge = reset()
                last, hold_min = -1, [np.inf, np.inf]
                continue
            k = min(int(t / DT), len(phase) - 1)
            if phase[k] != last:
                last = phase[k]
                print(f"  t = {t:4.1f} s  {PHASES[last]}")
            d.ctrl[:ARM_DOF] = [np.interp(t, t_ref, q_ref[:, j]) for j in range(ARM_DOF)]
            d.ctrl[6] = np.interp(t, t_ref, g_ref)
            mujoco.mj_step(m, d)
            if phase[k] == 4:
                fl, fr, _ = sim.forces()
                hold_min = [min(hold_min[0], fl), min(hold_min[1], fr)]
            viewer.sync()
            ahead = m.opt.timestep / speed - (time.perf_counter() - wall0)
            if ahead > 0:
                time.sleep(ahead)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    ap.add_argument("--workers", type=int, default=30)
    sub.add_parser("calibrate")
    e = sub.add_parser("episode")
    e.add_argument("--opening", type=int, required=True)
    e.add_argument("--approach", type=int, required=True)
    e.add_argument("--tip", type=int, required=True)
    e.add_argument("--episodes", type=int, default=1)
    e.add_argument("--seed0", type=int, default=0)
    e.add_argument("--offset-mm", type=float, default=0.0, help="gripper centre in from the edge")
    e.add_argument("--press-mm", type=float, default=None, help="override the calibrated fingertip press")
    e.add_argument("--name", default="episode", help="output file prefix")
    e.add_argument("--tip-table-mu", type=float, default=None,
                   help="compliant fingertip-table sliding friction (default: the scene's 0.3)")
    e.add_argument("--close-push-mm", type=float, default=0.0,
                   help="extra descent while closing, on top of half the fingertip's rise")
    v = sub.add_parser("view", help="play one episode in the MuJoCo viewer")
    v.add_argument("--opening", type=int, default=36)
    v.add_argument("--approach", type=int, default=85)
    v.add_argument("--tip", type=int, default=50)
    v.add_argument("--seed", type=int, default=None, help="sheet placement seed (default: nominal)")
    v.add_argument("--offset-mm", type=float, default=0.0)
    v.add_argument("--press-mm", type=float, default=None)
    v.add_argument("--tip-table-mu", type=float, default=None)
    v.add_argument("--speed", type=float, default=0.5, help="playback speed vs real time")
    v.add_argument("--close-push-mm", type=float, default=0.0,
                   help="extra descent while closing, on top of half the fingertip's rise")
    v.add_argument("--bend", type=int, default=None, help="scoop sweep: fingertip bend (deg), uses its calibration")
    v.add_argument("--tip-out-mm", type=float, default=None,
                   help="scoop sweep: compliant fingertip starts this far outside the edge")
    v.add_argument("--task", nargs="?", const=str(TASK_PATH), default=None,
                   help="play the configured task (default file: config/scoop_task.json); overrides the grasp options")
    t = sub.add_parser("task", help="run the configured task for several sheet placements")
    t.add_argument("--file", default=str(TASK_PATH))
    t.add_argument("--episodes", type=int, default=20)
    t.add_argument("--seed0", type=int, default=5000)
    sub.add_parser("calibrate2", help="scoop sweep: press depth per (opening, approach, bend)")
    sub.add_parser("stage", help="scoop sweep: staged 5 / 10 / 50 episode rounds")
    s = sub.add_parser("sweep")
    s.add_argument("--episodes", type=int, default=10)
    s.add_argument("--seed0", type=int, default=0)
    r = sub.add_parser("rerun")
    r.add_argument("--top", type=int, default=10)
    r.add_argument("--episodes", type=int, default=100)
    r.add_argument("--seed0", type=int, default=1000)
    args = ap.parse_args()

    if args.cmd == "calibrate":
        calibrate(args.workers)
    elif args.cmd == "episode":
        summ = run_configs([(args.opening, args.approach, args.tip)], args.episodes, args.seed0,
                           min(args.workers, args.episodes), args.name, args.offset_mm, args.press_mm,
                           args.tip_table_mu, args.close_push_mm)
        print(json.dumps(summ, indent=1))
    elif args.cmd == "calibrate2":
        calibrate2(args.workers)
    elif args.cmd == "stage":
        stage_sweep(args.workers)
    elif args.cmd == "view":
        view(args.opening, args.approach, args.tip, args.seed, args.offset_mm, args.press_mm,
             args.tip_table_mu, args.speed, args.close_push_mm, args.bend, args.tip_out_mm, args.task)
    elif args.cmd == "task":
        run_task(args.file, args.episodes, args.seed0, args.workers)
    elif args.cmd == "sweep":
        configs =list(itertools.product(OPENINGS_MM, APPROACHES_DEG, TIPS_DEG))
        run_configs(configs, args.episodes, args.seed0, args.workers, "sweep")
    elif args.cmd == "rerun":
        prev = json.loads((OUT / "sweep_summary.json").read_text())["configs"]
        top = [(c["opening"], c["approach"], c["tip"]) for c in prev[:args.top]]
        run_configs(top, args.episodes, args.seed0, args.workers, "rerun")


if __name__ == "__main__":
    main()
