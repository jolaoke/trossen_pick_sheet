"""Stage 1 controllers C0-C4 for the scoop task (docs/scoop_task_plan.md section 4.2, docs/stage1.md).

Every controller is an outer loop at the env's control rate whose output is the env action:
6 joint position setpoints plus the gripper setpoint (the real arm has no torque mode, and the
gripper fingers move together on one actuator). The task reference is ``env.ref`` (joint
setpoints from ``plan_scoop``); C1-C3 track its forward kinematics in Cartesian space. Measurements
come only from ``env.sense()``: measured q (with sensor noise), qdot, and the tracking-error force
estimate, which assumes the nominal servo kp.

    C0  scripted joint setpoints (the Stage 0 baseline)
    C1  Cartesian DLS differential IK: q_cmd = q + K J+ e_x
    C2  Cartesian admittance M a + D v + K (x_c - x_ref) = F_ext feeding C1
    C3  hybrid force/position: admittance with no stiffness along the table normal regulates the
        vertical force to F_n* during the contact phases, C1 holds the other axes
    C4  setpoint-offset force control: q_cmd = q_ref' + Kp^-1 Jp^T f_des, q_ref' = the reference
        with part of the press removed, optionally with integral correction from the estimate

The force estimate is accurate while pressing and noisy while moving, and blind to the grip, so
C2-C4 low-pass it, C2 dead-bands it, and all of them use it only in the contact window (the
second half of the descent and the close).

Usage:
    from trossen_arm_mujoco.src.scoop_controllers import make_controller
    ctrl = make_controller("C3", f_n=6.0, damping=300.0)
    obs, info = env.reset(seed=0)
    ctrl.reset(env)
    while True:
        obs, r, term, trunc, info = env.step(ctrl.act(env))
        ...
"""

from __future__ import annotations

import mujoco
import numpy as np

from trossen_arm_mujoco.src.arm_kinematics import ARM_DOF, CHAR_LENGTH
from trossen_arm_mujoco.src.trajectory import DT as REF_DT


def rot_error(R, R_t):
    """Small-angle rotation taking R to R_t (world frame), as in Arm.ik."""
    return 0.5 * (np.cross(R[:, 0], R_t[:, 0]) + np.cross(R[:, 1], R_t[:, 1]) + np.cross(R[:, 2], R_t[:, 2]))


class Controller:
    name = "C0"
    defaults: dict = {}

    def __init__(self, **gains):
        unknown = set(gains) - set(self.defaults)
        if unknown:
            raise ValueError(f"{self.name}: unknown gains {sorted(unknown)}")
        self.g = {**self.defaults, **gains}

    def reset(self, env):
        self.env = env
        self.dt = env.control_dt
        self.t_desc, self.t_close = env.phase_start("descend"), env.phase_start("close")
        self.t_lift = env.phase_start("lift")

    def target_time(self):
        return self.env.data.time + self.dt  # setpoints are reached at the end of the coming step

    def contact_window(self, t):
        """1 from the middle of the descent to the end of the close, else 0."""
        return float(0.5 * (self.t_desc + self.t_close) <= t < self.t_lift)

    def act(self, env):
        return env.reference_action()


class CartesianIK(Controller):
    """C1. q_cmd = q + K * J+ (x_target - x(q)), DLS pseudo-inverse with damping lam (m, on the
    Jacobian whose rotation rows are scaled by CHAR_LENGTH)."""
    name = "C1"
    defaults = dict(k=1.0, lam=0.01)

    def reset(self, env):
        super().reset(env)
        m = env.model
        self.kd = mujoco.MjData(m)
        self.jp, self.jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
        # Reference pose at every reference sample (20 ms = the control step).
        q_ref = env.ref["q"]
        self.p_ref, self.R_ref = np.zeros((len(q_ref), 3)), np.zeros((len(q_ref), 3, 3))
        for k, q in enumerate(q_ref):
            self.p_ref[k], self.R_ref[k] = self.fk(q)

    def fk(self, q):
        d = self.kd
        d.qpos[:ARM_DOF] = q
        mujoco.mj_kinematics(self.env.model, d)
        mujoco.mj_comPos(self.env.model, d)
        site = self.env.site
        return d.site_xpos[site].copy(), d.site_xmat[site].reshape(3, 3).copy()

    def jac(self):
        mujoco.mj_jacSite(self.env.model, self.kd, self.jp, self.jr, self.env.site)
        return np.vstack([self.jp[:, :ARM_DOF], CHAR_LENGTH * self.jr[:, :ARM_DOF]])

    def ref_pose(self, t):
        k = min(int(round(t / REF_DT)), len(self.p_ref) - 1)
        return self.p_ref[k], self.R_ref[k]

    def ik_command(self, q, p_t, R_t):
        p, R = self.fk(q)
        J = self.jac()
        e = np.r_[p_t - p, CHAR_LENGTH * rot_error(R, R_t)]
        dq = J.T @ np.linalg.solve(J @ J.T + self.g["lam"] ** 2 * np.eye(6), e)
        return q + self.g["k"] * dq

    def offset(self, t, f):
        return np.zeros(3)

    def act(self, env):
        q, _, f = env.sense()
        t = self.target_time()
        p_t, R_t = self.ref_pose(t)
        q_cmd = self.ik_command(q, p_t + self.offset(t, f), R_t)
        return np.r_[q_cmd, env.reference_action()[ARM_DOF]]


class Admittance(CartesianIK):
    """C2. Compliant offset x_c - x_ref = delta with M delta'' + D delta' + K delta = F_ext on the
    chosen axes, driven by the filtered, dead-banded force estimate in the contact window (zero
    outside it, so delta relaxes back). K in N/m, natural frequency wn in rad/s (M = K / wn^2),
    damping ratio zeta, filter time constant tau (s), dead band db (N)."""
    name = "C2"
    defaults = dict(k=1.0, lam=0.01, stiff=3000.0, wn=10.0, zeta=1.0, axes="z", tau=0.05, db=1.0, max_m=0.015)

    def reset(self, env):
        super().reset(env)
        self.delta, self.vel, self.f_filt = np.zeros(3), np.zeros(3), np.zeros(3)
        self.mask = np.array([a in self.g["axes"] for a in "xyz"], float)

    def filtered(self, f):
        a = self.dt / (self.g["tau"] + self.dt)
        self.f_filt += a * (f[:3] - self.f_filt)
        return self.f_filt

    def offset(self, t, f):
        g = self.g
        f = self.filtered(f)
        f_in = np.sign(f) * np.maximum(np.abs(f) - g["db"], 0.0) * self.contact_window(t) * self.mask
        K, M = g["stiff"], g["stiff"] / g["wn"] ** 2
        D = 2 * g["zeta"] * np.sqrt(K * M)
        n = 10  # semi-implicit Euler substeps
        h = self.dt / n
        for _ in range(n):
            self.vel += h * (f_in - D * self.vel - K * self.delta) / M
            self.delta += h * self.vel
        self.delta = np.clip(self.delta, -g["max_m"], g["max_m"])
        return self.delta


class HybridForce(CartesianIK):
    """C3. Along the table normal, D dz/dt = F_z - F_n* in the contact window (no stiffness: the
    height follows the force error), dz bounded to [-dn_max, up_max] around the reference and held
    after the close; x, y and orientation track the reference through C1. f_n (N) is the vertical
    force on the gripper to hold, damping D in N s/m, filter tau (s). start: "descend" (the
    contact window) or "close" (only once the close starts)."""
    name = "C3"
    defaults = dict(k=1.0, lam=0.01, f_n=6.0, damping=300.0, tau=0.05, start="descend", dn_max=0.008, up_max=0.015)

    def reset(self, env):
        super().reset(env)
        self.dz, self.fz = 0.0, 0.0

    def offset(self, t, f):
        g = self.g
        a = self.dt / (g["tau"] + self.dt)
        self.fz += a * (f[2] - self.fz)
        on = self.contact_window(t) and (g["start"] == "descend" or t >= self.t_close)
        if on:
            self.dz = float(np.clip(self.dz + self.dt * (self.fz - g["f_n"]) / g["damping"], -g["dn_max"], g["up_max"]))
        return np.array([0.0, 0.0, self.dz])


class SetpointOffset(CartesianIK):
    """C4. q_cmd = q_ref' + w(t) Kp^-1 Jp^T [0, 0, -f_cmd]: the servo's extra torque Jp^T f_cmd
    pushes down with f_cmd when the ee is blocked. q_ref' raises the reference by
    (1 - press_frac) of the task's press depth in the contact window (through J+), so press_frac 0
    leaves the tip only touching and the force all to the offset. f_cmd = f_n + ki * integral of
    (f_n - F_est,z) (ki 0 = open loop). w ramps in over the second half of the descent and out over
    the first 0.5 s of the lift. Kp is the nominal servo gain."""
    name = "C4"
    defaults = dict(lam=0.01, f_n=4.0, press_frac=0.5, ki=0.0, tau=0.05, f_max=15.0)

    def reset(self, env):
        super().reset(env)
        self.kp = env.kp.copy()  # nominal: the controller doesn't know the servo's real gain
        self.press = env.task.grasp.fingertip_press_m
        self.integ, self.fz = 0.0, 0.0

    def weight(self, t):
        t0 = 0.5 * (self.t_desc + self.t_close)
        if t < t0:
            return 0.0
        if t < self.t_close:
            return (t - t0) / (self.t_close - t0)
        return float(np.clip(1.0 - (t - self.t_lift) / 0.5, 0.0, 1.0))

    def act(self, env):
        g = self.g
        _, _, f = env.sense()
        t = self.target_time()
        a = env.reference_action()
        q_ref = a[:ARM_DOF]
        w = self.weight(t)
        if w == 0.0:
            return a
        self.fk(q_ref)
        J = self.jac()
        lift = np.r_[0, 0, w * (1 - g["press_frac"]) * self.press, 0, 0, 0]
        q_ref = q_ref + J.T @ np.linalg.solve(J @ J.T + g["lam"] ** 2 * np.eye(6), lift)
        al = self.dt / (g["tau"] + self.dt)
        self.fz += al * (f[2] - self.fz)
        if self.contact_window(t):
            self.integ += self.dt * (g["f_n"] - self.fz)
        f_cmd = float(np.clip(g["f_n"] + g["ki"] * self.integ, 0.0, g["f_max"]))
        q_cmd = q_ref + w * (J[:3].T @ np.array([0.0, 0.0, -f_cmd])) / self.kp
        return np.r_[q_cmd, a[ARM_DOF]]


CONTROLLERS = {c.name: c for c in [Controller, CartesianIK, Admittance, HybridForce, SetpointOffset]}


def make_controller(name: str, **gains) -> Controller:
    return CONTROLLERS[name](**gains)
