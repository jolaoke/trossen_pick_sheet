"""Stage 0 environment for the scoop-and-lift task (docs/scoop_task_plan.md section 4.6).

The task comes from ``config/scoop_task.json`` (chosen by the pose sweep, docs/pose_sweep.md).
The arm is position-controlled, like the real one: every controller is an outer loop that
outputs joint position setpoints, and the actuators' PD servo is the inner loop.

Control stack (each ``step``):

    action (CONTROL_HZ) -> 6 joint setpoints + gripper setpoint
        -> setpoints ramp linearly over the step, physics at the model's 2 ms timestep

Action: ``[q_cmd (6, rad), g_cmd (1, m per carriage)]``, clipped to the actuator ranges (the
gripper range is widened to the task's opening). This is the C0 interface; C1-C5 wrap it.

Observation (flat float32): q, qdot, q_cmd - q (tracking error), gripper position, compliant
fingertip hinge angle, estimated end-effector force from the tracking error (3), sheet keypoints
(4 corners + right-edge midpoint, relative to ee_site; privileged), reference phase (one-hot, 5),
and time remaining in the reference.

Force estimate (deployable): quasi-static external joint torque
    tau_ext = (qfrc_bias - qfrc_gravcomp) - (kp (q_cmd - q) - kv qdot)
i.e. what the servo pushes beyond the model's uncompensated gravity and Coriolis terms, mapped
to a force at ee_site through the Jacobian. Only the gains (kp, kv) and the model are needed, no
force sensor. ``info`` also reports the true net contact force on the gripper (sim only) so the
estimate can be checked.

Perturbations (Stage 1, docs/stage1.md): ``reset(options={"perturb": {...}})`` changes the world
after the reference is planned, so the planner is not told. Keys are listed in ``PERTURB_KEYS``;
a missing key means nominal. The model arrays they touch are restored on every reset.
Controllers read their measurements through ``sense()`` (sensor noise applies there) and their
commands reach the servos ``latency`` control steps late.

Episode: reset places the sheet with the task's randomization (shift along the edge, yaw,
aiming error) and plans the task's reference trajectory (the scripted baseline). The episode
lasts as long as the reference. Success needs all three of the task's checks: lifted, scooped,
clamped. With ``SCOOP_SUCCESS=audited`` (protocol v3) the checks and success come from the geometric
audit (src/scoop_audit.py, headline scoring); the contact-force checks are kept in ``info["stored"]``.
``reference_action(t)`` returns the scripted setpoint, so the I0 baseline is
``env.step(env.reference_action())``.

Usage:
    from trossen_arm_mujoco.scoop_env import ScoopEnv
    env = ScoopEnv()
    obs, info = env.reset(seed=0)
    while True:
        obs, reward, terminated, truncated, info = env.step(env.reference_action())
        if terminated or truncated:
            break
    print(info["success"], info["metrics"])
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import mujoco
import numpy as np

from trossen_arm_mujoco.src.scoop_audit import Auditor, headline
from trossen_arm_mujoco.src.scoop_planner import PHASES, PlanParams, ScoopSim, placement, plan_scoop
from trossen_arm_mujoco.src.scoop_task import DEFAULT_PATH, load_task
from trossen_arm_mujoco.src.trajectory import DT as REF_DT

try:
    import gymnasium
except ImportError:
    gymnasium = None

ARM_DOF = 6
NOMINAL_YOUNG = 4e9  # paper.xml; bending stiffness is linear in it (flex_bending scales exactly)
NUDGE_MU = 0.4  # nudge speed is set from the free-slide distance on the nominal paper-table friction
PUSH_S = 0.3  # length of the push on the arm during the lift
PERTURB_KEYS = {
    "table_dz": "table (and sheet) height offset, m",
    "aim": "aiming error perpendicular to the edge, m (replaces the task's random +-2 mm)",
    "hinge_scale": "compliant fingertip hinge stiffness multiplier",
    "mu_tip_table": "fingertip-table sliding friction (the scene's contact pairs)",
    "mu_paper_table": "paper-table sliding friction (table geom gets priority 2 with this value)",
    "mu_tip_paper": "finger-paper sliding friction (the paper's flex_friction; all gripper-paper contacts)",
    "young": "sheet Young's modulus, Pa (flex_bending scaled from 4 GPa)",
    "kp_scale": "arm servo kp multiplier (the force estimate keeps the nominal kp)",
    "frictionloss": "arm joint friction loss, N m",
    "q_noise": "std of joint position noise in sense(), rad",
    "latency": "control steps between a command and the servo receiving it",
    "closed_m": "gripper closed command per carriage, m",
    "nudge_mm": "sheet kicked during the close by the speed that slides a free sheet this far, mm",
    "push_n": "force on link_6 for 0.3 s during the lift, N, random direction",
    "f_scale": "effort signal only: scale error of the effort reading, which carries the gravity load (0 = exact)",
    "f_grav": "effort signal only: error of the gravity model subtracted from it, fraction (0 = exact)",
}
CONTROL_HZ = 50.0  # = the reference's 20 ms sample spacing, so the baseline replays it exactly
JOINT_LIMIT_MARGIN = np.deg2rad(5.0)
N_PHASES = len(PHASES)


class ScoopEnv:
    """Scoop the sheet's right edge, clamp it and lift it, on the position-controlled arm.

    :param task_path: Task file (default: config/scoop_task.json)
    :param randomize: Apply the task's sheet randomization on reset (False = nominal placement)
    :param control_hz: Action rate; must divide the physics rate
    """

    def __init__(self, task_path: str | Path = DEFAULT_PATH, randomize: bool = True,
                 control_hz: float = CONTROL_HZ, record: bool = False, force_signal: str | None = None):
        self.task = load_task(task_path)
        # "error": servo torque rebuilt from kp (q_cmd - q) - kv qdot with the nominal gains;
        # "effort": the servo's own output (actuator_force), like the real arm's effort reading
        self.force_signal = force_signal or os.environ.get("SCOOP_FORCE_SIGNAL", "error")
        assert self.force_signal in ("error", "effort"), self.force_signal
        # "stored": the contact-force checks below; "audited": the geometric audit's headline labels
        self.success_mode = os.environ.get("SCOOP_SUCCESS", "stored")
        assert self.success_mode in ("stored", "audited"), self.success_mode
        self.ok = self.task.success
        self.sim = ScoopSim()
        self.model, self.data = self.sim.m, self.sim.d
        m = self.model
        self.randomize = randomize
        self.record = record  # keep a 10 ms trace of the force estimate vs the true force
        self.n_substeps = int(round(1.0 / (control_hz * m.opt.timestep)))
        self.control_dt = self.n_substeps * m.opt.timestep
        m.actuator_ctrlrange[6, 1] = max(m.actuator_ctrlrange[6, 1], self.task.grasp.opening_per_carriage_m)
        self.ctrl_lo, self.ctrl_hi = m.actuator_ctrlrange[:, 0].copy(), m.actuator_ctrlrange[:, 1].copy()
        self.kp = m.actuator_gainprm[:ARM_DOF, 0].copy()
        self.kv = -m.actuator_biasprm[:ARM_DOF, 2].copy()
        self.force_limit = m.actuator_forcerange[:, 1].copy()
        self.qlo, self.qhi = m.jnt_range[:ARM_DOF, 0].copy(), m.jnt_range[:ARM_DOF, 1].copy()
        self.site = self.sim.arm.site
        self.left_jnt = m.joint("left_carriage_joint").id
        gripper_bodies = {m.body(n).id for n in ["link_6", "carriage_left", "carriage_right",
                                                 "finger_proximal_right", "finger_distal_right"]}
        self.gripper_geoms = {g for g in range(m.ngeom) if m.geom_bodyid[g] in gripper_bodies}
        self.arm_body = np.zeros(m.nbody, bool)
        for n in ["base_link", "link_1", "link_2", "link_3", "link_4", "link_5", "link_6"]:
            self.arm_body[m.body(n).id] = True
        self.keypoint_ids = self._keypoint_vertices()
        self.table_body = m.body("table").id
        self.hinge_jnt = m.joint("right_finger_joint").id
        distal = m.body("finger_distal_right").id
        self.tip_pairs = [i for i in range(m.npair) if m.geom_bodyid[m.pair_geom1[i]] == distal]
        self.paper_dof = np.array([m.jnt_dofadr[m.body_jntadr[b]] for b in m.flex_vertbodyid])
        self.push_body = m.body("link_6").id
        self._nominal = {k: getattr(m, k).copy() for k in [
            "body_pos", "jnt_stiffness", "pair_friction", "flex_friction", "flex_bending", "geom_priority",
            "geom_friction", "geom_solref", "actuator_gainprm", "actuator_biasprm", "dof_frictionloss",
            "actuator_ctrlrange"]}
        self.perturb = {}
        self._jacp, self._jacr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
        self._f6 = np.zeros(6)
        self.rng = np.random.default_rng()
        self.ref = None
        n_obs = 3 * ARM_DOF + 2 + 3 + 3 * len(self.keypoint_ids) + N_PHASES + 1
        if gymnasium is not None:
            spaces = gymnasium.spaces
            self.observation_space = spaces.Box(-np.inf, np.inf, (n_obs,), np.float32)
            self.action_space = spaces.Box(self.ctrl_lo.astype(np.float32), self.ctrl_hi.astype(np.float32))
        else:
            self.observation_space = (np.full(n_obs, -np.inf), np.full(n_obs, np.inf))
            self.action_space = (self.ctrl_lo.copy(), self.ctrl_hi.copy())
        if self.success_mode == "audited":
            self.auditor = Auditor(self)  # hooks _substep_metrics

    # ---------------------------------------------------------------------------------- reset

    def _keypoint_vertices(self):
        rest = self.sim.paper_rest
        x, y = rest[:, 0], rest[:, 1]
        corners = [int(np.argmin((x - xx) ** 2 + (y - yy) ** 2))
                   for xx in (x.min(), x.max()) for yy in (y.min(), y.max())]
        edge = np.where(np.isclose(y, y.min()))[0]
        mid = int(edge[np.argmin(np.abs(x[edge] - x[edge].mean()))])
        return corners + [mid]

    def reset(self, seed: int | None = None, options: dict | None = None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.seed = int(self.rng.integers(2**31)) if seed is None else seed
        p = dict((options or {}).get("perturb", {}))
        unknown = set(p) - set(PERTURB_KEYS)
        if unknown:
            raise ValueError(f"unknown perturbations {sorted(unknown)}")
        if self.force_signal != "effort" and ({"f_scale", "f_grav"} & set(p)):
            raise ValueError("f_scale and f_grav model the effort reading; use force_signal='effort'")
        self.perturb = p
        m, d = self.model, self.data
        for k, v in self._nominal.items():  # plan on the nominal world
            getattr(m, k)[:] = v
        self.ctrl_lo[6] = self._nominal["actuator_ctrlrange"][6, 0]
        mujoco.mj_resetData(m, d)
        shift, yaw, aim_mm = placement(self.seed, self.task) if self.randomize else (0.0, 0.0, 0.0)
        if "aim" in p:
            aim_mm = p["aim"] * 1e3
        self.placement = dict(shift_m=shift, yaw_rad=yaw, aim_m=aim_mm / 1e3)
        edge = self.sim.place_paper(shift, yaw)
        self.edge, self.edge_yaw = edge, yaw
        res, why = plan_scoop(self.sim, PlanParams.from_task(self.task, aim_m=aim_mm / 1e3), edge, yaw)
        if res is None:
            raise RuntimeError(f"no plan for this placement: {why}")
        q_ref, g_ref, phase = res
        if "closed_m" in p:  # same close profile, new end point
            g0, g1 = self.task.grasp.opening_per_carriage_m, self.task.gripper.closed_m
            g_ref = g0 + (g_ref - g0) * (p["closed_m"] - g0) / (g1 - g0)
        self.ref = dict(q=q_ref, g=g_ref, phase=phase, t=np.arange(len(q_ref)) * REF_DT)
        self.horizon = int(np.ceil(self.ref["t"][-1] / self.control_dt))
        self._apply_perturbations(p)
        d.qpos[:ARM_DOF] = q_ref[0]
        d.qpos[6] = d.qpos[8] = g_ref[0]
        d.ctrl[:ARM_DOF], d.ctrl[6] = q_ref[0], g_ref[0]
        mujoco.mj_forward(m, d)
        self.cmd = d.ctrl[:7].copy()
        self._queue = []
        self._sensed = None
        self.steps = 0
        self._reset_metrics()
        if self.success_mode == "audited":
            self.auditor.reset()
        return self._observation(), self._info()

    def _apply_perturbations(self, p):
        """Change the world after planning. Random parts (noise, disturbance timing and direction)
        come from their own generator seeded by the episode seed, so every controller sees the same."""
        m, d = self.model, self.data
        self.prng = np.random.default_rng([self.seed, 1])
        if "table_dz" in p:
            m.body_pos[self.table_body, 2] += p["table_dz"]
            d.qpos[self.sim.paper_qadr + 2] += p["table_dz"]
        if "hinge_scale" in p:
            m.jnt_stiffness[self.hinge_jnt] *= p["hinge_scale"]
        if "mu_tip_table" in p:
            m.pair_friction[self.tip_pairs, :2] = p["mu_tip_table"]
        if "mu_paper_table" in p:
            # The paper's priority 1 makes its own parameters win in every paper contact. Giving the
            # table priority 2 with the paper's solref makes paper-table contacts use the table's
            # friction instead; the fingertip-table pairs are explicit and unaffected. Side effect:
            # other arm parts touching the table bare also get this friction and solref.
            t = self.sim.table
            m.geom_priority[t] = 2
            m.geom_friction[t, 0] = p["mu_paper_table"]
            m.geom_friction[t, 1:] = m.flex_friction[0, 1:]
            m.geom_solref[t] = [0.004, 1.0]
        if "mu_tip_paper" in p:
            m.flex_friction[0, 0] = p["mu_tip_paper"]
        if "young" in p:
            m.flex_bending[:] *= p["young"] / NOMINAL_YOUNG
        if "kp_scale" in p:
            m.actuator_gainprm[:ARM_DOF, 0] *= p["kp_scale"]
            m.actuator_biasprm[:ARM_DOF, 1] *= p["kp_scale"]
        if "frictionloss" in p:
            m.dof_frictionloss[:ARM_DOF] = p["frictionloss"]
        if "closed_m" in p:
            self.ctrl_lo[6] = m.actuator_ctrlrange[6, 0] = min(self.ctrl_lo[6], p["closed_m"])
        start = {PHASES[k]: int(np.argmax(self.ref["phase"] == k)) * REF_DT for k in range(N_PHASES)}
        steps = lambda t: int(round(t / self.control_dt))  # noqa: E731
        self._nudge = self._push = None
        if p.get("nudge_mm", 0) > 0:  # early in the close, while the tip slides under the edge
            t = start["close"] + self.prng.uniform(0.0, 0.4) * (start["lift"] - start["close"])
            a = self.prng.uniform(0, 2 * np.pi)
            v = np.sqrt(2 * NUDGE_MU * 9.81 * p["nudge_mm"] / 1e3)
            self._nudge = (steps(t), v * np.array([np.cos(a), np.sin(a)]))
        if p.get("push_n", 0) > 0:
            t = start["lift"] + self.prng.uniform(0.2, 0.8) * (start["hold"] - start["lift"])
            u = self.prng.normal(size=3)
            self._push = (steps(t), steps(t + PUSH_S), p["push_n"] * u / np.linalg.norm(u))

    def _reset_metrics(self):
        self.mt = dict(under_s=0.0, hold_min=[np.inf, np.inf], along_num=[0.0, 0.0], along_den=[0.0, 0.0],
                       nonfinger_table_steps=0, self_collision_steps=0, peak_tip_table_n=0.0,
                       min_sigma=np.inf, near_limit_s=0.0, saturated_s=0.0, action_rate=[], unstable=False,
                       f_err=[], f_true=[], f_est=[])
        self._prev_action = None
        self.step_stats = dict(tip_table_n=0.0, nonfinger_table=False, self_collision=False)
        self.trace = []

    # ---------------------------------------------------------------------------------- step

    def reference_action(self, t: float | None = None) -> np.ndarray:
        """Scripted setpoint at time t (default: the end of the coming control step)."""
        t = self.data.time + self.control_dt if t is None else t
        r = self.ref
        q = [np.interp(t, r["t"], r["q"][:, j]) for j in range(ARM_DOF)]
        return np.r_[q, np.interp(t, r["t"], r["g"])]

    def phase_at(self, t: float) -> int:
        k = min(int(t / REF_DT), len(self.ref["phase"]) - 1)
        return int(self.ref["phase"][k])

    def step(self, action):
        a = np.clip(np.asarray(action, float), self.ctrl_lo, self.ctrl_hi)
        m, d = self.model, self.data
        lag = int(self.perturb.get("latency", 0))
        if lag:  # the servo gets the command sent `lag` steps ago (until then, the reset hold)
            self._queue.append(a)
            a = self._queue.pop(0) if len(self._queue) > lag else self.cmd.copy()
        if self._nudge is not None and self.steps == self._nudge[0]:
            d.qvel[self.paper_dof] += self._nudge[1][0]
            d.qvel[self.paper_dof + 1] += self._nudge[1][1]
        if self._push is not None:
            on = self._push[0] <= self.steps < self._push[1]
            d.xfrc_applied[self.push_body, :3] = self._push[2] if on else 0.0
        start = self.cmd.copy()
        self.step_stats = dict(tip_table_n=0.0, nonfinger_table=False, self_collision=False)
        if self._prev_action is not None:
            self.mt["action_rate"].append(float(np.abs(a[:ARM_DOF] - self._prev_action[:ARM_DOF]).max() / self.control_dt))
        self._prev_action = a.copy()
        for i in range(self.n_substeps):
            # Ramp from the previous setpoint (reached at the start of this step) toward the new one.
            d.ctrl[:7] = start + (a - start) * i / self.n_substeps
            mujoco.mj_step(m, d)
            if not np.isfinite(d.qpos).all() or d.warning[mujoco.mjtWarning.mjWARN_BADQACC].number:
                self.mt["unstable"] = True
                break
            self._substep_metrics()
        self.cmd = a
        self.steps += 1
        info = self._info()
        terminated = self.mt["unstable"]
        truncated = self.steps >= self.horizon
        if terminated or truncated:
            info.update(self._final())
            if self.success_mode == "audited":
                a = self.auditor.result()
                info["stored"] = dict(success=info["success"], checks=info["checks"])
                info["audit"] = a
                info["success"], info["checks"] = headline(a, unstable=self.mt["unstable"])
        return self._observation(), self._reward(info), terminated, truncated, info

    def _substep_metrics(self):
        m, d, mt = self.model, self.data, self.mt
        dt = m.opt.timestep
        ph = self.phase_at(d.time)
        if ph in (2, 4):
            parts, _ = self.sim.contact_detail()
            fl, fr = parts["L"][0], parts["tip"][0] + parts["prox"][0]
            if ph == 2 and parts["tip"][0] > 0.005 and parts["tip"][1][2] / parts["tip"][0] < -self.ok.scoop_normal_z:
                mt["under_s"] += dt
            if ph == 4:
                mt["hold_min"] = [min(mt["hold_min"][0], fl), min(mt["hold_min"][1], fr)]
                ax = d.xmat[m.jnt_bodyid[self.left_jnt]].reshape(3, 3) @ m.jnt_axis[self.left_jnt]
                mt["along_num"][0] += parts["L"][1] @ ax
                mt["along_den"][0] += fl
                mt["along_num"][1] += (parts["tip"][1] + parts["prox"][1]) @ ax
                mt["along_den"][1] += fr
        if int(round(d.time / dt)) % 5:  # safety and force checks every 10 ms
            return
        tip_table = nonfinger = selfc = 0.0
        table = self.sim.table
        for i in range(d.ncon):
            c = d.contact[i]
            g1, g2 = c.geom[0], c.geom[1]
            if g1 < 0 or g2 < 0:
                continue
            b1, b2 = m.geom_bodyid[g1], m.geom_bodyid[g2]
            if table in (g1, g2):
                g = g2 if g1 == table else g1
                if g in self.sim.distal:
                    mujoco.mj_contactForce(m, d, i, self._f6)
                    tip_table += abs(self._f6[0])
                elif self.arm_body[m.geom_bodyid[g]] and m.geom_bodyid[g] != m.body("base_link").id:
                    nonfinger += 1
            elif self.arm_body[b1] and self.arm_body[b2]:
                selfc += 1
        mt["peak_tip_table_n"] = max(mt["peak_tip_table_n"], tip_table)
        ss = self.step_stats  # this control step only (Stage 2 reward and termination)
        ss["tip_table_n"] = max(ss["tip_table_n"], tip_table)
        ss["nonfinger_table"] |= nonfinger > 0
        ss["self_collision"] |= selfc > 0
        mt["nonfinger_table_steps"] += nonfinger > 0
        mt["self_collision_steps"] += selfc > 0
        J = self._jac()
        mt["min_sigma"] = min(mt["min_sigma"], float(np.linalg.svd(J, compute_uv=False)[-1]))
        q = d.qpos[:ARM_DOF]
        if np.any((q - self.qlo < JOINT_LIMIT_MARGIN) | (self.qhi - q < JOINT_LIMIT_MARGIN)):
            mt["near_limit_s"] += 5 * dt
        if np.any(np.abs(d.actuator_force[:ARM_DOF]) >= self.force_limit[:ARM_DOF] - 1e-6):
            mt["saturated_s"] += 5 * dt
        f_est, f_true = self.force_estimate(J)[:3], self.true_gripper_force()
        if self.record:
            self.trace.append([d.time, ph, *f_true, *f_est, float(d.site_xpos[self.site][2])])
        if np.linalg.norm(f_true) > 0.05 or np.linalg.norm(f_est) > 0.05:
            mt["f_true"].append(f_true)
            mt["f_est"].append(f_est)

    # ---------------------------------------------------------------------------------- signals

    def _jac(self):
        mujoco.mj_jacSite(self.model, self.data, self._jacp, self._jacr, self.site)
        return np.vstack([self._jacp[:, :ARM_DOF], self._jacr[:, :ARM_DOF]])

    def external_torque_estimate(self, q=None) -> np.ndarray:
        """Joint torque the environment applies, estimated from the tracking error (no sensor).
        Uses the nominal kp, whatever the servo's actual gain; q defaults to the true position."""
        d = self.data
        if self.force_signal == "effort":
            servo = d.actuator_force[:ARM_DOF]
            s, g = self.perturb.get("f_scale", 0.0), self.perturb.get("f_grav", 0.0)
            if s or g:
                # A real motor's effort reading also carries the gravity load (here: gravcomp), and the
                # estimate subtracts a gravity model: scale error s on the reading, model error g.
                hold = d.qfrc_gravcomp[:ARM_DOF]
                servo = (1.0 + s) * (servo + hold) - (1.0 + g) * hold
        else:
            e = d.ctrl[:ARM_DOF] - (d.qpos[:ARM_DOF] if q is None else q)
            servo = self.kp * e - self.kv * d.qvel[:ARM_DOF]
        model = d.qfrc_bias[:ARM_DOF] - d.qfrc_gravcomp[:ARM_DOF]
        return model - servo

    def force_estimate(self, J=None) -> np.ndarray:
        """Wrench at ee_site [force (3), moment (3)] from the estimated external torque."""
        J = self._jac() if J is None else J
        return np.linalg.lstsq(J.T, self.external_torque_estimate(), rcond=1e-3)[0]

    def sense(self):
        """What a controller may use at this control step: (measured q, qdot, estimated wrench at
        ee_site). Joint position noise (``q_noise``) is drawn once per step and enters the force
        estimate too."""
        if self._sensed is None or self._sensed[0] != self.steps:
            d = self.data
            q = d.qpos[:ARM_DOF].copy()
            if self.perturb.get("q_noise", 0) > 0:
                q += self.prng.normal(0.0, self.perturb["q_noise"], ARM_DOF)
            J = self._jac()
            f = np.linalg.lstsq(J.T, self.external_torque_estimate(q), rcond=1e-3)[0]
            self._sensed = (self.steps, q, d.qvel[:ARM_DOF].copy(), f)
        return self._sensed[1:]

    def phase_start(self, name: str) -> float:
        return int(np.argmax(self.ref["phase"] == PHASES.index(name))) * REF_DT

    def true_gripper_force(self) -> np.ndarray:
        """Net contact force on the gripper from the table and the paper, world frame (sim only)."""
        m, d = self.model, self.data
        f = np.zeros(3)
        for i in range(d.ncon):
            c = d.contact[i]
            g1, g2 = c.geom[0], c.geom[1]
            in1, in2 = g1 in self.gripper_geoms, g2 in self.gripper_geoms
            if in1 != in2:  # gripper against the table or paper; finger-on-finger contacts are internal
                mujoco.mj_contactForce(m, d, i, self._f6)
                fw = c.frame.reshape(3, 3).T @ self._f6[:3]  # force on geom2, world frame
                f += fw if in2 else -fw
        return f

    def sheet_keypoints(self) -> np.ndarray:
        return self.data.flexvert_xpos[self.keypoint_ids]

    # ---------------------------------------------------------------------------------- outputs

    def _observation(self, *_):
        d = self.data
        ee = d.site_xpos[self.site]
        ph = np.zeros(N_PHASES)
        ph[self.phase_at(d.time)] = 1.0
        return np.concatenate([
            d.qpos[:ARM_DOF], d.qvel[:ARM_DOF], d.ctrl[:ARM_DOF] - d.qpos[:ARM_DOF],
            [d.qpos[self.sim.m.jnt_qposadr[self.left_jnt]], np.degrees(d.qpos[self.sim.hinge])],
            self.force_estimate()[:3],
            (self.sheet_keypoints() - ee).ravel(),
            ph, [max(0.0, self.ref["t"][-1] - d.time)],
        ]).astype(np.float32)

    def _info(self):
        d = self.data
        return dict(time=d.time, phase=PHASES[self.phase_at(d.time)], ee_z=float(d.site_xpos[self.site][2]),
                    sheet_mean_z=float(d.flexvert_xpos[:, 2].mean()), seed=self.seed, placement=self.placement,
                    perturb=self.perturb)

    def _final(self):
        mt = self.mt
        a_l = mt["along_num"][0] / mt["along_den"][0] if mt["along_den"][0] > 0 else 0.0
        a_r = mt["along_num"][1] / mt["along_den"][1] if mt["along_den"][1] > 0 else 0.0
        lifted = bool(min(mt["hold_min"]) >= self.ok.grip_min_n)
        scooped = bool(mt["under_s"] >= self.ok.scoop_min_s)
        clamped = bool(a_l >= self.ok.clamp_along and a_r <= -self.ok.clamp_along)
        ft, fe = np.array(mt["f_true"]), np.array(mt["f_est"])
        force = None
        if len(ft) > 10:
            err = fe - ft
            force = dict(samples=len(ft), z_rmse_n=float(np.sqrt((err[:, 2] ** 2).mean())),
                         z_corr=float(np.corrcoef(ft[:, 2], fe[:, 2])[0, 1]) if ft[:, 2].std() > 0 else None,
                         xyz_rmse_n=float(np.sqrt((err ** 2).sum(axis=1).mean())),
                         true_z_peak_n=float(np.abs(ft[:, 2]).max()))
        rates = np.array(mt["action_rate"]) if mt["action_rate"] else np.zeros(1)
        return dict(success=lifted and scooped and clamped and not mt["unstable"],
                    checks=dict(lifted=lifted, scooped=scooped, clamped=clamped),
                    metrics=dict(hold_min_grip_n=[float(x) for x in mt["hold_min"]], under_s=mt["under_s"],
                                 along=[a_l, a_r], unstable=mt["unstable"],
                                 nonfinger_table_s=mt["nonfinger_table_steps"] * 5 * self.model.opt.timestep,
                                 self_collision_s=mt["self_collision_steps"] * 5 * self.model.opt.timestep,
                                 peak_tip_table_n=mt["peak_tip_table_n"], min_sigma_m=mt["min_sigma"],
                                 near_joint_limit_s=mt["near_limit_s"], saturated_s=mt["saturated_s"],
                                 peak_action_rate_rad_s=float(rates.max()), force_estimate=force))

    def _reward(self, info):
        """Placeholder shaping for later stages: progress up the lift while both fingers hold."""
        if "success" in info:
            return 10.0 if info["success"] else 0.0
        return 0.0


def git_sha():
    return subprocess.run(["git", "-C", str(Path(__file__).resolve().parents[1]), "rev-parse", "--short", "HEAD"],
                          capture_output=True, text=True).stdout.strip()
