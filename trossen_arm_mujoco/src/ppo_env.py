"""Stage 2 PPO environment for the scoop task (docs/stage2.md).

``PPOScoopEnv`` wraps ``ScoopEnv`` for one PPO combination:

    A  joint residual on C0 (the scripted reference)
    B  joint residual on C4 (setpoint-offset force, Stage 1's best controller)
    C  Cartesian residual through C1 (DLS differential IK)
    D  full setpoints, relative to the measured position (no controller; warm-started by cloning C0)
    E  B' (added after A-D): joint residual on C3 with the gains retuned on REALISTIC with the effort signal

The policy's action is 7 values in [-1, 1]: 6 for the arm and 1 for the gripper, scaled by the
bounds below. All combinations act at 50 Hz like C0-C4, and every command still goes through
``ScoopEnv.step`` as joint position setpoints.

Observations are a Dict: ``actor`` holds only what the real arm has (measured joints with noise,
tracking errors, the force estimate, the fingertip hinge angle, wrist-camera keypoints with noise
and dropout), ``critic`` adds privileged sim state (true contact forces, clean keypoints, success
quantities, the episode's perturbation values).

Randomization: with no ``options`` at reset, the env samples its own perturbations from the
current curriculum range (``set_scale``): each Stage 1 perturbation on with probability 0.7,
10 % of episodes nominal, between MODERATE (scale 0) and TRAIN (scale 1). Passing
``options={"perturb": ...}`` (evaluation) uses those values instead.

Protocol v2 (``SCOOP_PROTOCOL=v2`` or ``protocol="v2"``; docs/stage2_v2.md): combinations A (residual on
C0), B (on C4), C (on C3), D (Cartesian through C1), E (full setpoints, cloned from C0), every base at
its Stage 1 v2 gains, and training episodes drawn from REALISTIC v2 with no curriculum.

Protocol v3 (``SCOOP_PROTOCOL=v3``; docs/stage2_v3.md): v2 with the geometric audit's headline labels
as the success everywhere (ScoopEnv with ``SCOOP_SUCCESS=audited``): the hold-success reward, the
scooped and clamped milestones (from the audit's running state), the critic's underside time, and
every base at its Stage 1 v3 gains (tuned on the audited success).
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import gymnasium
import numpy as np
from scipy.spatial.transform import Rotation

from trossen_arm_mujoco.scoop_env import ARM_DOF, N_PHASES, PERTURB_KEYS, ScoopEnv
from trossen_arm_mujoco.src.scoop_controllers import CartesianIK, make_controller

ROOT = Path(__file__).resolve().parents[2]
TUNED = ROOT / "results/stage1/tuned_gains.json"
RETUNED = ROOT / "results/stage1_effort_retune/tuned_gains.json"  # C3 and C4 only

COMBOS = {
    "A": dict(base="C0", kind="joint"),
    "B": dict(base="C4", kind="joint"),
    "C": dict(base="C1", kind="cart"),
    "D": dict(base="C0", kind="full"),
    "E": dict(base="C3", kind="joint", tuned=RETUNED),
}
JOINT_BOUND = 0.05  # rad (residual, A, B and E)
GRIP_BOUND = 0.0  # A-C leave the gripper to the base controller, like C0-C4 (the 7th action is ignored)
CART_POS, CART_ROT = 0.010, 0.05  # m, rad (residual, C)
FULL_ARM, FULL_GRIP = 0.10, 0.005  # rad, m from the measured position (D)

NOMINAL = dict(table_dz=0.0, aim=0.0, hinge_scale=1.0, mu_tip_table=0.3, mu_paper_table=0.4, mu_tip_paper=0.4,
               young=4e9, kp_scale=1.0, frictionloss=0.1, q_noise=0.0, latency=0, closed_m=-2e-3, nudge_mm=0.0,
               push_n=0.0, f_scale=0.0, f_grav=0.0)
# Stage 1's combined sets (scripts/stage1.py), and TRAIN: 1.3x REALISTIC around nominal, finger-paper
# friction kept at REALISTIC (every controller fails at 0.15; above 0.6 is untested). Agreed 3 Dec 2026.
MODERATE = dict(table_dz=(-1.5e-3, 1.5e-3), aim=(-3e-3, 3e-3), hinge_scale=(1.0, 1.5), mu_tip_table=(0.25, 0.45),
                mu_paper_table=(0.3, 0.5), mu_tip_paper=(0.3, 0.5), young=(3e9, 5e9), kp_scale=(0.85, 1.15),
                frictionloss=(0.07, 0.15), q_noise=(2.5e-4, 2.5e-4), latency=(0, 1), closed_m=(-2.5e-3, -1.5e-3),
                nudge_mm=(0, 2), push_n=(0, 3))
REALISTIC = dict(table_dz=(-3e-3, 3e-3), aim=(-5e-3, 5e-3), hinge_scale=(1.0, 2.0), mu_tip_table=(0.2, 0.6),
                 mu_paper_table=(0.2, 0.6), mu_tip_paper=(0.2, 0.6), young=(2e9, 6e9), kp_scale=(0.7, 1.3),
                 frictionloss=(0.05, 0.2), q_noise=(5e-4, 5e-4), latency=(1, 3), closed_m=(-3e-3, -1e-3),
                 nudge_mm=(0, 4), push_n=(2, 5))
TRAIN = dict(table_dz=(-3.9e-3, 3.9e-3), aim=(-6.5e-3, 6.5e-3), hinge_scale=(1.0, 2.3), mu_tip_table=(0.17, 0.69),
             mu_paper_table=(0.14, 0.66), mu_tip_paper=(0.2, 0.6), young=(1.4e9, 6.6e9), kp_scale=(0.61, 1.39),
             frictionloss=(0.035, 0.23), q_noise=(0.0, 6.5e-4), latency=(0, 4), closed_m=(-3.3e-3, -0.7e-3),
             nudge_mm=(0, 5.2), push_n=(0, 6.5))
CURRICULUM = [0.0, 1 / 3, 2 / 3, 1.0]  # range scale levels, MODERATE -> TRAIN
TRAIN_SEED = 1_000_000  # training seeds never overlap Stage 1's evaluation seeds (< 400,000)

# REALISTIC protocol, v2 (docs/stage1_v2.md, docs/stage2_v2.md): one distribution for tuning, PPO
# training and evaluation. Every perturbation on in every episode, uniform within its range; no
# curriculum. SCOOP_PROTOCOL=v2 selects it (workers inherit the environment variable).
PROTOCOL = os.environ.get("SCOOP_PROTOCOL", "v1")
REALISTIC_V2 = dict(table_dz=(-3e-3, 3e-3), aim=(-8e-3, 8e-3), mu_tip_table=(0.2, 0.6), mu_paper_table=(0.2, 0.6),
                    mu_tip_paper=(0.2, 0.6), young=(2e9, 6e9), kp_scale=(0.7, 1.3), nudge_mm=(0, 4),
                    f_scale=(-0.10, 0.10), f_grav=(-0.05, 0.05))
V2_KEYS = list(REALISTIC_V2)
V2_TUNED = ROOT / "results/stage1_v2/tuned_gains.json"
V3_TUNED = ROOT / "results/stage1_v3/tuned_gains.json"
V2_COMBOS = {
    "A": dict(base="C0", kind="joint"),
    "B": dict(base="C4", kind="joint"),
    "C": dict(base="C3", kind="joint"),
    "D": dict(base="C1", kind="cart"),
    "E": dict(base="C0", kind="full"),
}
V2_TRAIN_SEED = 6_000_000  # v2 seed blocks are offset by 5,000,000 from v1's

# Sensing added for PPO (the controllers don't use these signals)
KP_NOISE_M = 0.0025  # wrist-camera keypoint noise
KP_HIDE_P, KP_SHOW_P = 0.1, 0.2  # per-step chance to lose / regain the keypoints during the close
HINGE_NOISE = np.deg2rad(0.5)
EDGE_NOISE_M, EDGE_NOISE_RAD = 0.002, np.deg2rad(1.0)  # the sheet edge located once at reset
FORCE_TAU = 0.05  # s, low-pass on the force estimate

# Reward (docs/stage2.md)
GAMMA = 0.998
R_SCOOPED, R_CLAMPED, R_LIFTED_OFF, R_SUCCESS = 1.0, 1.0, 1.0, 5.0
HEIGHT_K, HEIGHT_CAP = 10.0, 0.20
FORCE_FREE_N, FORCE_K = 5.0, 0.002
RES_K, RATE_K = 0.001, 0.001  # rate was 0.01: it mostly charged the exploration noise (sanity run)
R_CRASH, R_DROP = -5.0, -3.0
LIFTED_OFF_M = 0.005  # every sheet vertex this far above its resting height
DROP_STEPS = 10  # no finger-paper contact for this many control steps after lift-off = dropped

# The 14 Stage 1 perturbations, in the order the v1 critic sees them (later keys are not v1 inputs).
V1_KEYS = list(PERTURB_KEYS)[:14]

ACTOR_PARTS = ["hinge", "force", "keypoints"]  # inputs an ablation can remove from the actor


def sample_v2_perturb(rng) -> dict:
    """One REALISTIC v2 draw, the same form as stage1.sample_perturb (no integer keys in v2)."""
    return {k: float(rng.uniform(lo, hi)) for k, (lo, hi) in REALISTIC_V2.items()}


def load_gains(path=TUNED):
    tuned = json.loads(path.read_text())
    return {c: v["gains"] for c, v in tuned.items()}


def range_at(scale: float) -> dict:
    """Perturbation ranges interpolated between MODERATE (0) and TRAIN (1)."""
    return {k: tuple(lm + scale * (lt - lm) for lm, lt in zip(MODERATE[k], TRAIN[k])) for k in TRAIN}


def sample_train_perturb(rng, scale, p_active=0.7, p_nominal=0.1) -> dict:
    p = {}
    if rng.random() < p_nominal:
        return p
    for k, (lo, hi) in range_at(scale).items():
        if rng.random() < p_active:
            p[k] = int(rng.integers(round(lo), round(hi) + 1)) if k == "latency" else float(rng.uniform(lo, hi))
    return p


class ResidualC1(CartesianIK):
    """C1 with a Cartesian residual on its target pose (combination C)."""

    def act_residual(self, env, dp, drot):
        q, _, _ = env.sense()
        p_t, R_t = self.ref_pose(self.target_time())
        R_t = Rotation.from_rotvec(drot).as_matrix() @ R_t
        return np.r_[self.ik_command(q, p_t + dp, R_t), env.reference_action()[ARM_DOF]]


class PPOScoopEnv(gymnasium.Env):
    metadata = {"render_modes": []}

    def __init__(self, combo: str = "A", rank: int = 0, hide: tuple = (), force_signal: str = "effort",
                 scale: float = 0.0, p_active: float = 0.7, p_nominal: float = 0.1, seed_base: int | None = None,
                 protocol: str | None = None):
        self.protocol = protocol or PROTOCOL
        assert self.protocol in ("v1", "v2", "v3"), self.protocol
        self.audited = self.protocol == "v3"
        combos = COMBOS if self.protocol == "v1" else V2_COMBOS
        assert combo in combos, combo
        assert set(hide) <= set(ACTOR_PARTS), hide
        self.combo, self.kind = combo, combos[combo]["kind"]
        self.hide = tuple(hide)
        self.env = ScoopEnv(force_signal=force_signal)
        assert self.audited == (self.env.success_mode == "audited"), "v3 needs SCOOP_SUCCESS=audited, and only v3"
        self.scale, self.p_active, self.p_nominal = scale, p_active, p_nominal
        if seed_base is None:
            seed_base = TRAIN_SEED if self.protocol == "v1" else V2_TRAIN_SEED  # v3: the same episodes as v2
        self.rng = np.random.default_rng([seed_base, rank])
        gains = load_gains(dict(v2=V2_TUNED, v3=V3_TUNED).get(self.protocol) or combos[combo].get("tuned", TUNED))
        base = combos[combo]["base"]
        self.ctrl = ResidualC1(**gains["C1"]) if self.kind == "cart" else make_controller(base, **gains.get(base, {}))
        self.bound = {"joint": np.r_[[JOINT_BOUND] * ARM_DOF, GRIP_BOUND],
                      "cart": np.r_[[CART_POS] * 3, [CART_ROT] * 3, GRIP_BOUND],
                      "full": np.r_[[FULL_ARM] * ARM_DOF, FULL_GRIP]}[self.kind]
        self.action_space = gymnasium.spaces.Box(-1.0, 1.0, (7,), np.float32)
        self._reset_inner(seed=0)
        a, c = self._observation()
        self.observation_space = gymnasium.spaces.Dict({
            "actor": gymnasium.spaces.Box(-np.inf, np.inf, a.shape, np.float32),
            "critic": gymnasium.spaces.Box(-np.inf, np.inf, c.shape, np.float32)})

    def set_scale(self, scale: float):
        self.scale = float(scale)

    # ------------------------------------------------------------------------------- reset

    def reset(self, *, seed=None, options=None):
        super().reset(seed=None)
        options = options or {}
        for _ in range(20):  # a placement the planner can't solve counts as a failure in Stage 1; skip it here
            s = int(self.rng.integers(2**31)) if seed is None else seed
            if "perturb" in options:
                p = options["perturb"]
            elif self.protocol != "v1":  # no curriculum: always the full REALISTIC v2 distribution
                p = sample_v2_perturb(self.rng)
            else:
                p = sample_train_perturb(self.rng, self.scale, self.p_active, self.p_nominal)
            try:
                self._reset_inner(s, p)
                break
            except RuntimeError:
                if seed is not None:
                    raise
        return self._observation_dict(), self._info()

    def _reset_inner(self, seed, perturb=None):
        env = self.env
        env.reset(seed=seed, options=dict(perturb=perturb or {}))
        self.ctrl.reset(env)
        d = env.data
        self.srng = np.random.default_rng([seed, 2])  # sensing noise: same draws for every policy on a seed
        self.z0_min = float(d.flexvert_xpos[:, 2].min())
        self.z0_mean = float(d.flexvert_xpos[:, 2].mean())
        self.phi = 0.0
        self.sent = env.cmd.copy()  # last command sent (before any latency)
        self.pi_prev = np.zeros(7)
        self.res_prev = np.zeros(7)
        self.f_filt = np.zeros(3)
        self.kp_visible, self.kp_last = True, None
        e = env.edge
        self.edge_obs = np.r_[e[:2] + self.srng.normal(0, EDGE_NOISE_M, 2),
                              env.edge_yaw + self.srng.normal(0, EDGE_NOISE_RAD)]
        self.flags = dict(scooped=False, clamped=False, lifted_off=False)
        self.no_contact = 0
        self.contact = (env.sim.contact_detail()[0], 0.0)
        self.terms = dict(milestones=0.0, height=0.0, force=0.0, residual=0.0, rate=0.0, crash=0.0, drop=0.0)
        self.base_cache = self.sent.copy()
        self._sense_step()

    # ------------------------------------------------------------------------------- step

    def base_action(self):
        """The command with zero residual: the base controller's (A-C) or the reference (D)."""
        if self.kind == "cart":
            return self.ctrl.act_residual(self.env, np.zeros(3), np.zeros(3))
        return self.ctrl.act(self.env)

    def command(self, pi):
        env = self.env
        if self.kind == "joint":  # the base command was computed once, for this step's observation
            return self.base_cache + self.bound * pi, self._unused_grip(pi)
        if self.kind == "cart":
            a = self.ctrl.act_residual(env, CART_POS * pi[:3], CART_ROT * pi[3:6])
            return a, self._unused_grip(pi)
        q, _, _ = env.sense()
        g = env.data.qpos[env.model.jnt_qposadr[env.left_jnt]]
        a = np.r_[q, g] + self.bound * pi
        return a, (a - env.reference_action()) / self.bound

    @staticmethod
    def _unused_grip(pi):
        res = pi.copy()
        res[ARM_DOF] = 0.0  # no penalty on an action that does nothing
        return res

    def step(self, action):
        env = self.env
        pi = np.clip(np.asarray(action, float), -1.0, 1.0)
        a, res = self.command(pi)
        a = np.clip(a, env.ctrl_lo, env.ctrl_hi)
        _, _, unstable, truncated, info = env.step(a)
        self.sent = a
        self._sense_step()
        r, terminated = self._reward(info, res, unstable)
        self.pi_prev, self.res_prev = pi, res
        info = self._info(info)
        if terminated or truncated:
            if "success" not in info:
                info["success"] = False
            info["is_success"] = bool(info["success"])
            info["episode_terms"] = dict(self.terms)
            info["episode_flags"] = dict(self.flags)
        return self._observation_dict(), r, terminated, truncated, info

    def _reward(self, info, res, unstable):
        env, d, t, f = self.env, self.env.data, self.terms, self.flags
        r = 0.0
        parts, _ = env.sim.contact_detail()
        self.contact = (parts, env.step_stats["tip_table_n"])
        run = env.auditor.running() if self.audited else None
        if not f["scooped"] and (run["scooped"] if self.audited else env.mt["under_s"] >= env.ok.scoop_min_s):
            f["scooped"] = True
            r += R_SCOOPED
            t["milestones"] += R_SCOOPED
        fl, fr = parts["L"][0], parts["tip"][0] + parts["prox"][0]
        ph = env.phase_at(d.time)
        if not f["clamped"] and ph >= 3 and min(fl, fr) >= env.ok.grip_min_n and self.audited:
            # the audit's clamp: fingers on opposite sides of the sheet; the right finger underneath is
            # enough when the anchor has passed through (headline scoring)
            sl, sr = run["side_l"], run["side_r"]
            if (abs(sl) >= 0.6 and abs(sr) >= 0.6 and sl * sr < 0) or (run["anchor_through"] and sr <= -0.6):
                f["clamped"] = True
                r += R_CLAMPED
                t["milestones"] += R_CLAMPED
        elif not f["clamped"] and ph >= 3 and min(fl, fr) >= env.ok.grip_min_n:
            ax = d.xmat[env.model.jnt_bodyid[env.left_jnt]].reshape(3, 3) @ env.model.jnt_axis[env.left_jnt]
            a_l = parts["L"][1] @ ax / fl
            a_r = (parts["tip"][1] + parts["prox"][1]) @ ax / fr
            if a_l >= env.ok.clamp_along and a_r <= -env.ok.clamp_along:
                f["clamped"] = True
                r += R_CLAMPED
                t["milestones"] += R_CLAMPED
        z = d.flexvert_xpos[:, 2]
        if not f["lifted_off"] and z.min() > self.z0_min + LIFTED_OFF_M:
            f["lifted_off"] = True
            r += R_LIFTED_OFF
            t["milestones"] += R_LIFTED_OFF
        phi = min(float(z.mean()) - self.z0_mean, HEIGHT_CAP)
        rh = HEIGHT_K * (GAMMA * phi - self.phi)
        self.phi = phi
        rf = -FORCE_K * max(0.0, env.step_stats["tip_table_n"] - FORCE_FREE_N)
        rr = -RES_K * float(np.sum(res**2))
        rd = -RATE_K * float(np.sum((res - self.res_prev) ** 2))
        r += rh + rf + rr + rd
        t["height"] += rh
        t["force"] += rf
        t["residual"] += rr
        t["rate"] += rd
        terminated = False
        if unstable or env.step_stats["nonfinger_table"] or env.step_stats["self_collision"]:
            r += R_CRASH
            t["crash"] += R_CRASH
            terminated = True
        elif f["lifted_off"]:
            self.no_contact = self.no_contact + 1 if fl + fr < 1e-3 else 0
            if self.no_contact >= DROP_STEPS:
                r += R_DROP
                t["drop"] += R_DROP
                terminated = True
        if info.get("success"):
            r += R_SUCCESS
            t["milestones"] += R_SUCCESS
        return r, terminated

    # ------------------------------------------------------------------------------- observations

    def _sense_step(self):
        """Measurements for this control step, with the PPO sensing noise (drawn once per step)."""
        env, d = self.env, self.env.data
        q, qd, f = env.sense()
        a = env.control_dt / (FORCE_TAU + env.control_dt)
        self.f_filt = self.f_filt + a * (f[:3] - self.f_filt)
        ee = d.site_xpos[env.site]
        kp_true = (env.sheet_keypoints() - ee).ravel()
        if env.phase_at(d.time) == 2:  # the close: fingers and the rising sheet can block the wrist camera
            self.kp_visible = self.srng.random() >= (KP_HIDE_P if self.kp_visible else 1 - KP_SHOW_P)
        else:
            self.kp_visible = True
        kp_noisy = kp_true + self.srng.normal(0, KP_NOISE_M, kp_true.shape)
        if self.kp_visible or self.kp_last is None:
            self.kp_last = kp_noisy
        hinge = d.qpos[env.sim.hinge]
        self.meas = dict(q=q, qd=qd, kp=self.kp_last, kp_true=kp_true, hinge=hinge + self.srng.normal(0, HINGE_NOISE),
                         hinge_true=hinge, g=d.qpos[env.model.jnt_qposadr[env.left_jnt]])

    def _observation(self):
        env, d, m = self.env, self.env.data, self.meas
        ph = np.zeros(N_PHASES)
        ph[env.phase_at(d.time)] = 1.0
        t_left = max(0.0, env.ref["t"][-1] - d.time)
        actor = [m["q"], m["qd"], self.sent[:ARM_DOF] - m["q"], [m["g"], self.sent[ARM_DOF] - m["g"]]]
        if "force" not in self.hide:
            actor.append(self.f_filt)
        if "hinge" not in self.hide:
            actor.append([m["hinge"]])
        if "keypoints" not in self.hide:
            actor += [m["kp"], [float(self.kp_visible)]]
        if self.kind != "full":  # D must find the trajectory itself
            actor.append(self.base_cache)
        actor += [self.pi_prev, ph, [t_left], self.edge_obs]
        actor = np.concatenate(actor)
        parts, tip_table = self.contact
        pert = np.array([self._pert_norm(k) for k in (V1_KEYS if self.protocol == "v1" else V2_KEYS)])
        critic = np.concatenate([
            actor, d.qpos[:ARM_DOF], m["kp_true"], [m["hinge_true"]], env.true_gripper_force(),
            *[np.r_[parts[k][0], parts[k][1]] for k in ("L", "tip", "prox")], [tip_table],
            [env.auditor.running()["under_s"] if self.audited else env.mt["under_s"], self.phi, float(d.flexvert_xpos[:, 2].min()) - self.z0_min],
            [float(v) for v in self.flags.values()], pert])
        return actor.astype(np.float32), critic.astype(np.float32)

    def _observation_dict(self):
        # Controllers can hold state (C4 filters the force), so each step calls them exactly once.
        if self.kind != "full":
            self.base_cache = self.base_action()
        a, c = self._observation()
        return {"actor": a, "critic": c}

    def _pert_norm(self, k):
        p = self.env.perturb
        v = self.env.placement["aim_m"] if k == "aim" else p.get(k, NOMINAL[k])
        lo, hi = (TRAIN if self.protocol == "v1" else REALISTIC_V2)[k]
        return 0.0 if hi == lo else (2 * (v - lo) / (hi - lo) - 1)

    def _info(self, info=None):
        info = dict(info or self.env._info())
        info["perturb"] = dict(self.env.perturb)
        return info
