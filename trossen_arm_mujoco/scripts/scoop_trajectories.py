"""Compare ways of generating the scoop-and-lift trajectory for the right-edge side pinch.

Every method produces the same thing, a joint-position reference q_ref(t) plus a gripper
reference g_ref(t) that the position actuators track, through the same keyposes:

    start -> pre-pinch (6 cm above the edge) -> pinch (fingertips on the table)
          -> close the gripper -> lift +0.5 m (gripper level at the top) -> hold

Methods:
    joint    quintic (min-jerk) interpolation in joint space between IK keyposes
    cartesian straight lines in task space (lerp + slerp), tracked by warm-started IK
    rrt      RRT-Connect + shortcutting in the valid joint space for the free-space
             segments; short Cartesian moves for the segments in contact

Each plan is checked kinematically (IK convergence + Arm.classify at every sample) over a
grid of grasp points and start configurations, both strictly and phase-aware (the
near-singular check is skipped in the free-space approach, where nothing is controlled in
task space), and the nominal plan of each method is
played on the position actuators in the full scene with the paper.

    MUJOCO_GL=egl python trossen_arm_mujoco/scripts/scoop_trajectories.py
"""

import json
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

sys.path.insert(0, str(Path(__file__).resolve().parent))
from task_space_analysis import (  # noqa: E402
    ARM_DOF, GRIP_OPEN, LIFT_HEIGHT, OUT, PAPER_CENTER, PAPER_HALF, RIGHT_EDGE_Y, SIGMA_MIN, Arm,
    gripper_rotation, scoop_target, solve_valid,
)

DT = 0.02  # s between reference samples (50 Hz); the sim interpolates to its 2 ms step
PRE_HEIGHT = 0.06  # m above the table for the pre-pinch pose
PEEL_HEIGHT = 0.05  # m of vertical lift before the rrt method hands over to the planner
GRIP_CLOSED = -0.002  # m; negative closed offset so the fingers keep squeezing once they meet
# Segment durations (s), the same for every method so only the path differs.
T_APPROACH, T_DESCEND, T_CLOSE, T_SETTLE, T_LIFT, T_HOLD = 2.5, 1.5, 1.0, 0.3, 3.0, 1.0
METHODS = ["joint", "cartesian", "rrt"]
METHOD_COLORS = {"joint": "#457b9d", "cartesian": "#e76f51", "rrt": "#2a9d8f"}


def min_jerk(n):
    t = np.linspace(0.0, 1.0, n)
    return 10 * t**3 - 15 * t**4 + 6 * t**5


def keyposes(arm, q_start, edge_x, rng):
    """IK for pre-pinch, pinch and lift-top, chained so they share one arm branch."""
    p_pre, R_down = scoop_target(edge_x, clearance=PRE_HEIGHT)
    q_pre, _ = solve_valid(arm, p_pre, R_down, rng, starts=20, seed=q_start)
    if q_pre is None:
        return None
    p_pinch, _ = scoop_target(edge_x, clearance=0.0)
    q_pinch, ok = arm.ik(p_pinch, R_down, q_pre)
    if not ok or arm.classify(q_pinch) != 0:
        return None
    p_top = p_pinch + [0, 0, LIFT_HEIGHT]
    R_level = gripper_rotation(pitch=0.0)
    q_top, _ = solve_valid(arm, p_top, R_level, rng, starts=20, seed=q_pinch)
    if q_top is None:
        return None
    return dict(q_pre=q_pre, q_pinch=q_pinch, q_top=q_top, p_pre=p_pre, p_pinch=p_pinch,
                p_top=p_top, R_down=R_down, R_level=R_level)


# ---------------------------------------------------------------------- segment builders

def joint_segment(qa, qb, T):
    s = min_jerk(max(int(round(T / DT)), 2))[:, None]
    return qa + s * (qb - qa)


def cartesian_segment(arm, q0, pa, Ra, pb, Rb, T):
    """Straight line from (pa, Ra) to (pb, Rb), min-jerk timed, each sample's IK warm-started
    from the previous one. Returns None if IK loses the target."""
    n = max(int(round(T / DT)), 2)
    s = min_jerk(n)
    slerp = Slerp([0, 1], Rotation.from_matrix([Ra, Rb]))
    q, out = q0.copy(), []
    for si in s:
        q, ok = arm.ik(pa + si * (pb - pa), slerp([si]).as_matrix()[0], q, iters=60)
        if not ok:
            return None
        out.append(q.copy())
    return np.array(out)


def segment_valid(arm, qa, qb, allow_singular=False, res=0.03):
    ok = (0, 3) if allow_singular else (0,)
    n = int(np.ceil(np.abs(qb - qa).max() / res)) + 1
    return all(arm.classify(qa + t * (qb - qa)) in ok for t in np.linspace(0, 1, n)[1:])


def rrt_connect(arm, qa, qb, rng, allow_singular=False, step=0.2, max_iter=4000):
    """RRT-Connect in the valid joint space, then random shortcutting."""
    if segment_valid(arm, qa, qb, allow_singular):
        return [qa, qb]
    trees = [([qa], [-1]), ([qb], [-1])]

    def extend(tree, q_tgt):
        nodes, parents = tree
        i = int(np.argmin(np.linalg.norm(np.array(nodes) - q_tgt, axis=1)))
        d = q_tgt - nodes[i]
        dist = np.linalg.norm(d)
        q_new = q_tgt if dist <= step else nodes[i] + d * step / dist
        if not segment_valid(arm, nodes[i], q_new, allow_singular):
            return None
        nodes.append(q_new)
        parents.append(i)
        return q_new

    def path_to_root(tree, i):
        nodes, parents = tree
        out = []
        while i != -1:
            out.append(nodes[i])
            i = parents[i]
        return out

    for _ in range(max_iter):
        a, b = trees
        q_new = extend(a, rng.uniform(arm.lo, arm.hi))
        if q_new is not None:
            # Greedily connect the other tree to the new node.
            while True:
                q_c = extend(b, q_new)
                if q_c is None:
                    break
                if np.allclose(q_c, q_new):
                    pa_ = path_to_root(a, len(a[0]) - 1)[::-1]
                    pb_ = path_to_root(b, len(b[0]) - 1)
                    path = pa_ + pb_[1:]
                    if trees[0][0][0] is not qa:
                        path = path[::-1]
                    return shortcut(arm, path, rng, allow_singular)
        trees = [trees[1], trees[0]]
    return None


def shortcut(arm, path, rng, allow_singular=False, iters=150):
    path = list(path)
    for _ in range(iters):
        if len(path) < 3:
            break
        i, j = sorted(rng.choice(len(path), 2, replace=False))
        if j - i > 1 and segment_valid(arm, path[i], path[j], allow_singular):
            path = path[: i + 1] + path[j:]
    return path


def retime(path, T):
    """Min-jerk timing along the joint-space arc length of a piecewise-linear path."""
    path = np.array(path)
    s_knots = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))])
    s = min_jerk(max(int(round(T / DT)), 2)) * s_knots[-1]
    return np.array([np.interp(s, s_knots, path[:, j]) for j in range(ARM_DOF)]).T


# ---------------------------------------------------------------------- planners

def plan(method, arm, q_start, edge_x, rng):
    """Returns (q_ref [N,6], g_ref [N], phase [N], plan_seconds) or None."""
    t0 = time.perf_counter()
    k = keyposes(arm, q_start, edge_x, rng)
    if k is None:
        return None
    hold = lambda q, T: np.repeat(q[None], max(int(round(T / DT)), 1), axis=0)  # noqa: E731
    p_start, R_start = arm.fk(q_start)
    p_peel = k["p_pinch"] + [0, 0, PEEL_HEIGHT]

    if method == "joint":
        approach = joint_segment(q_start, k["q_pre"], T_APPROACH)
        descend = joint_segment(k["q_pre"], k["q_pinch"], T_DESCEND)
        lift = joint_segment(k["q_pinch"], k["q_top"], T_LIFT)
    elif method == "cartesian":
        approach = cartesian_segment(arm, q_start, p_start, R_start, k["p_pre"], k["R_down"], T_APPROACH)
        descend = None if approach is None else cartesian_segment(
            arm, approach[-1], k["p_pre"], k["R_down"], k["p_pinch"], k["R_down"], T_DESCEND)
        lift = None if descend is None else cartesian_segment(
            arm, descend[-1], k["p_pinch"], k["R_down"], k["p_top"], k["R_level"], T_LIFT)
    else:  # rrt: planner in free space, straight Cartesian moves near and in contact
        # Joint-space motion through a singularity is harmless for position servos, so the
        # free-space approach may cross one; the lift carries the sheet and may not.
        path = rrt_connect(arm, q_start, k["q_pre"], rng, allow_singular=True)
        approach = None if path is None else retime(path, T_APPROACH)
        descend = cartesian_segment(arm, k["q_pre"], k["p_pre"], k["R_down"], k["p_pinch"],
                                    k["R_down"], T_DESCEND)
        peel = None if descend is None else cartesian_segment(
            arm, descend[-1], k["p_pinch"], k["R_down"], p_peel, k["R_down"], 0.2 * T_LIFT)
        path = None if peel is None else rrt_connect(arm, peel[-1], k["q_top"], rng)
        lift = None if path is None else np.vstack([peel, retime(path, 0.8 * T_LIFT)])
    if approach is None or descend is None or lift is None:
        return None

    q_close = descend[-1]
    segs = [approach, descend, hold(q_close, T_CLOSE + T_SETTLE), lift, hold(lift[-1], T_HOLD)]
    q_ref = np.vstack(segs)
    n_close = int(round(T_CLOSE / DT))
    g_ref = np.concatenate([
        np.full(len(approach) + len(descend), GRIP_OPEN),
        GRIP_OPEN + min_jerk(n_close) * (GRIP_CLOSED - GRIP_OPEN),
        np.full(len(segs[2]) - n_close + len(lift) + len(segs[4]), GRIP_CLOSED),
    ])
    phase = np.concatenate([np.full(len(s), i) for i, s in enumerate(segs)])
    return q_ref, g_ref, phase, time.perf_counter() - t0


# ---------------------------------------------------------------------- evaluation

def kinematic_metrics(arm, q_ref, phase):
    labels, sig, tilt, ee = [], [], [], []
    for q in q_ref:
        labels.append(arm.classify(q))
        sig.append(np.linalg.svd(arm.jac(), compute_uv=False)[-1])
        R = arm.d.site_xmat[arm.site].reshape(3, 3)
        tilt.append(np.rad2deg(np.arccos(np.clip(-R[2, 0], -1, 1))))  # finger axis vs straight down
        ee.append(arm.d.site_xpos[arm.site].copy())
    labels, sig, tilt, ee = map(np.array, (labels, sig, tilt, ee))
    qd = np.diff(q_ref, axis=0) / DT
    contact = (phase == 1) | (phase == 2)
    descend = phase == 1
    # Horizontal drift of the fingertips while descending onto the edge.
    drift = np.linalg.norm(ee[descend, :2] - ee[descend][-1, :2], axis=1).max()
    # Phase-aware: near-singular is tolerated in the free-space approach only.
    phase_ok = (labels == 0) | ((labels == 3) & (phase == 0))
    return dict(
        valid=bool((labels == 0).all()),
        valid_phase_aware=bool(phase_ok.all()),
        first_invalid=int(labels[labels != 0][0]) if (labels != 0).any() else 0,
        sigma_min=float(sig.min()),
        tilt_contact_max_deg=float(tilt[contact].max()),
        descend_drift_mm=float(1e3 * drift),
        joint_path_rad=float(np.abs(np.diff(q_ref, axis=0)).sum()),
        ee_path_m=float(np.linalg.norm(np.diff(ee, axis=0), axis=1).sum()),
        peak_joint_speed=float(np.abs(qd).max()),
    ), sig, tilt, ee


def rollout(q_ref, g_ref, phase):
    """Play the reference on the position actuators in the full scene with the paper."""
    arm = Arm()
    m, d = arm.m, mujoco.MjData(arm.m)
    d.qpos[:ARM_DOF] = q_ref[0]
    d.qpos[6] = d.qpos[8] = g_ref[0]
    d.ctrl[:ARM_DOF], d.ctrl[6] = q_ref[0], g_ref[0]
    mujoco.mj_forward(m, d)
    sub = int(round(DT / m.opt.timestep))
    finger = arm.finger_body
    track, hinge, bad_contact, paper_z = [], [], 0, []
    t_ref = np.arange(len(q_ref)) * DT
    for i in range(len(q_ref) * sub):
        t = i * m.opt.timestep
        d.ctrl[:ARM_DOF] = [np.interp(t, t_ref, q_ref[:, j]) for j in range(ARM_DOF)]
        d.ctrl[6] = np.interp(t, t_ref, g_ref)
        mujoco.mj_step(m, d)
        if i % sub == 0:
            k = i // sub
            track.append(np.abs(d.qpos[:ARM_DOF] - q_ref[k]).max())
            hinge.append(d.qpos[7])
            paper_z.append(d.flexvert_xpos[:, 2].copy())
            for c in d.contact[: d.ncon]:
                if c.geom1 < 0 or c.geom2 < 0:
                    continue
                b1, b2 = m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]
                if arm.table in (b1, b2):
                    other = b2 if b1 == arm.table else b1
                    if arm.arm_body[other] and not finger[other] and other != arm.base:
                        bad_contact += 1
    paper_z = np.array(paper_z)
    return dict(
        max_tracking_err_rad=float(max(track)),
        max_hinge_deg=float(np.rad2deg(max(hinge))),
        nonfinger_table_contact_steps=int(bad_contact),
        paper_min_z_end_m=float(paper_z[-1].min()),
        paper_mean_z_end_m=float(paper_z[-1].mean()),
        lifted=bool(paper_z[-1].min() > 0.4),
    ), np.array(track), paper_z


# ---------------------------------------------------------------------- figure

PHASES = ["approach", "descend", "close", "lift", "hold"]


def fig_trajectories(nominal, sweep, rollouts):
    fig = plt.figure(figsize=(16, 10))
    gs = fig.add_gridspec(2, 3)

    # (a) side view (x-z) and (b) across the edge (-y, z) of the nominal EE paths
    for col, (title, ix, sign, xlabel) in enumerate([
            ("(a) EE paths, side view", 0, 1, "x (m)"),
            ("(b) EE paths, from the base (robot's right →)", 1, -1, "-y (m)")]):
        ax = fig.add_subplot(gs[0, col])
        ax.add_patch(plt.Rectangle((-1, -0.03), 2, 0.03, fc="#d9b38c", ec="#8d6e63"))
        if ix == 0:
            ax.plot([PAPER_CENTER[0] - PAPER_HALF, PAPER_CENTER[0] + PAPER_HALF], [0.002] * 2, "k", lw=3)
        else:
            ax.plot([-PAPER_HALF, PAPER_HALF], [0.002] * 2, "k", lw=3)
        for mth, (ee, phase) in nominal.items():
            ax.plot(sign * ee[:, ix], ee[:, 2], color=METHOD_COLORS[mth], lw=2, label=mth)
            ax.plot(sign * ee[0, ix], ee[0, 2], "o", color=METHOD_COLORS[mth])
        ax.plot(sign * (RIGHT_EDGE_Y if ix else PAPER_CENTER[0]), 0, "w*", ms=13, mec="k", zorder=5)
        ax.axhline(LIFT_HEIGHT, color="0.5", ls="--", lw=1)
        ax.set_aspect("equal")
        ax.set_xlim(*((0.05, 0.6) if ix == 0 else (-0.25, 0.3)))
        ax.set_ylim(-0.03, 0.6)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("z (m)")
        ax.set_title(title)
        ax.legend(fontsize=8, loc="upper left")

    # (c) distance from singularity over time
    ax = fig.add_subplot(gs[0, 2])
    for mth, r in rollouts.items():
        t = np.arange(len(r["sigma"])) * DT
        ax.plot(t, r["sigma"], color=METHOD_COLORS[mth], label=mth)
    ax.axhline(SIGMA_MIN, color="k", ls="--", lw=1, label="validity threshold")
    phase = next(iter(nominal.values()))[1]
    for i in range(1, len(PHASES)):
        ax.axvline(np.argmax(phase == i) * DT, color="0.8", lw=0.8)
    ax.set_xlabel("t (s)")
    ax.set_ylabel("σ_min of scaled Jacobian (m)")
    ax.set_title("(c) Distance from singularity (nominal)")
    ax.legend(fontsize=8)

    # (d) tilt from perpendicular over time
    ax = fig.add_subplot(gs[1, 0])
    for mth, r in rollouts.items():
        t = np.arange(len(r["tilt"])) * DT
        ax.plot(t, r["tilt"], color=METHOD_COLORS[mth], label=mth)
    for i in range(1, len(PHASES)):
        ax.axvline(np.argmax(phase == i) * DT, color="0.8", lw=0.8)
    ymax = ax.get_ylim()[1]
    for i, name in enumerate(PHASES):
        t0 = np.argmax(phase == i) * DT
        ax.text(t0 + 0.05, ymax * 0.95, name, fontsize=7, color="0.4", va="top")
    ax.set_xlabel("t (s)")
    ax.set_ylabel("finger axis vs straight down (deg)")
    ax.set_title("(d) Tilt from perpendicular (nominal)")
    ax.legend(fontsize=8, loc="center left")

    # (e) actuator tracking error in the sim rollout
    ax = fig.add_subplot(gs[1, 1])
    for mth, r in rollouts.items():
        t = np.arange(len(r["track"])) * DT
        ax.semilogy(t, np.maximum(r["track"], 1e-5), color=METHOD_COLORS[mth], label=mth)
    for i in range(1, len(PHASES)):
        ax.axvline(np.argmax(phase == i) * DT, color="0.8", lw=0.8)
    ax.set_xlabel("t (s)")
    ax.set_ylabel("max |q - q_ref| (rad)")
    ax.set_title("(e) Position-actuator tracking error in sim")
    ax.legend(fontsize=8)

    # (f) sweep summary
    ax = fig.add_subplot(gs[1, 2])
    ax.axis("off")
    rows = []
    for mth in METHODS:
        s = sweep[mth]
        rows.append([mth, f"{s['success']} / {s['success_phase']} / {s['n']}", f"{s['tilt_med']:.1f}", f"{s['drift_med']:.1f}",
                     f"{s['jpath_med']:.1f}", f"{s['speed_med']:.2f}", f"{1e3 * s['time_med']:.0f}"])
    tab = ax.table(cellText=rows, colLabels=["method", "valid plans\nstrict / phase / all", "tilt in\ncontact (°)",
                                             "descent\ndrift (mm)", "joint path\n(rad)",
                                             "peak q̇\n(rad/s)", "plan\ntime (ms)"],
                   loc="center", cellLoc="center",
                   colWidths=[0.17, 0.22, 0.13, 0.13, 0.13, 0.12, 0.12])
    tab.auto_set_font_size(False)
    tab.set_fontsize(8)
    tab.scale(1.15, 2.6)
    for (r, c), cell in tab.get_celld().items():
        if r > 0 and c == 0:
            cell.set_text_props(color=METHOD_COLORS[rows[r - 1][0]], weight="bold")
    ax.set_title(f"(f) Sweep: 5 grasp points × 5 starts\n(medians over phase-aware valid plans)")
    fig.tight_layout()
    fig.savefig(OUT / "trajectories.png", dpi=140)
    plt.close(fig)


def main():
    rng = np.random.default_rng(1)
    arm = Arm()

    # Sweep: grasp points along the right edge × start configurations (home + random valid
    # configurations with the EE at least 10 cm above the table, like the end of a previous try).
    starts = [np.zeros(ARM_DOF)]
    while len(starts) < 5:
        q = rng.uniform(arm.lo, arm.hi)
        if arm.classify(q) == 0 and arm.d.site_xpos[arm.site][2] > 0.1:
            starts.append(q)
    edge_xs = np.linspace(PAPER_CENTER[0] - 0.04, PAPER_CENTER[0] + 0.04, 5)
    sweep, per_plan = {}, {}
    for mth in METHODS:
        recs = []
        for qs in starts:
            for x in edge_xs:
                res = plan(mth, arm, qs, x, rng)
                if res is None:
                    recs.append(dict(planned=False))
                    continue
                q_ref, g_ref, phase, dt = res
                met, *_ = kinematic_metrics(arm, q_ref, phase)
                recs.append(dict(planned=True, plan_s=dt, **met))
        ok = [r for r in recs if r["planned"] and r["valid_phase_aware"]]
        med = lambda key: float(np.median([r[key] for r in ok])) if ok else float("nan")  # noqa: E731
        sweep[mth] = dict(
            n=len(recs), planned=sum(r["planned"] for r in recs),
            success=sum(r["planned"] and r["valid"] for r in recs), success_phase=len(ok),
            invalid_labels=[r["first_invalid"] for r in recs if r["planned"] and not r["valid"]],
            tilt_med=med("tilt_contact_max_deg"), drift_med=med("descend_drift_mm"),
            jpath_med=med("joint_path_rad"), speed_med=med("peak_joint_speed"),
            sigma_med=med("sigma_min"), time_med=med("plan_s"))
        per_plan[mth] = recs
        print(mth, json.dumps(sweep[mth]))

    # Nominal: home start, middle of the edge; played on the actuators with the paper.
    nominal, rollouts, rollout_summary = {}, {}, {}
    for mth in METHODS:
        res = plan(mth, arm, np.zeros(ARM_DOF), PAPER_CENTER[0], np.random.default_rng(2))
        if res is None:
            print(mth, "nominal plan failed")
            continue
        q_ref, g_ref, phase, _ = res
        met, sig, tilt, ee = kinematic_metrics(arm, q_ref, phase)
        sim, track, _ = rollout(q_ref, g_ref, phase)
        nominal[mth] = (ee, phase)
        rollouts[mth] = dict(sigma=sig, tilt=tilt, track=track)
        rollout_summary[mth] = dict(kinematic=met, sim=sim)
        np.savez(OUT / f"traj_{mth}.npz", q_ref=q_ref, g_ref=g_ref, phase=phase, dt=DT)
        print(mth, json.dumps(rollout_summary[mth]))

    fig_trajectories(nominal, sweep, rollouts)
    (OUT / "trajectories_summary.json").write_text(json.dumps(
        dict(sweep=sweep, nominal=rollout_summary, edge_xs=edge_xs.tolist(),
             starts=[s.round(3).tolist() for s in starts]), indent=2))


if __name__ == "__main__":
    main()
