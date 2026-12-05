"""Joint-, work- and task-space analysis for the scoop-and-lift task as configured
(config/scoop_task.json: 80 deg approach, 34 mm per carriage, fingertip 12 mm outside the edge and
pressed 11 mm, lift to ee_site 200 mm with the pitch turning 40 % of the way to level).

Samples the WXAI compliant arm in scene_wxai_paper.xml with the gripper at the task's opening,
labels every configuration valid / self-collision / non-finger table contact / near-singular, runs
the scripted planner (src/scoop_planner.py) over grids of sheet placement, approach angle, yaw and
aiming error, checks the nominal plan sample by sample, and writes the figures and summary.json
used in docs/scoop_task_plan.md section 1. (The first version of this script analysed the original
task, a perpendicular pinch at 30 mm lifted 0.5 m; its figures are in git history before this change.)

    MUJOCO_GL=egl python trossen_arm_mujoco/scripts/task_space_analysis.py
"""

import dataclasses
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np
from matplotlib.patches import Rectangle
from scipy.spatial.transform import Rotation, Slerp

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
# Kinematics, IK and pose validity live in the library; re-exported for the other scripts.
from trossen_arm_mujoco.src.arm_kinematics import (  # noqa: E402, F401
    ARM_BODIES, ARM_DOF, CHAR_LENGTH, FINGER_BODIES, GRIP_OPEN, PAPER_CENTER, PAPER_HALF,
    RIGHT_EDGE_Y, SCENE, SIGMA_MIN, Arm, _rot, gripper_rotation, scoop_target, solve_valid,
)
from trossen_arm_mujoco.src.scoop_planner import PlanParams, ScoopSim, plan_scoop  # noqa: E402
from trossen_arm_mujoco.src.scoop_task import load_task  # noqa: E402

OUT = ROOT / "docs/figures"
INVALID_NAMES = ["valid", "self-collision", "table contact (non-finger)", "near-singular"]
COLORS = ["#2a9d8f", "#e76f51", "#8d6e63", "#e9c46a"]
TASK = load_task()
PLAN = PlanParams.from_task(TASK)
LIFT_Z = TASK.lift.ee_height_m
LIFT_HEIGHT = 0.5  # the original task's lift above the grasp; still imported by the legacy scripts


class TaskArm(Arm):
    """Arm whose validity checks use a given gripper opening (the library default is 15.6 mm)."""

    def __init__(self, grip):
        super().__init__()
        self.grip = grip

    def set_q(self, q, grip=None):
        super().set_q(q, self.grip if grip is None else grip)


def nominal_plan(sim):
    edge = sim.place_paper(0.0, 0.0)
    (q_ref, g_ref, phase), why = plan_scoop(sim, PLAN, edge, 0.0)
    assert why is None, why
    return edge, q_ref, g_ref, phase


def sample_joint_space(arm, n, rng):
    Q = rng.uniform(arm.lo, arm.hi, size=(n, ARM_DOF))
    labels = np.empty(n, dtype=int)
    P = np.empty((n, 3))
    sig = np.empty(n)
    for i, q in enumerate(Q):
        labels[i] = arm.classify(q)
        P[i] = arm.d.site_xpos[arm.site]
        sig[i] = np.linalg.svd(arm.jac(), compute_uv=False)[-1]
    return Q, labels, P, sig


def fig_joint_space(arm, Q, labels, sig, q_ref):
    fig = plt.figure(figsize=(14, 4.6))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.15, 1.0, 1.0])
    ax = fig.add_subplot(gs[0])
    bins = 24
    for j in range(ARM_DOF):
        edges = np.linspace(arm.lo[j], arm.hi[j], bins + 1)
        idx = np.clip(np.digitize(Q[:, j], edges) - 1, 0, bins - 1)
        frac = np.array([(labels[idx == b] == 0).mean() for b in range(bins)])
        for b in range(bins):
            ax.add_patch(Rectangle((edges[b], j - 0.35), edges[b + 1] - edges[b], 0.7,
                                   fc=plt.cm.viridis(frac[b]), ec="none"))
    ax.set_xlim(-3.3, 3.3)
    ax.set_ylim(-0.6, ARM_DOF - 0.4)
    ax.set_yticks(range(ARM_DOF))
    ax.set_yticklabels([f"q{j}  [{np.rad2deg(lo):.0f}°, {np.rad2deg(hi):.0f}°]"
                        for j, lo, hi in zip(range(ARM_DOF), arm.lo, arm.hi)])
    ax.invert_yaxis()
    ax.set_xlabel("joint angle (rad)")
    ax.set_title(f"(a) Joint limits, shaded by valid fraction\n(gripper open {1e3 * arm.grip:.0f} mm per carriage)",
                 fontsize=10)
    sm = plt.cm.ScalarMappable(cmap="viridis", norm=plt.Normalize(0, 1))
    fig.colorbar(sm, ax=ax, fraction=0.04, pad=0.02, label="valid fraction")

    ax = fig.add_subplot(gs[1])
    n = 120
    q1s, q2s = np.linspace(arm.lo[1], arm.hi[1], n), np.linspace(arm.lo[2], arm.hi[2], n)
    grid = np.empty((n, n), dtype=int)
    for a, q1 in enumerate(q1s):
        for b, q2 in enumerate(q2s):
            grid[b, a] = arm.classify(np.array([q_ref[0], q1, q2, *q_ref[3:]]))
    ax.imshow(grid, origin="lower", extent=[q1s[0], q1s[-1], q2s[0], q2s[-1]],
              cmap=matplotlib.colors.ListedColormap(COLORS), vmin=-0.5, vmax=3.5, aspect="auto",
              interpolation="nearest")
    ax.plot(q_ref[1], q_ref[2], "w*", ms=15, mec="k")
    ax.set_xlabel("q1 shoulder (rad)")
    ax.set_ylabel("q2 elbow (rad)")
    ax.set_title("(b) Slice q1-q2 through the grasp pose\n"
                 f"(q0={q_ref[0]:.2f}, q3={q_ref[3]:.2f}, q4={q_ref[4]:.2f}, q5={q_ref[5]:.2f})", fontsize=10)
    handles = [Rectangle((0, 0), 1, 1, fc=c) for c in COLORS] + [
        plt.Line2D([], [], marker="*", color="w", mec="k", ms=12, ls="")]
    ax.legend(handles, INVALID_NAMES + ["grasp pose"], loc="upper right", fontsize=7, framealpha=0.9)

    ax = fig.add_subplot(gs[2])
    ax.hist(sig[labels != 1], bins=80, color="#457b9d", alpha=0.85)
    ax.axvline(SIGMA_MIN, color="#e76f51", ls="--", label=f"σ_min threshold = {SIGMA_MIN} m")
    ax.set_xlabel("smallest singular value of scaled Jacobian (m)")
    ax.set_ylabel("samples")
    ax.set_title("(c) Distance from singularity")
    counts = np.bincount(labels, minlength=4) / len(labels)
    txt = "\n".join(f"{nm}: {100 * c:.1f}%" for nm, c in zip(INVALID_NAMES, counts))
    ax.text(0.97, 0.97, f"N = {len(labels):,} uniform samples\n" + txt, transform=ax.transAxes,
            ha="right", va="top", fontsize=8, bbox=dict(fc="white", ec="0.7"))
    ax.legend(loc="center right", fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "joint_space.png", dpi=150)
    plt.close(fig)
    return counts


def fig_workspace(P, labels, p_pin, ee_path):
    valid = P[labels == 0]
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.6), gridspec_kw=dict(width_ratios=[1.1, 1.1, 0.9]))
    ax = axes[0]
    ax.add_patch(Rectangle((-0.06, -0.4), 0.8, 0.8, fc="none", ec="#8d6e63", lw=1.5, ls="--", zorder=3))
    c, h = PAPER_CENTER, PAPER_HALF
    ax.add_patch(Rectangle((c[0] - h, c[1] - h), 2 * h, 2 * h, fc="#f5ecd7", ec="k", lw=1.2, zorder=4))
    hb = ax.hexbin(valid[:, 0], valid[:, 1], gridsize=60, extent=(-0.7, 0.8, -0.75, 0.75), mincnt=1,
                   cmap="Blues", alpha=0.85)
    ax.plot(0, 0, "k^", ms=9, label="arm base", zorder=5)
    ax.plot([c[0] - h, c[0] + h], [RIGHT_EDGE_Y] * 2, color="#e76f51", lw=3, zorder=6, label="right edge")
    ax.plot(ee_path[:, 0], ee_path[:, 1], "k-", lw=1.2, zorder=6, label="planned ee_site path")
    ax.plot(*p_pin[:2], "w*", ms=13, mec="k", zorder=7, label="grasp point (ee_site)")
    ax.set_aspect("equal")
    ax.set_xlim(-0.7, 0.8)
    ax.set_ylim(-0.75, 0.75)
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.set_title("(a) Top view: valid EE positions")
    fig.colorbar(hb, ax=ax, fraction=0.04, label="samples")
    ax.legend(loc="lower left", fontsize=8)

    for ax, horiz, sel, xl, title in (
            (axes[1], 0, np.abs(valid[:, 1] - p_pin[1]) < 0.03, (-0.7, 0.8),
             f"(b) Side view, |y - ({p_pin[1]:.3f})| < 3 cm"),
            (axes[2], 1, np.abs(valid[:, 0] - p_pin[0]) < 0.03, (-0.6, 0.6),
             f"(c) Across the edge, |x - {p_pin[0]:.3f}| < 3 cm")):
        sl = valid[sel]
        u = sl[:, 0] if horiz == 0 else -sl[:, 1]
        hb = ax.hexbin(u, sl[:, 2], gridsize=55 if horiz == 0 else 40, extent=(*xl, -0.3 if horiz == 0 else -0.05, 0.85),
                       mincnt=1, cmap="Blues", alpha=0.85)
        ax.add_patch(Rectangle((xl[0] if horiz else -0.06, -0.03), (xl[1] - xl[0]) if horiz else 0.8, 0.03,
                               fc="#d9b38c", ec="#8d6e63"))
        pu = ee_path[:, 0] if horiz == 0 else -ee_path[:, 1]
        ax.plot(pu, ee_path[:, 2], "k-", lw=1.2, label="planned ee_site path")
        ax.axhline(LIFT_Z, color="#e76f51", ls="--", lw=1.2, label=f"lift target, ee_site at {1e3 * LIFT_Z:.0f} mm")
        ax.plot(p_pin[0] if horiz == 0 else -p_pin[1], p_pin[2], "w*", ms=13, mec="k")
        ax.set_aspect("equal")
        ax.set_xlim(*xl)
        ax.set_ylim(-0.3 if horiz == 0 else -0.05, 0.85)
        ax.set_xlabel("x (m)" if horiz == 0 else "-y (m)  (robot's right →)")
        ax.set_ylabel("z (m)")
        ax.set_title(title)
        fig.colorbar(hb, ax=ax, fraction=0.04 if horiz == 0 else 0.05, label="samples")
        ax.legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "workspace.png", dpi=150)
    plt.close(fig)


def plan_grid(sim, shifts_mm, approaches, yaws_deg, aims_mm):
    """1 if the scripted planner finds the whole plan (every IK along it), else 0."""
    out = np.zeros((len(approaches), len(shifts_mm), len(yaws_deg), len(aims_mm)), dtype=int)
    for a, ap in enumerate(approaches):
        for s, sh in enumerate(shifts_mm):
            for y, yw in enumerate(yaws_deg):
                edge = sim.place_paper(sh / 1e3, np.deg2rad(yw))
                for k, aim in enumerate(aims_mm):
                    p = dataclasses.replace(PLAN, approach_deg=ap, tip_out_m=PLAN.tip_out_m + aim / 1e3)
                    out[a, s, y, k] = plan_scoop(sim, p, edge, np.deg2rad(yw))[1] is None
    return out


def finger_angle(R):
    """Angle of the finger axis (EE x) below horizontal, deg: 90 = straight down, 0 = level."""
    return float(np.rad2deg(np.arcsin(np.clip(-R[2, 0], -1, 1))))


def lift_map(arm, sim, edge, q_pin, p_pin, rng):
    """Validity over (tilt toward level, ee_site height) above the grasp point, with the
    orientation interpolated as the planner does (slerp from the grasp orientation to level)."""
    R0 = gripper_rotation(lean=np.deg2rad(90 - TASK.grasp.approach_deg))
    slerp = Slerp([0, 1], Rotation.from_matrix([R0, gripper_rotation(pitch=0.0)]))
    fracs = np.linspace(0, 1, 13)
    zs = np.arange(0.0, 0.401, 0.025)
    grid = np.full((len(zs), len(fracs)), -1)
    for i, z in enumerate(zs):
        for j, f in enumerate(fracs):
            R = slerp([f]).as_matrix()[0]
            _, grid[i, j] = solve_valid(arm, np.array([p_pin[0], p_pin[1], z]), R, rng, starts=8, seed=q_pin)
    return fracs, zs, grid, [finger_angle(slerp([f]).as_matrix()[0]) for f in fracs]


def plan_check(arm, q_ref, g_ref, phase):
    """Validity label, sigma_min, ee_site position and finger angle at every sample of a plan,
    with the gripper at the planned opening."""
    lab, sig, ee, ang = [], [], [], []
    for q, g in zip(q_ref, g_ref):
        arm.grip = g
        lab.append(arm.classify(q))
        sig.append(np.linalg.svd(arm.jac(), compute_uv=False)[-1])
        ee.append(arm.d.site_xpos[arm.site].copy())
        ang.append(finger_angle(arm.d.site_xmat[arm.site].reshape(3, 3)))
    arm.grip = PLAN.opening_m
    return np.array(lab), np.array(sig), np.array(ee), np.array(ang)


def fig_task_space(shifts, approaches, g_b, yaws, aims, g_c, fracs, zs, lgrid, angles, plan, phase):
    lab, sig, ee, ang = plan
    fig = plt.figure(figsize=(14, 9.5))
    gs = fig.add_gridspec(2, 2)
    cmap2 = matplotlib.colors.ListedColormap(["#bbbbbb", COLORS[0]])

    ax = fig.add_subplot(gs[0, 0])
    t = np.arange(len(sig)) * 0.02
    for i, nm in enumerate(["approach", "descend", "close", "lift", "hold"]):
        sel = phase == i
        if sel.any():
            ax.axvspan(t[sel][0], t[sel][-1], color=plt.cm.Pastel1(i), alpha=0.6, lw=0)
            ax.text(t[sel].mean(), 0.97, nm, transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=8)
    ax.plot(t, sig, color="#457b9d", label="σ_min of the scaled Jacobian (m)")
    ax.axhline(SIGMA_MIN, color="#e76f51", ls="--", lw=1, label=f"threshold {SIGMA_MIN} m")
    ax2 = ax.twinx()
    ax2.plot(t, ang, color="k", lw=1.2, label="finger angle below horizontal (°)")
    ax2.plot(t, ee[:, 2] * 1e3 / 2.5, color="#e76f51", lw=1.2, ls=":", label="ee_site height (mm / 2.5)")
    ax.set_xlabel("time (s)")
    ax.set_ylabel("σ_min (m)")
    ax2.set_ylabel("deg  |  mm / 2.5")
    ax.set_title("(a) The nominal plan: distance from singularity, gripper angle, height")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=7, loc="center left")

    ax = fig.add_subplot(gs[0, 1])
    ds, da = shifts[1] - shifts[0], approaches[1] - approaches[0]
    ax.imshow(g_b, origin="lower", cmap=cmap2, vmin=-0.5, vmax=1.5, aspect="auto",
              extent=[shifts[0] - ds / 2, shifts[-1] + ds / 2, approaches[0] - da / 2, approaches[-1] + da / 2])
    sh = 1e3 * TASK.randomization.shift_along_edge_m
    ax.add_patch(Rectangle((-sh, TASK.grasp.approach_deg - 0.5), 2 * sh, 1, fc="none", ec="k", lw=1.5))
    ax.set_xlabel("sheet shift along the edge (mm)")
    ax.set_ylabel("approach angle (deg; 90 = fingers straight down)")
    ax.set_title("(b) Planner succeeds (green) by sheet shift and approach angle\n"
                 "(yaw 0, no aiming error; box = the task's ±10 mm at 80°)", fontsize=10)

    ax = fig.add_subplot(gs[1, 0])
    dy = yaws[1] - yaws[0]
    ax.imshow(g_c, origin="lower", cmap=cmap2, vmin=-0.5, vmax=1.5, aspect="auto",
              extent=[-0.5, len(aims) - 0.5, yaws[0] - dy / 2, yaws[-1] + dy / 2])
    ax.set_xticks(range(len(aims)))
    ax.set_xticklabels([f"{a:g}" for a in aims])
    ax.set_xlabel("aiming error (mm, + = further outside the edge)")
    ax.set_ylabel("sheet yaw (deg)")
    ax.axhspan(-TASK.randomization.yaw_deg, TASK.randomization.yaw_deg, color="k", alpha=0.06)
    ax.set_title("(c) Planner succeeds by yaw and aiming error (80°, no shift)\n"
                 "(shaded: the task's ±5° yaw; REALISTIC v2 aims within ±8 mm)", fontsize=10)

    ax = fig.add_subplot(gs[1, 1])
    cmap = matplotlib.colors.ListedColormap(["#bbbbbb"] + COLORS)
    dz = zs[1] - zs[0]
    ax.imshow(lgrid, origin="lower", cmap=cmap, vmin=-1.5, vmax=3.5, aspect="auto",
              extent=[-0.5, len(fracs) - 0.5, zs[0] - dz / 2, zs[-1] + dz / 2])
    ax.set_xticks(range(len(fracs))[::2])
    ax.set_xticklabels([f"{a:.0f}°" for a in angles[::2]])
    ax.axhline(LIFT_Z, color="#e76f51", ls="--", label=f"lift target {1e3 * LIFT_Z:.0f} mm")
    lift = phase == 3
    f_plan = np.interp(ang[lift], angles[::-1], np.arange(len(fracs))[::-1])
    ax.plot(f_plan, ee[lift, 2], "w-", lw=2.5)
    ax.plot(f_plan, ee[lift, 2], "k--", lw=1.2, label="planned lift (peel, then turn 40 % toward level)")
    ax.set_xlabel("finger angle below horizontal (90° = down, 0° = level), along the planner's slerp")
    ax.set_ylabel("ee_site height above the table (m)")
    ax.set_title("(d) Lift: valid orientations by height above the grasp point")
    handles = [Rectangle((0, 0), 1, 1, fc=c) for c in ["#bbbbbb"] + COLORS]
    leg = ax.legend(handles, ["IK failed"] + INVALID_NAMES, fontsize=7, loc="upper right")
    ax.add_artist(leg)
    ax.legend(fontsize=7, loc="center right")
    fig.tight_layout()
    fig.savefig(OUT / "task_space.png", dpi=150)
    plt.close(fig)


def render_poses(arm, q_ref, g_ref, phase):
    i_pin = np.where(phase == 2)[0][0]
    i_top = len(q_ref) - 1
    renderer = mujoco.Renderer(arm.m, 480, 640)
    views = [(i_pin, [0.24, -0.04, 0.12], 1.0, 120, -20, "grasp pose (80° approach, fingertip pressed)"),
             (i_pin, [0.30, -0.06, 0.02], 0.30, 165, -12, "close-up: compliant fingertip outside the edge"),
             (i_top, [0.22, -0.03, 0.15], 1.1, 120, -12, f"top of the lift (ee_site {1e3 * LIFT_Z:.0f} mm)")]
    imgs, titles = [], []
    for i, lookat, dist, az, el, title in views:
        arm.set_q(q_ref[i], grip=g_ref[i])
        mujoco.mj_forward(arm.m, arm.d)
        cam = mujoco.MjvCamera()
        cam.lookat[:] = lookat
        cam.distance, cam.azimuth, cam.elevation = dist, az, el
        renderer.update_scene(arm.d, cam)
        imgs.append(renderer.render())
        titles.append(title)
    renderer.close()
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.4))
    for ax, img, t in zip(axes, imgs, titles):
        ax.imshow(img)
        ax.set_title(t)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(OUT / "scene_poses.png", dpi=130)
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    sim = ScoopSim()
    edge, q_ref, g_ref, phase = nominal_plan(sim)
    arm = TaskArm(PLAN.opening_m)
    q_pin = q_ref[np.where(phase == 2)[0][0]]
    p_pin, _ = arm.fk(q_pin)
    plan = plan_check(arm, q_ref, g_ref, phase)

    Q, labels, P, sig = sample_joint_space(arm, 60000, rng)
    counts = fig_joint_space(arm, Q, labels, sig, q_pin)
    fig_workspace(P, labels, p_pin, plan[2])

    shifts, approaches = np.arange(-30, 31, 5), np.arange(55, 91, 5)
    yaws, aims = np.arange(-10, 10.1, 2.5), [-14, -8, -4, 0, 4, 8, 11, 14, 17]
    g_b = plan_grid(sim, shifts, approaches, [0.0], [0.0])[:, :, 0, 0]
    g_c = plan_grid(sim, [0.0], [TASK.grasp.approach_deg], yaws, aims)[0, 0]
    fracs, zs, lgrid, angles = lift_map(arm, sim, edge, q_pin, p_pin, rng)
    fig_task_space(shifts, approaches, g_b, yaws, aims, g_c, fracs, zs, lgrid, angles, plan, phase)
    render_poses(arm, q_ref, g_ref, phase)

    lab, psig, ee, ang = plan
    valid = P[labels == 0]
    names = ["approach", "descend", "close", "lift", "hold"]
    lift = phase == 3
    summary = {
        "task": {"approach_deg": TASK.grasp.approach_deg, "opening_per_carriage_m": PLAN.opening_m,
                 "tip_outside_edge_m": TASK.grasp.tip_outside_edge_m, "press_m": TASK.grasp.fingertip_press_m,
                 "lift_ee_height_m": LIFT_Z, "pitch_level_at_m": TASK.lift.pitch_level_at_m},
        "samples": int(len(labels)),
        "fractions": dict(zip(INVALID_NAMES, map(float, counts))),
        "valid_reach_max_m": float(np.linalg.norm(valid[:, :2], axis=1).max()),
        "valid_z_max_m": float(valid[:, 2].max()),
        "q_grasp": q_pin.round(3).tolist(), "p_grasp": p_pin.round(4).tolist(),
        "q_top": q_ref[-1].round(3).tolist(), "p_top": ee[-1].round(4).tolist(),
        "plan_seconds": float(len(q_ref) * 0.02),
        "plan_phase_seconds": {nm: float((phase == i).sum() * 0.02) for i, nm in enumerate(names)},
        "plan_invalid_samples_by_phase": {nm: {INVALID_NAMES[k]: int(((phase == i) & (lab == k)).sum())
                                               for k in (1, 2, 3)} for i, nm in enumerate(names)},
        "plan_sigma_min_by_phase": {nm: float(psig[phase == i].min()) for i, nm in enumerate(names)},
        "finger_angle_grasp_deg": float(ang[phase == 2].mean()), "finger_angle_top_deg": float(ang[-1]),
        "lift_x_drift_m": float(np.ptp(ee[lift, 0])), "lift_y_drift_m": float(np.ptp(ee[lift, 1])),
        "plan_ok_by_approach_deg_shift_mm": {f"{a}": dict(zip(map(str, shifts), map(int, g_b[i])))
                                             for i, a in enumerate(approaches)},
        "plan_ok_by_yaw_deg_aim_mm": {f"{y:g}": dict(zip(map(str, aims), map(int, g_c[i])))
                                      for i, y in enumerate(yaws)},
        "lift_map_heights_m": zs.round(3).tolist(), "lift_map_finger_angles_deg": np.round(angles, 1).tolist(),
        "lift_map_valid": (lgrid == 0).astype(int).tolist(),
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: v for k, v in summary.items() if not k.startswith("lift_map")}, indent=1))


if __name__ == "__main__":
    main()
