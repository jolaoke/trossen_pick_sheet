"""Joint-, work- and task-space analysis for the paper scoop-and-lift task.

Samples the WXAI compliant arm in scene_wxai_paper.xml, labels every configuration
as valid / self-collision / non-finger table contact / near-singular, solves IK for
scoop poses along the paper edge, and writes the figures used in docs/scoop_task_plan.md.

    MUJOCO_GL=egl python trossen_arm_mujoco/scripts/task_space_analysis.py
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np
from matplotlib.patches import FancyArrowPatch, Polygon, Rectangle

ROOT = Path(__file__).resolve().parents[2]
SCENE = ROOT / "trossen_arm_mujoco/assets/wxai/scene_wxai_paper.xml"
OUT = ROOT / "docs/figures"

ARM_DOF = 6
GRIP_OPEN = 0.044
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
LIFT_HEIGHT = 0.5

INVALID_NAMES = ["valid", "self-collision", "table contact (non-finger)", "near-singular"]
COLORS = ["#2a9d8f", "#e76f51", "#8d6e63", "#e9c46a"]


class Arm:
    def __init__(self):
        self.m = mujoco.MjModel.from_xml_path(str(SCENE))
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


def scoop_rotation(yaw, attack, roll=np.pi / 2):
    """EE x-axis points along the approach (yaw in the table plane, pitched down by
    `attack`); roll = +90 deg makes the opening axis vertical with the compliant
    right finger underneath."""
    cz, sz = np.cos(yaw), np.sin(yaw)
    cy, sy = np.cos(attack), np.sin(attack)
    cx, sx = np.cos(roll), np.sin(roll)
    Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    return Rz @ Ry @ Rx


# Lower fingertip relative to ee_site in the EE frame, gripper fully open (from FK).
LOWER_TIP_OFFSET = np.array([0.0, -0.048, 0.0])


def scoop_target(edge_xy, yaw, attack, clearance=0.003, roll=np.pi / 2):
    R = scoop_rotation(yaw, attack, roll)
    tip_world = np.array([edge_xy[0], edge_xy[1], clearance])
    return tip_world - R @ LOWER_TIP_OFFSET, R


def solve_valid(arm, p, R, rng, starts=12):
    """Multi-start IK. Returns (q, 0) on a valid solution, else (None, label) with the
    label of the last converged-but-invalid solution, or -1 if IK never converged."""
    label = -1
    for _ in range(starts):
        q, ok = arm.ik(p, R, rng.uniform(arm.lo, arm.hi))
        if ok:
            label = arm.classify(q)
            if label == 0:
                return q, 0
    return None, label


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


def draw_table_top(ax):
    ax.add_patch(Rectangle((-0.06, -0.4), 0.8, 0.8, fc="none", ec="#8d6e63", lw=1.5, ls="--", zorder=3))
    c, h = PAPER_CENTER, PAPER_HALF
    ax.add_patch(Rectangle((c[0] - h, c[1] - h), 2 * h, 2 * h, fc="#f5ecd7", ec="k", lw=1.2, zorder=4))


def fig_joint_space(arm, Q, labels, sig, rng):
    fig = plt.figure(figsize=(14, 4.6))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.15, 1.0, 1.0])

    # (a) per-joint range and marginal validity
    ax = fig.add_subplot(gs[0])
    names = [f"q{i}" for i in range(ARM_DOF)]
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
    ax.set_yticklabels([f"{n}  [{np.rad2deg(l):.0f}°, {np.rad2deg(h):.0f}°]"
                        for n, l, h in zip(names, arm.lo, arm.hi)])
    ax.invert_yaxis()
    ax.set_xlabel("joint angle (rad)")
    ax.set_title("(a) Joint limits, shaded by fraction of valid samples")
    sm = plt.cm.ScalarMappable(cmap="viridis", norm=plt.Normalize(0, 1))
    fig.colorbar(sm, ax=ax, fraction=0.04, pad=0.02, label="valid fraction")

    # (b) shoulder-elbow slice with the wrist held at a scoop-like configuration
    ax = fig.add_subplot(gs[1])
    n = 120
    q1s = np.linspace(arm.lo[1], arm.hi[1], n)
    q2s = np.linspace(arm.lo[2], arm.hi[2], n)
    grid = np.empty((n, n), dtype=int)
    for a, q1 in enumerate(q1s):
        for b, q2 in enumerate(q2s):
            grid[b, a] = arm.classify(np.array([0.0, q1, q2, 0.6, 0.0, 1.57]))
    cmap = matplotlib.colors.ListedColormap(COLORS)
    ax.imshow(grid, origin="lower", extent=[q1s[0], q1s[-1], q2s[0], q2s[-1]],
              cmap=cmap, vmin=-0.5, vmax=3.5, aspect="auto", interpolation="nearest")
    ax.set_xlabel("q1 shoulder (rad)")
    ax.set_ylabel("q2 elbow (rad)")
    ax.set_title("(b) Slice q1-q2  (q0=0, q3=0.6, q4=0, q5=π/2)")
    handles = [Rectangle((0, 0), 1, 1, fc=c) for c in COLORS]
    ax.legend(handles, INVALID_NAMES, loc="upper right", fontsize=7, framealpha=0.9)

    # (c) category breakdown and singular-value distribution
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


def fig_workspace(P, labels):
    valid = P[labels == 0]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.4))

    ax = axes[0]
    draw_table_top(ax)
    h = ax.hexbin(valid[:, 0], valid[:, 1], gridsize=60, extent=(-0.7, 0.8, -0.75, 0.75),
                  mincnt=1, cmap="Blues", alpha=0.85)
    ax.plot(0, 0, "k^", ms=9, label="arm base", zorder=5)
    ax.plot([], [], color="#8d6e63", ls="--", label="table edge")
    ax.set_aspect("equal")
    ax.set_xlim(-0.7, 0.8)
    ax.set_ylim(-0.75, 0.75)
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.set_title("(a) Top view: valid EE positions (density)")
    fig.colorbar(h, ax=ax, fraction=0.04, label="samples")
    ax.legend(loc="lower left", fontsize=8)

    ax = axes[1]
    sl = valid[np.abs(valid[:, 1]) < 0.05]
    h = ax.hexbin(sl[:, 0], sl[:, 2], gridsize=55, extent=(-0.7, 0.8, -0.3, 0.85),
                  mincnt=1, cmap="Blues", alpha=0.85)
    ax.add_patch(Rectangle((-0.06, -0.03), 0.8, 0.03, fc="#d9b38c", ec="#8d6e63"))
    ax.plot([0.25, 0.35], [0.002, 0.002], color="k", lw=3, label="paper")
    ax.axhline(LIFT_HEIGHT, color="#e76f51", ls="--", lw=1.2, label="lift target z = 0.5 m")
    ax.annotate("", xy=(0.30, LIFT_HEIGHT), xytext=(0.30, 0.02),
                arrowprops=dict(arrowstyle="->", color="#e76f51", lw=1.5))
    ax.plot(0, 0.0, "k^", ms=9)
    ax.set_aspect("equal")
    ax.set_xlim(-0.7, 0.8)
    ax.set_ylim(-0.3, 0.85)
    ax.set_xlabel("x (m)")
    ax.set_ylabel("z (m)")
    ax.set_title("(b) Side view, slice |y| < 5 cm")
    fig.colorbar(h, ax=ax, fraction=0.04, label="samples")
    ax.legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "workspace.png", dpi=150)
    plt.close(fig)


def scoop_feasibility(arm, rng):
    """IK feasibility of the scoop pose over edge position and attack angle (radial
    approach), and around the paper perimeter (approach normal to each edge)."""
    xs = np.linspace(0.12, 0.55, 18)
    attacks = np.deg2rad(np.linspace(0, 60, 13))
    radial = np.full((len(attacks), len(xs)), -1)
    for i, a in enumerate(attacks):
        for j, x in enumerate(xs):
            p, R = scoop_target((x, 0.0), 0.0, a)
            _, label = solve_valid(arm, p, R, rng)
            radial[i, j] = label

    # perimeter: walk the four edges, approach direction = inward normal
    c, h = PAPER_CENTER, PAPER_HALF
    pts, yaws = [], []
    for s in np.linspace(-h, h, 9):
        pts += [(c[0] - h, c[1] + s), (c[0] + h, c[1] + s), (c[0] + s, c[1] - h), (c[0] + s, c[1] + h)]
        yaws += [0.0, np.pi, np.pi / 2, -np.pi / 2]
    perim = []
    for xy, yaw in zip(pts, yaws):
        best = None
        for a in np.deg2rad([10, 20, 30, 40, 50, 60]):
            p, R = scoop_target(xy, yaw, a)
            q, label = solve_valid(arm, p, R, rng, starts=8)
            if label == 0:
                best = np.rad2deg(a)
                break
        perim.append((xy, yaw, best))

    # roll of the opening axis vs attack angle at the near edge
    rolls = np.deg2rad(np.arange(30, 91, 10))
    roll_map = np.full((len(attacks), len(rolls)), -1)
    for i, a in enumerate(attacks):
        for j, r in enumerate(rolls):
            p, R = scoop_target((PAPER_CENTER[0] - PAPER_HALF, 0.0), 0.0, a, roll=r)
            _, roll_map[i, j] = solve_valid(arm, p, R, rng, starts=8)
    return xs, attacks, radial, perim, rolls, roll_map


def fig_task_space(xs, attacks, radial, perim, rolls, roll_map):
    fig = plt.figure(figsize=(14, 9.5))
    gs = fig.add_gridspec(2, 2)

    # (a) schematic of the task parameters, side view through the approach plane
    ax = fig.add_subplot(gs[0, 0])
    ax.add_patch(Rectangle((-0.06, -0.012), 0.2, 0.012, fc="#d9b38c", ec="#8d6e63"))
    ax.plot([0.0, 0.1], [0.0008, 0.0008], color="k", lw=3)
    ax.text(0.05, 0.004, "paper (0.1 mm)", ha="center", fontsize=8)
    a = np.deg2rad(20)
    tip = np.array([-0.004, 0.0])
    d = np.array([np.cos(a), -np.sin(a)])
    n = np.array([np.sin(a), np.cos(a)])
    lower = [tip - 0.06 * d, tip, tip + 0.004 * n, tip - 0.06 * d + 0.006 * n]
    upper_tip = tip + 0.045 * n + 0.01 * d
    upper = [upper_tip - 0.06 * d, upper_tip, upper_tip + 0.005 * n, upper_tip - 0.06 * d + 0.006 * n]
    ax.add_patch(Polygon(lower, fc="#264653", ec="k"))
    ax.add_patch(Polygon(upper, fc="#2a9d8f", ec="k"))
    ax.add_patch(FancyArrowPatch(tip - 0.09 * d, tip - 0.065 * d, arrowstyle="->", mutation_scale=12))
    ax.plot([tip[0] - 0.09, tip[0] - 0.04], [tip[1], tip[1]], "k:", lw=0.8)
    ax.text(tip[0] - 0.1, 0.012, "α attack", fontsize=9)
    ax.annotate("", xy=(0.0, 0.07), xytext=(0.0, 0.02),
                arrowprops=dict(arrowstyle="->", color="#e76f51", lw=1.5))
    ax.text(0.004, 0.06, "lift Δz = 0.5 m", color="#e76f51", fontsize=9)
    ax.annotate("g (aperture)", xy=(upper_tip[0] - 0.02, upper_tip[1]), xytext=(-0.115, 0.075), fontsize=8,
                arrowprops=dict(arrowstyle="-", lw=0.6))
    ax.annotate("compliant finger\nslides under edge", xy=(tip[0] - 0.03, tip[1] + 0.01),
                xytext=(-0.12, -0.035), fontsize=8, arrowprops=dict(arrowstyle="-", lw=0.6))
    ax.annotate("h clearance, d insertion", xy=(0.006, 0.0), xytext=(0.03, -0.03), fontsize=8,
                arrowprops=dict(arrowstyle="-", lw=0.6))
    ax.set_xlim(-0.13, 0.12)
    ax.set_ylim(-0.045, 0.09)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title("(a) Task parameters in the approach plane")

    # (b) radial scoop feasibility
    ax = fig.add_subplot(gs[0, 1])
    cmap = matplotlib.colors.ListedColormap(["#bbbbbb"] + COLORS)
    dx = xs[1] - xs[0]
    da = np.rad2deg(attacks[1] - attacks[0])
    ax.imshow(radial, origin="lower", cmap=cmap, vmin=-1.5, vmax=3.5, aspect="auto",
              extent=[xs[0] - dx / 2, xs[-1] + dx / 2, -da / 2, np.rad2deg(attacks[-1]) + da / 2],
              interpolation="nearest")
    ax.axvspan(0.25, 0.35, color="k", alpha=0.08)
    ax.axvline(0.25, color="k", lw=1.2, ls="--")
    ax.text(0.252, 57, "near edge\nx = 0.25", fontsize=8, va="top")
    ax.set_xlabel("fingertip x on table (m), approach along +x")
    ax.set_ylabel("attack angle α (deg)")
    ax.set_title("(b) Scoop pose feasibility (IK + validity)")
    handles = [Rectangle((0, 0), 1, 1, fc=c) for c in ["#bbbbbb"] + COLORS]
    ax.legend(handles, ["IK failed"] + INVALID_NAMES, fontsize=7, loc="upper right", framealpha=0.9)

    # (c) perimeter: smallest feasible attack angle for an edge-normal approach
    ax = fig.add_subplot(gs[1, 0])
    c, h = PAPER_CENTER, PAPER_HALF
    ax.add_patch(Rectangle((c[0] - h, c[1] - h), 2 * h, 2 * h, fc="#f5ecd7", ec="k"))
    norm = plt.Normalize(10, 60)
    for (x, y), yaw, best in perim:
        u = 0.018 * np.array([np.cos(yaw), np.sin(yaw)])
        col = "#bbbbbb" if best is None else plt.cm.plasma_r(norm(best))
        ax.annotate("", xy=(x, y), xytext=(x - u[0], y - u[1]),
                    arrowprops=dict(arrowstyle="->", color=col, lw=1.8))
    ax.plot(0.0, 0.0, "k^", ms=8)
    ax.text(0.01, 0.005, "base", fontsize=8)
    ax.set_xlim(-0.02, 0.4)
    ax.set_ylim(-0.12, 0.12)
    ax.set_aspect("equal")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.set_title("(c) Edge-normal approaches, roll 90° (grey = none ≤ 60°)")
    sm = plt.cm.ScalarMappable(cmap="plasma_r", norm=norm)
    fig.colorbar(sm, ax=ax, fraction=0.05, label="smallest valid α (deg)")

    # (d) roll of the opening axis vs attack angle at the near edge
    ax = fig.add_subplot(gs[1, 1])
    dr = np.rad2deg(rolls[1] - rolls[0])
    ax.imshow(roll_map, origin="lower", cmap=cmap, vmin=-1.5, vmax=3.5, aspect="auto",
              extent=[np.rad2deg(rolls[0]) - dr / 2, np.rad2deg(rolls[-1]) + dr / 2,
                      -da / 2, np.rad2deg(attacks[-1]) + da / 2], interpolation="nearest")
    ax.set_xlabel("roll φ of finger-opening axis (deg; 90 = vertical, compliant finger down)")
    ax.set_ylabel("attack angle α (deg)")
    ax.set_title("(d) Roll vs attack at the near edge (x = 0.25, y = 0)")
    fig.tight_layout()
    fig.savefig(OUT / "task_space.png", dpi=150)
    plt.close(fig)


def render_poses(arm, rng):
    """Render the scene at the scoop pose (near edge, α = 35°) and at the lift pose
    (gripper level: pitched-down lift poses at z = 0.5 m are out of reach)."""
    p, R = scoop_target((0.25, 0.0), 0.0, np.deg2rad(35))
    q_scoop, _ = solve_valid(arm, p, R, rng, starts=30)
    R_lift = scoop_rotation(0.0, 0.0)
    q_lift = None
    for k in range(30):
        q, ok = arm.ik(p + np.array([0, 0, LIFT_HEIGHT]), R_lift,
                       q_scoop if k == 0 else rng.uniform(arm.lo, arm.hi))
        if ok and arm.classify(q) == 0:
            q_lift = q
            break
    renderer = mujoco.Renderer(arm.m, 480, 640)
    cam = mujoco.MjvCamera()
    cam.lookat[:] = [0.2, 0.0, 0.28]
    cam.distance, cam.azimuth, cam.elevation = 1.5, 120, -12
    imgs = []
    for q in [q_scoop, q_lift]:
        if q is None:
            continue
        arm.set_q(q)
        mujoco.mj_forward(arm.m, arm.d)
        renderer.update_scene(arm.d, cam)
        imgs.append(renderer.render())
    renderer.close()
    fig, axes = plt.subplots(1, len(imgs), figsize=(6 * len(imgs), 4.6))
    for ax, img, t in zip(np.atleast_1d(axes), imgs, ["scoop pose (edge x=0.25, α=35°)",
                                                      "lift pose (+0.5 m, α=0°)"]):
        ax.imshow(img)
        ax.set_title(t)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(OUT / "scene_poses.png", dpi=130)
    plt.close(fig)
    return q_scoop, q_lift


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    arm = Arm()
    Q, labels, P, sig = sample_joint_space(arm, 60000, rng)
    counts = fig_joint_space(arm, Q, labels, sig, rng)
    fig_workspace(P, labels)
    xs, attacks, radial, perim, rolls, roll_map = scoop_feasibility(arm, rng)
    fig_task_space(xs, attacks, radial, perim, rolls, roll_map)
    q_scoop, q_lift = render_poses(arm, rng)

    valid = P[labels == 0]
    near_sing = Q[labels == 3]
    summary = {
        "samples": int(len(labels)),
        "fractions": dict(zip(INVALID_NAMES, map(float, counts))),
        "valid_reach_max_m": float(np.linalg.norm(valid[:, :2], axis=1).max()),
        "valid_z_max_m": float(valid[:, 2].max()),
        "near_singular_median_abs_q": np.median(np.abs(near_sing), axis=0).round(3).tolist(),
        "radial_feasible_attack_deg_at_x0.25": np.rad2deg(
            attacks[radial[:, np.argmin(np.abs(xs - 0.25))] == 0]).round(1).tolist(),
        "near_edge_min_attack_deg_by_roll": {
            int(round(np.rad2deg(r))): (float(np.rad2deg(attacks[roll_map[:, j] == 0].min()))
                                        if (roll_map[:, j] == 0).any() else None)
            for j, r in enumerate(rolls)},
        "perimeter_feasible": sum(b is not None for _, _, b in perim),
        "perimeter_total": len(perim),
        "q_scoop": None if q_scoop is None else q_scoop.round(3).tolist(),
        "q_lift": None if q_lift is None else q_lift.round(3).tolist(),
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
