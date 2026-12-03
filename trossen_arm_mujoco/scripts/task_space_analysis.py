"""Joint-, work- and task-space analysis for the paper scoop-and-lift task.

Samples the WXAI compliant arm in scene_wxai_paper.xml, labels every configuration
as valid / self-collision / non-finger table contact / near-singular, solves IK for
side-pinch scoop poses along the paper's right edge and for the lift, and writes the figures used in docs/scoop_task_plan.md.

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


def fig_joint_space(arm, Q, labels, sig, q_ref):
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

    # (b) shoulder-elbow slice through the side-pinch pose: base yaw and wrist held at q_ref
    ax = fig.add_subplot(gs[1])
    n = 120
    q1s = np.linspace(arm.lo[1], arm.hi[1], n)
    q2s = np.linspace(arm.lo[2], arm.hi[2], n)
    grid = np.empty((n, n), dtype=int)
    for a, q1 in enumerate(q1s):
        for b, q2 in enumerate(q2s):
            grid[b, a] = arm.classify(np.array([q_ref[0], q1, q2, *q_ref[3:]]))
    cmap = matplotlib.colors.ListedColormap(COLORS)
    ax.imshow(grid, origin="lower", extent=[q1s[0], q1s[-1], q2s[0], q2s[-1]],
              cmap=cmap, vmin=-0.5, vmax=3.5, aspect="auto", interpolation="nearest")
    ax.set_xlabel("q1 shoulder (rad)")
    ax.set_ylabel("q2 elbow (rad)")
    ax.plot(q_ref[1], q_ref[2], "w*", ms=15, mec="k")
    ax.set_title("(b) Slice q1-q2 through the side-pinch pose\n"
                 f"(q0={q_ref[0]:.2f}, q3={q_ref[3]:.2f}, q4={q_ref[4]:.2f}, q5={q_ref[5]:.2f})", fontsize=10)
    handles = [Rectangle((0, 0), 1, 1, fc=c) for c in COLORS] + [
        plt.Line2D([], [], marker="*", color="w", mec="k", ms=12, ls="")]
    ax.legend(handles, INVALID_NAMES + ["side-pinch pose"], loc="upper right", fontsize=7, framealpha=0.9)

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


def fig_workspace(P, labels, p_pinch):
    valid = P[labels == 0]
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.6), gridspec_kw=dict(width_ratios=[1.1, 1.1, 0.9]))

    # (a) top view
    ax = axes[0]
    draw_table_top(ax)
    h = ax.hexbin(valid[:, 0], valid[:, 1], gridsize=60, extent=(-0.7, 0.8, -0.75, 0.75),
                  mincnt=1, cmap="Blues", alpha=0.85)
    ax.plot(0, 0, "k^", ms=9, label="arm base", zorder=5)
    ax.plot([PAPER_CENTER[0] - PAPER_HALF, PAPER_CENTER[0] + PAPER_HALF], [RIGHT_EDGE_Y] * 2,
            color="#e76f51", lw=3, zorder=6, label="right edge (scooped)")
    ax.plot(*p_pinch[:2], "w*", ms=13, mec="k", zorder=7, label="side-pinch point")
    ax.plot([], [], color="#8d6e63", ls="--", label="table edge")
    ax.set_aspect("equal")
    ax.set_xlim(-0.7, 0.8)
    ax.set_ylim(-0.75, 0.75)
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.set_title("(a) Top view: valid EE positions")
    fig.colorbar(h, ax=ax, fraction=0.04, label="samples")
    ax.legend(loc="lower left", fontsize=8)

    lift_kw = dict(arrowprops=dict(arrowstyle="->", color="#e76f51", lw=1.8))

    # (b) side view through the edge plane
    ax = axes[1]
    sl = valid[np.abs(valid[:, 1] - RIGHT_EDGE_Y) < 0.03]
    h = ax.hexbin(sl[:, 0], sl[:, 2], gridsize=55, extent=(-0.7, 0.8, -0.3, 0.85),
                  mincnt=1, cmap="Blues", alpha=0.85)
    ax.add_patch(Rectangle((-0.06, -0.03), 0.8, 0.03, fc="#d9b38c", ec="#8d6e63"))
    ax.plot([0.25, 0.35], [0.002, 0.002], color="k", lw=3, label="paper (right edge)")
    ax.axhline(LIFT_HEIGHT, color="#e76f51", ls="--", lw=1.2, label="lift target +0.5 m")
    ax.annotate("", xy=(p_pinch[0], p_pinch[2] + LIFT_HEIGHT), xytext=(p_pinch[0], 0.02), **lift_kw)
    ax.plot(p_pinch[0], p_pinch[2], "w*", ms=13, mec="k")
    ax.plot(0, 0.0, "k^", ms=9)
    ax.set_aspect("equal")
    ax.set_xlim(-0.7, 0.8)
    ax.set_ylim(-0.3, 0.85)
    ax.set_xlabel("x (m)")
    ax.set_ylabel("z (m)")
    ax.set_title(f"(b) Side view through the edge plane, |y - ({RIGHT_EDGE_Y:.2f})| < 3 cm")
    fig.colorbar(h, ax=ax, fraction=0.04, label="samples")
    ax.legend(loc="upper left", fontsize=8)

    # (c) cross-section across the edge, looking from the base (robot's right on the right)
    ax = axes[2]
    sl = valid[np.abs(valid[:, 0] - p_pinch[0]) < 0.03]
    h = ax.hexbin(-sl[:, 1], sl[:, 2], gridsize=40, extent=(-0.6, 0.6, -0.05, 0.85),
                  mincnt=1, cmap="Blues", alpha=0.85)
    ax.add_patch(Rectangle((-0.6, -0.03), 1.2, 0.03, fc="#d9b38c", ec="#8d6e63"))
    ax.plot([-PAPER_HALF, PAPER_HALF], [0.002, 0.002], color="k", lw=3)
    ax.axhline(LIFT_HEIGHT, color="#e76f51", ls="--", lw=1.2)
    ax.annotate("", xy=(-p_pinch[1], p_pinch[2] + LIFT_HEIGHT), xytext=(-p_pinch[1], 0.02), **lift_kw)
    ax.plot(-p_pinch[1], p_pinch[2], "w*", ms=13, mec="k")
    ax.set_aspect("equal")
    ax.set_xlim(-0.6, 0.6)
    ax.set_ylim(-0.05, 0.85)
    ax.set_xlabel("-y (m)  (robot's right →)")
    ax.set_ylabel("z (m)")
    ax.set_title(f"(c) Across the edge, |x - {p_pinch[0]:.2f}| < 3 cm")
    fig.colorbar(h, ax=ax, fraction=0.05, label="samples")
    fig.tight_layout()
    fig.savefig(OUT / "workspace.png", dpi=150)
    plt.close(fig)


def scoop_feasibility(arm, rng):
    """Feasibility of the side-pinch pose along the right edge and around vertical,
    and the highest valid lift for each gripper pitch."""
    xs = np.linspace(0.15, 0.45, 13)
    leans = np.deg2rad(np.linspace(-45, 45, 13))
    along = np.full((len(leans), len(xs)), -1)
    for i, b in enumerate(leans):
        for j, x in enumerate(xs):
            _, along[i, j] = solve_valid(arm, *scoop_target(x, lean=b), rng)

    pitches = np.deg2rad(np.linspace(45, 135, 13))
    tilt = np.full((len(leans), len(pitches)), -1)
    for i, b in enumerate(leans):
        for j, a in enumerate(pitches):
            _, tilt[i, j] = solve_valid(arm, *scoop_target(PAPER_CENTER[0], pitch=a, lean=b), rng)

    # Lift: hold the grasp's xy. Map validity over (pitch, height), then check that a
    # schedule rotating from pointing down to level can be followed continuously
    # (each step warm-started from the last, as a tracking controller would).
    p_grasp, _ = scoop_target(PAPER_CENTER[0])
    lift_pitches = np.deg2rad(np.arange(0, 91, 7.5))
    zs = np.arange(0.0, 0.601, 0.05)
    lift_map = np.full((len(zs), len(lift_pitches)), -1)
    for i, z in enumerate(zs):
        for j, a in enumerate(lift_pitches):
            p = np.array([p_grasp[0], p_grasp[1], p_grasp[2] + z])
            _, lift_map[i, j] = solve_valid(arm, p, gripper_rotation(pitch=a), rng, starts=8)

    q, _ = solve_valid(arm, p_grasp, gripper_rotation(), rng, starts=30)
    path = []
    for z in np.linspace(0.0, LIFT_HEIGHT, 51):
        a = np.pi / 2 * (1 - z / LIFT_HEIGHT)  # 90 deg at the grasp -> level at 0.5 m
        q_next, ok = arm.ik(np.array([p_grasp[0], p_grasp[1], p_grasp[2] + z]),
                            gripper_rotation(pitch=a), q)
        if not ok or arm.classify(q_next) != 0:
            break
        q = q_next
        path.append((np.rad2deg(a), z))
    return xs, leans, along, pitches, tilt, lift_pitches, zs, lift_map, path


def fig_task_space(xs, leans, along, pitches, tilt, lift_pitches, zs, lift_map, path):
    fig = plt.figure(figsize=(14, 9.5))
    gs = fig.add_gridspec(2, 2)

    # (a) schematic: cross-section looking from the base along +x, so the robot's right
    # (-y) is on the right of the panel. u = -y.
    ax = fig.add_subplot(gs[0, 0])
    edge = -RIGHT_EDGE_Y
    ax.add_patch(Rectangle((-0.07, -0.012), 0.2, 0.012, fc="#d9b38c", ec="#8d6e63"))
    ax.plot([-0.05, edge], [0.0008, 0.0008], color="k", lw=3)
    ax.text(0.0, 0.004, "paper", ha="center", fontsize=8)
    fw, fh = 0.008, 0.06
    half_gap = 0.015  # 30 mm between the finger inner faces, centred on the edge
    r_u = edge + half_gap + fw / 2
    l_u = edge - half_gap - fw / 2
    ax.add_patch(Rectangle((l_u - fw / 2, 0.0015), fw, fh, fc="#2a9d8f", ec="k"))
    ax.add_patch(Polygon([(r_u - fw / 2, 0.012), (r_u + fw / 2, 0.012), (r_u + fw / 2, 0.0),
                          (r_u - fw / 2 - 0.008, 0.0), (r_u - fw / 2, 0.004)], fc="#264653", ec="k"))
    ax.add_patch(Rectangle((r_u - fw / 2, 0.012), fw, fh - 0.0105, fc="#264653", ec="k"))
    ax.add_patch(Rectangle((l_u - 0.012, 0.0615), r_u - l_u + 0.024, 0.02, fc="#555555", ec="k"))
    ax.text((l_u + r_u) / 2, 0.0715, "gripper", color="w", ha="center", va="center", fontsize=7)
    ax.plot([edge, edge], [0.0, 0.06], "k:", lw=0.8)
    ax.text(edge, 0.048, "centre\non edge", ha="center", fontsize=7, color="0.3",
            bbox=dict(fc="white", ec="none", pad=0.5))
    for x0, dx in [(l_u + 0.006, 0.006), (r_u - 0.006, -0.006)]:
        ax.annotate("", xy=(x0 + dx, 0.03), xytext=(x0, 0.03), arrowprops=dict(arrowstyle="->", lw=1.2))
    ax.annotate("left finger\npins the sheet", xy=(l_u, 0.01), xytext=(l_u - 0.07, 0.03), fontsize=8,
                arrowprops=dict(arrowstyle="-", lw=0.6))
    ax.annotate("compliant right finger on the table,\nslides under the edge as it closes",
                xy=(r_u - 0.008, 0.001), xytext=(0.0, -0.047), fontsize=8,
                arrowprops=dict(arrowstyle="-", lw=0.6))
    ax.annotate("", xy=(l_u + fw / 2, -0.018), xytext=(r_u - fw / 2, -0.018),
                arrowprops=dict(arrowstyle="<->", lw=0.8))
    ax.text(edge, -0.026, "≤ 30 mm open", ha="center", fontsize=8)
    ax.annotate("", xy=(r_u + 0.03, 0.09), xytext=(r_u + 0.03, 0.03),
                arrowprops=dict(arrowstyle="->", color="#e76f51", lw=1.5))
    ax.text(r_u + 0.033, 0.06, "lift\n0.5 m", color="#e76f51", fontsize=9)
    ax.text(edge, -0.0075, "right edge", ha="center", fontsize=7, color="0.3")
    ax.text(-0.068, 0.098, "view from the base (+x into the page)\nβ: lean about the edge, "
            "0 = perpendicular to the table", fontsize=8, va="top", color="0.3")
    ax.set_xlim(-0.07, 0.13)
    ax.set_ylim(-0.05, 0.1)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title("(a) Task parameters: side pinch at the right edge")

    cmap = matplotlib.colors.ListedColormap(["#bbbbbb"] + COLORS)
    handles = [Rectangle((0, 0), 1, 1, fc=c) for c in ["#bbbbbb"] + COLORS]
    labels = ["IK failed"] + INVALID_NAMES
    lb = np.rad2deg(leans)
    db = lb[1] - lb[0]

    # (b) along the edge vs lean
    ax = fig.add_subplot(gs[0, 1])
    dx = xs[1] - xs[0]
    ax.imshow(along, origin="lower", cmap=cmap, vmin=-1.5, vmax=3.5, aspect="auto",
              extent=[xs[0] - dx / 2, xs[-1] + dx / 2, lb[0] - db / 2, lb[-1] + db / 2],
              interpolation="nearest")
    ax.axvspan(PAPER_CENTER[0] - PAPER_HALF, PAPER_CENTER[0] + PAPER_HALF, color="k", alpha=0.08)
    ax.axhline(0, color="k", lw=0.8, ls=":")
    ax.text(0.252, lb[-1], "span of the\nright edge", fontsize=8, va="top")
    ax.set_xlabel("contact point x along the right edge (m)")
    ax.set_ylabel("lean β about the edge (deg; + = fingertips in under the paper)")
    ax.set_title("(b) Side-pinch feasibility along the edge (pitch 90°)")
    ax.legend(handles, labels, fontsize=7, loc="lower right", framealpha=0.9)

    # (c) tolerance around perpendicular at the middle of the edge
    ax = fig.add_subplot(gs[1, 0])
    pa = np.rad2deg(pitches)
    dp = pa[1] - pa[0]
    ax.imshow(tilt, origin="lower", cmap=cmap, vmin=-1.5, vmax=3.5, aspect="auto",
              extent=[pa[0] - dp / 2, pa[-1] + dp / 2, lb[0] - db / 2, lb[-1] + db / 2],
              interpolation="nearest")
    ax.plot(90, 0, "w*", ms=14, mec="k", label="perpendicular to the table")
    ax.set_xlabel("pitch (deg; 90 = pointing straight down, < 90 = fingertips away from base)")
    ax.set_ylabel("lean β (deg)")
    ax.set_title("(c) Tilt tolerance at the middle of the edge (x = 0.30)")
    ax.legend(loc="lower right", fontsize=8)

    # (d) lift: validity over (pitch, height) and the continuous reorienting path
    ax = fig.add_subplot(gs[1, 1])
    lp = np.rad2deg(lift_pitches)
    dl = lp[1] - lp[0]
    dz = zs[1] - zs[0]
    ax.imshow(lift_map, origin="lower", cmap=cmap, vmin=-1.5, vmax=3.5, aspect="auto",
              extent=[lp[0] - dl / 2, lp[-1] + dl / 2, zs[0] - dz / 2, zs[-1] + dz / 2],
              interpolation="nearest")
    ax.axhline(LIFT_HEIGHT, color="#e76f51", ls="--", label="required lift 0.5 m")
    if path:
        pa_, pz_ = np.array(path).T
        done = pz_[-1] >= LIFT_HEIGHT - 1e-9
        ax.plot(pa_, pz_, "w-", lw=2.5)
        ax.plot(pa_, pz_, "k--", lw=1.2,
                label="linear pitch schedule, tracked continuously" + ("" if done else " (fails)"))
    ax.set_xlabel("gripper pitch (deg; 90 = pointing down, 0 = level)")
    ax.set_ylabel("height above the grasp (m)")
    ax.set_title("(d) Lift above the grasp point: pitch vs height")
    ax.legend(fontsize=8, loc="upper right")
    fig.tight_layout()
    fig.savefig(OUT / "task_space.png", dpi=150)
    plt.close(fig)


def render_poses(arm, rng):
    """Render the side pinch at the middle of the right edge (overview and close-up)
    and the lift pose. The gripper is level at the top: pointing down, it can't
    reach 0.5 m above the grasp."""
    p, R = scoop_target(PAPER_CENTER[0])
    q_scoop, _ = solve_valid(arm, p, R, rng, starts=30)
    q_lift, _ = solve_valid(arm, p + np.array([0, 0, LIFT_HEIGHT]), gripper_rotation(pitch=0.0),
                            rng, starts=30, seed=q_scoop)
    renderer = mujoco.Renderer(arm.m, 480, 640)
    views = [
        (q_scoop, [0.22, -0.02, 0.15], 1.1, 120, -20, "scoop pose: side pinch at the right edge"),
        (q_scoop, [0.30, -0.05, 0.03], 0.32, 165, -15, "close-up: compliant finger (left) on the table,\nleft finger (right) on the paper"),
        (q_lift, [0.2, -0.02, 0.3], 1.5, 120, -12, "lift pose (+0.5 m, gripper level)"),
    ]
    imgs, titles = [], []
    for q, lookat, dist, az, el, title in views:
        if q is None:
            continue
        arm.set_q(q)
        mujoco.mj_forward(arm.m, arm.d)
        cam = mujoco.MjvCamera()
        cam.lookat[:] = lookat
        cam.distance, cam.azimuth, cam.elevation = dist, az, el
        renderer.update_scene(arm.d, cam)
        imgs.append(renderer.render())
        titles.append(title)
    renderer.close()
    fig, axes = plt.subplots(1, len(imgs), figsize=(5.5 * len(imgs), 4.4))
    for ax, img, t in zip(np.atleast_1d(axes), imgs, titles):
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
    p_pinch, R_pinch = scoop_target(PAPER_CENTER[0])
    q_pinch, _ = solve_valid(arm, p_pinch, R_pinch, rng, starts=30)
    Q, labels, P, sig = sample_joint_space(arm, 60000, rng)
    counts = fig_joint_space(arm, Q, labels, sig, q_pinch)
    fig_workspace(P, labels, p_pinch)
    xs, leans, along, pitches, tilt, lift_pitches, zs, lift_map, path = scoop_feasibility(arm, rng)
    fig_task_space(xs, leans, along, pitches, tilt, lift_pitches, zs, lift_map, path)
    q_scoop, q_lift = render_poses(arm, rng)

    valid = P[labels == 0]
    near_sing = Q[labels == 3]
    mid = np.argmin(np.abs(pitches - np.pi / 2))
    summary = {
        "samples": int(len(labels)),
        "fractions": dict(zip(INVALID_NAMES, map(float, counts))),
        "valid_reach_max_m": float(np.linalg.norm(valid[:, :2], axis=1).max()),
        "valid_z_max_m": float(valid[:, 2].max()),
        "near_singular_median_abs_q": np.median(np.abs(near_sing), axis=0).round(3).tolist(),
        "edge_x_valid_at_lean0": xs[along[np.argmin(np.abs(leans)), :] == 0].round(3).tolist(),
        "lean_deg_valid_at_x0.30_pitch90": np.rad2deg(leans[tilt[:, mid] == 0]).round(1).tolist(),
        "pitch_deg_valid_at_x0.30_lean0": np.rad2deg(
            pitches[tilt[np.argmin(np.abs(leans)), :] == 0]).round(1).tolist(),
        "lift_max_z_m_by_pitch_deg": {
            f"{np.rad2deg(a):g}": (float(zs[lift_map[:, j] == 0].max())
                                  if (lift_map[:, j] == 0).any() else None)
            for j, a in enumerate(lift_pitches)},
        "lift_path_reached_m": float(path[-1][1]) if path else 0.0,
        "q_scoop": None if q_scoop is None else q_scoop.round(3).tolist(),
        "q_lift": None if q_lift is None else q_lift.round(3).tolist(),
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
