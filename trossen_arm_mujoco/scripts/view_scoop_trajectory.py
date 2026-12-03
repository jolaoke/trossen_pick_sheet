"""Play a planned scoop-and-lift trajectory in the MuJoCo viewer.

Plays docs/figures/traj_<method>.npz (written by scoop_trajectories.py) on the position
actuators in real time, with the paper, and loops.

    .venv/bin/python trossen_arm_mujoco/scripts/view_scoop_trajectory.py                 # joint
    .venv/bin/python trossen_arm_mujoco/scripts/view_scoop_trajectory.py --method rrt
    .venv/bin/python trossen_arm_mujoco/scripts/view_scoop_trajectory.py --method cartesian --speed 0.5
    .venv/bin/python trossen_arm_mujoco/scripts/view_scoop_trajectory.py --grip-open 0.044  # no 30 mm cap

--lean plans a leaned approach on the fly instead (fingertips angled in under the paper,
approaching along the finger axis, test lift to 12 cm with the tilt held):

    .venv/bin/python trossen_arm_mujoco/scripts/view_scoop_trajectory.py --lean 30
    .venv/bin/python trossen_arm_mujoco/scripts/view_scoop_trajectory.py --lean 15 --press-mm 6 --hinge-k 0.3

--friction TABLE PAPER sets the compliant fingertip's friction against the table and the
paper for this run only (the XML is not changed):

    .venv/bin/python trossen_arm_mujoco/scripts/view_scoop_trajectory.py --lean 15 --press-mm 6 --hinge-k 0.3 --friction 0.1 2.0 --timestep 0.001

With the default pyramidal friction cone, the high-friction tip pressed into the paper and table
goes unstable and throws or jitters the sheet. --impratio switches to the elliptic cone, which keeps
it stable even at the model's 2 ms step:

    .venv/bin/python trossen_arm_mujoco/scripts/view_scoop_trajectory.py --lean 15 --press-mm 6 --hinge-k 0.3 --friction 0.1 2.0 --impratio 10

Grasp fixes: --left-friction TABLE PAPER does the same for the left finger, --raise-mm lifts the
gripper slightly before closing, and --slow closes over 2 s, holds 1 s, then peels over 2 s:

    .venv/bin/python trossen_arm_mujoco/scripts/view_scoop_trajectory.py --lean 15 --press-mm 3 --hinge-k 0.3 --friction 0.1 2.0 --left-friction 0.1 2.0 --slow --impratio 10

--fold plans press-fold-slide instead (joint-space approach, then Cartesian straight lines):
press the gripper down until the compliant fingertip folds over against the table, slide it
toward the paper so the folded tip goes under the edge, close, and lift to 12 cm:

    .venv/bin/python trossen_arm_mujoco/scripts/view_scoop_trajectory.py --lean 30 --fold --press-z-mm -2 --slide-mm 25 --hinge-k 0.3 --friction 0.1 2.0 --left-friction 0.1 2.0 --impratio 10
"""

import argparse
import sys
import time
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from scoop_trajectories import DT, cartesian_segment, joint_segment, min_jerk  # noqa: E402
from task_space_analysis import (  # noqa: E402
    ARM_DOF, GRIP_OPEN, OUT, PAPER_CENTER, RIGHT_EDGE_Y, SCENE, Arm, scoop_target, solve_valid,
)

PHASES = ["approach", "descend", "close", "lift", "hold"]

parser = argparse.ArgumentParser()
parser.add_argument("--method", choices=["joint", "cartesian", "rrt"], default="joint")
parser.add_argument("--speed", type=float, default=1.0, help="playback speed (1 = real time)")
parser.add_argument("--close-offset-mm", type=float, default=2.0,
                    help="How far past touching the closed command goes (the model allows up to 2 mm); 0 = old behaviour.")
parser.add_argument("--grip-open", type=float, default=None,
                    help="open setpoint per carriage (m); 0.044 is the joint limit, overriding the 30 mm cap")
parser.add_argument("--lean", type=float, default=None,
                    help="plan a leaned approach (deg; + = fingertips in under the paper) instead of a saved plan")
parser.add_argument("--offset-mm", type=float, default=13.0,
                    help="with --lean: gripper centre moved in from the edge (13 = right finger ~2 mm outside)")
parser.add_argument("--press-mm", type=float, default=0.0,
                    help="with --lean: pinch target below the table surface")
parser.add_argument("--hinge-k", type=float, default=None,
                    help="compliant hinge stiffness (N m/rad); the model's is 0.0036")
parser.add_argument("--friction", type=float, nargs=2, metavar=("TABLE", "PAPER"), default=None,
                    help="compliant fingertip sliding friction against the table and the paper (model: 1.0 and 1.0)")
parser.add_argument("--left-friction", type=float, nargs=2, metavar=("TABLE", "PAPER"), default=None,
                    help="left finger sliding friction against the table and the paper (model: 1.0 and 1.0)")
parser.add_argument("--raise-mm", type=float, default=0.0,
                    help="with --lean: raise the gripper this much before closing (with --fold: after the slide, "
                         "lifting the edge caught on the fingertip)")
parser.add_argument("--keep-tip-down", type=float, nargs="?", const=1.0, default=0.0, metavar="FRACTION",
                    help="with --lean: lower the arm while closing so the right fingertip stays on the table "
                         "(a fraction < 1 lowers it only partway, keeping the left finger higher)")
parser.add_argument("--slow", action="store_true",
                    help="with --lean: close over 2 s, hold 1 s squeezed, then peel over 2 s (default 1 / 0.3 / 0.6 s)")
parser.add_argument("--fold", action="store_true",
                    help="with --lean: press the fingertip flat on the table, slide it under the edge, close, lift")
parser.add_argument("--press-z-mm", type=float, default=-2.0,
                    help="with --fold: gripper centre height at the bottom of the press (mm; table at 0)")
parser.add_argument("--slide-mm", type=float, default=25.0,
                    help="with --fold: how far to slide toward the paper after the press")
parser.add_argument("--lean-after", type=float, default=None,
                    help="with --fold: tilt to this lean (deg) while raising the caught edge, before closing")
parser.add_argument("--overlap", type=float, default=0.0,
                    help="with --fold: start lifting this many seconds before the 2 s close ends")
parser.add_argument("--first-cm-s", type=float, default=1.0,
                    help="with --fold --overlap: seconds for the first centimetre of the lift")
parser.add_argument("--timestep", type=float, default=None,
                    help="sim timestep (s); the model's is 0.002")
parser.add_argument("--impratio", type=float, default=None,
                    help="elliptic friction cone with this impratio; 0 = pyramidal cone (scene: elliptic, 10)")
parser.add_argument("--lift-s", type=float, default=1.0,
                    help="with --lean: seconds for the last part of the lift, from the 5 cm peel up to 12 cm")
parser.add_argument("--cg", action=argparse.BooleanOptionalAction, default=None,
                    help="--cg: CG solver, tolerance 1e-6, 400 iterations; --no-cg: Newton (scene: CG)")
parser.add_argument("--no-loop", action="store_true", help="stop at the end instead of restarting")
args = parser.parse_args()



def leaned_plan(lean_deg, offset_mm, press_mm, raise_mm=0.0, t_close=1.0, t_squeeze=0.3, t_peel=0.6,
                keep_tip_down=0.0, t_lift=1.0, grip_open=GRIP_OPEN):
    """Home -> 5 cm back along the finger axis -> pinch, (raise), close, squeeze, 5 cm peel,
    lift to 12 cm. Pointing down with a lean can't reach 0.5 m (task-space analysis), so the
    lift is short. With keep_tip_down (0..1) the arm descends while the gripper closes, cancelling
    that fraction of the right fingertip's rise along the tilted closing direction (1 keeps it on
    the table; the left finger drops by the same amount plus its own descent along the slope)."""
    arm = Arm()
    p, R = scoop_target(PAPER_CENTER[0], lean=np.deg2rad(lean_deg), clearance=-press_mm / 1e3)
    p = p + [0, offset_mm / 1e3, 0]
    q_pin, _ = solve_valid(arm, p, R, np.random.default_rng(0), starts=30)
    if q_pin is None:
        sys.exit(f"No valid pinch pose at lean {lean_deg} deg.")
    p_pre = p - 0.05 * R[:, 0]
    q_pre, _ = arm.ik(p_pre, R, q_pin)
    approach = joint_segment(np.zeros(ARM_DOF), q_pre, 2.5)
    descend = cartesian_segment(arm, q_pre, p_pre, R, p, R, 1.5)
    p_close = p + [0, 0, raise_mm / 1e3]
    if descend is not None and raise_mm:
        up = cartesian_segment(arm, descend[-1], p, R, p_close, R, 0.3)
        descend = None if up is None else np.vstack([descend, up])
    hold = lambda q, T: np.repeat(q[None], int(round(T / DT)), axis=0)  # noqa: E731
    closing = None if descend is None else hold(descend[-1], t_close + t_squeeze)
    if closing is not None and keep_tip_down:
        # The right carriage closes along the gripper's y axis, which the lean tilts upward by
        # sin(lean) per metre; the min-jerk profile matches the gripper's.
        p_down = p_close - [0, 0, keep_tip_down * grip_open * np.sin(np.deg2rad(lean_deg))]
        down = cartesian_segment(arm, descend[-1], p_close, R, p_down, R, t_close)
        closing = None if down is None else np.vstack([down, hold(down[-1], t_squeeze)])
        p_close = p_down
    peel = None if closing is None else cartesian_segment(
        arm, closing[-1], p_close, R, p_close + [0, 0, 0.05], R, t_peel)
    lift = None if peel is None else cartesian_segment(arm, peel[-1], p_close + [0, 0, 0.05], R,
                                                       p + [0, 0, 0.12], R, t_lift)
    if lift is None:
        sys.exit("IK lost the leaned path; try a smaller --lean.")
    segs = [approach, descend, closing, np.vstack([peel, lift]), hold(lift[-1], 1.0)]
    q = np.vstack(segs)
    n_open, n_close = len(approach) + len(descend), int(round(t_close / DT))
    g = np.concatenate([np.full(n_open, GRIP_OPEN), GRIP_OPEN * (1 - min_jerk(n_close)),
                        np.zeros(len(q) - n_open - n_close)])
    return q, g, np.concatenate([np.full(len(s_), i) for i, s_ in enumerate(segs)]), DT




def fold_plan(lean_deg, press_z_mm, slide_mm, raise_mm=0.0, lean_after=None, overlap=0.0, first_cm_s=1.0):
    """Gripper centred on the edge, tilted by lean_deg. Joint-space approach to 6 cm up, then
    Cartesian moves: down to 1.5 cm, slowly down to press_z_mm so the table folds the compliant
    tip over, slide toward the paper (+y) at that height, optionally raise by raise_mm while
    tilting to lean_after (standing the caught edge up between the fingers), close, peel 5 cm
    and lift to 12 cm. With overlap > 0 the arm starts rising that many seconds before the
    gripper finishes closing, taking first_cm_s for the first centimetre, so the left finger
    leaves the table gradually while the gripper is still squeezing."""
    arm = Arm()
    R = scoop_target(PAPER_CENTER[0], lean=np.deg2rad(lean_deg))[1]
    base = np.array([PAPER_CENTER[0], RIGHT_EDGE_Y, 0.0])
    at = lambda z, dy=0.0: base + [0, dy, z]  # noqa: E731
    p_slide = at(press_z_mm / 1e3, slide_mm / 1e3)
    q_pre, _ = solve_valid(arm, at(0.06), R, np.random.default_rng(0), starts=30)
    if q_pre is None:
        sys.exit(f"No valid pose above the edge at lean {lean_deg} deg.")
    hold = lambda q, T: np.repeat(q[None], int(round(T / DT)), axis=0)  # noqa: E731
    segs, q = [joint_segment(np.zeros(ARM_DOF), q_pre, 2.5)], q_pre
    R_after = R if lean_after is None else scoop_target(PAPER_CENTER[0], lean=np.deg2rad(lean_after))[1]
    moves = [(at(0.06), R, at(0.015), R, 1.0), (at(0.015), R, at(press_z_mm / 1e3), R, 1.5),
             (at(press_z_mm / 1e3), R, p_slide, R, 2.0)]
    if raise_mm or lean_after is not None:
        moves.append((p_slide, R, p_slide + [0, 0, raise_mm / 1e3], R_after, 1.5))
        p_slide, R = p_slide + [0, 0, raise_mm / 1e3], R_after
    for pa, Ra, pb, Rb, T in moves:
        seg = cartesian_segment(arm, q, pa, Ra, pb, Rb, T)
        if seg is None:
            sys.exit(f"IK lost the path from {np.round(pa, 3)} to {np.round(pb, 3)}.")
        segs.append(seg)
        q = seg[-1]
    n_open = sum(len(s_) for s_ in segs)
    # Peel 5 cm, then lift to 12 cm above the table (the tilted gripper can't go much higher).
    p_peel = p_slide + [0, 0, 0.05]
    if overlap > 0:
        segs.append(hold(q, 2.0 - overlap))  # gripper still closing when the arm starts up
        first = cartesian_segment(arm, q, p_slide, R, p_slide + [0, 0, 0.01], R, first_cm_s)
        peel = None if first is None else cartesian_segment(
            arm, first[-1], p_slide + [0, 0, 0.01], R, p_peel, R, 1.5)
        peel = None if peel is None else np.vstack([first, peel])
    else:
        segs.append(hold(q, 3.0))  # close over 2 s, then squeeze for 1 s
        peel = cartesian_segment(arm, q, p_slide, R, p_peel, R, 2.0)
    lift = None if peel is None else cartesian_segment(arm, peel[-1], p_peel, R,
                                                       [*p_peel[:2], max(0.12, p_peel[2])], R, 1.0)
    if lift is None:
        sys.exit("IK lost the lift; try a different --lean.")
    segs += [np.vstack([peel, lift]), hold(lift[-1], 1.0)]
    q_ref = np.vstack(segs)
    n_close = int(round(2.0 / DT))
    g = np.concatenate([np.full(n_open, GRIP_OPEN), GRIP_OPEN * (1 - min_jerk(n_close)),
                        np.zeros(len(q_ref) - n_open - n_close)])
    n_hold_end = len(segs[-1])
    phase = np.concatenate([np.full(len(segs[0]), 0), np.full(n_open - len(segs[0]), 1),
                            np.full(n_close, 2), np.full(len(q_ref) - n_open - n_close - n_hold_end, 3),
                            np.full(n_hold_end, 4)])
    return q_ref, g, phase, DT


if args.lean is not None and args.fold:
    q_ref, g_ref, phase, dt = fold_plan(args.lean, args.press_z_mm, args.slide_mm, args.raise_mm, args.lean_after,
                                        args.overlap, args.first_cm_s)
    label = f"fold: lean {args.lean:g} deg, press to z {args.press_z_mm:g} mm, slide {args.slide_mm:g} mm"
    if args.raise_mm or args.lean_after is not None:
        label += f", raise {args.raise_mm:g} mm" + (f" tilting to {args.lean_after:g} deg" if args.lean_after is not None else "")
    PHASES[1] = "press, slide" + (", raise" if args.raise_mm or args.lean_after is not None else "")
    if args.overlap:
        label += f", lift starts {args.overlap:g} s before the close ends (first cm over {args.first_cm_s:g} s)"
elif args.lean is not None:
    timing = dict(t_close=2.0, t_squeeze=1.0, t_peel=2.0) if args.slow else {}
    q_ref, g_ref, phase, dt = leaned_plan(args.lean, args.offset_mm, args.press_mm, args.raise_mm, **timing,
                                          keep_tip_down=args.keep_tip_down, t_lift=args.lift_s,
                                          grip_open=args.grip_open or GRIP_OPEN)
    label = f"lean {args.lean:g} deg, offset {args.offset_mm:g} mm, press {args.press_mm:g} mm"
    label += f", arm lowered {args.keep_tip_down:g} x tip rise while closing" if args.keep_tip_down else ""
    label += (f", raise {args.raise_mm:g} mm" if args.raise_mm else "") + (", slow close/peel" if args.slow else "")
else:
    f = OUT / f"traj_{args.method}.npz"
    if not f.exists():
        sys.exit(f"{f} not found; run scoop_trajectories.py first.")
    traj = np.load(f)
    q_ref, g_ref, phase, dt = traj["q_ref"], traj["g_ref"], traj["phase"], float(traj["dt"])
    label = args.method
t_ref = np.arange(len(q_ref)) * dt



def set_finger_friction(spec, body_name, mu_table, mu_paper):
    """Separate finger-table and finger-paper friction. MuJoCo takes the larger friction of
    two geoms, so the finger's own friction sets finger-paper (the paper's is 0.4), and
    explicit pairs with the tabletop replace the default finger-table contact. With the
    paper's contact priority="1", its own friction wins and finger-paper stays 0.4."""
    body = spec.find_body(body_name)
    g, i = body.first_geom(), 0
    while g is not None:
        if g.contype or g.conaffinity:
            g.name = f"{body_name}_contact_{i}"
            g.friction = [mu_paper, 0.005, 0.0001]
            pair = spec.add_pair()
            pair.geomname1, pair.geomname2 = g.name, "table_top"
            pair.friction = [mu_table, mu_table, 0.005, 0.0001, 0.0001]
            pair.condim = 3
            i += 1
        g = body.next_geom(g)
    ex = spec.add_exclude()
    ex.bodyname1, ex.bodyname2 = body_name, "table"


if args.friction is None and args.left_friction is None:
    model = Arm().m
else:
    spec = mujoco.MjSpec()
    spec.from_file(str(SCENE))
    if args.friction is not None:
        set_finger_friction(spec, "finger_distal_right", *args.friction)
    if args.left_friction is not None:
        set_finger_friction(spec, "carriage_left", *args.left_friction)
        label += f", left finger friction table {args.left_friction[0]:g} / paper {args.left_friction[1]:g}"
    model = spec.compile()
if args.timestep is not None:
    model.opt.timestep = args.timestep
    label += f", dt {args.timestep * 1e3:g} ms"
if args.cg is True:
    model.opt.solver = mujoco.mjtSolver.mjSOL_CG
    model.opt.tolerance, model.opt.iterations = 1e-6, 400
elif args.cg is False:
    model.opt.solver = mujoco.mjtSolver.mjSOL_NEWTON
    model.opt.tolerance, model.opt.iterations = 1e-8, 100
if args.impratio is not None:
    if args.impratio > 0:
        model.opt.cone, model.opt.impratio = mujoco.mjtCone.mjCONE_ELLIPTIC, args.impratio
    else:
        model.opt.cone, model.opt.impratio = mujoco.mjtCone.mjCONE_PYRAMIDAL, 1.0
label += f", {mujoco.mjtSolver(model.opt.solver).name[6:]} solver"
label += (f", elliptic cone impratio {model.opt.impratio:g}" if model.opt.cone == mujoco.mjtCone.mjCONE_ELLIPTIC
          else ", pyramidal cone")
if args.friction is not None:
    label += f", tip friction table {args.friction[0]:g} / paper {args.friction[1]:g}"
if args.hinge_k is not None:
    hinge = next(j for j in range(model.njnt) if model.jnt_qposadr[j] == 7)
    model.jnt_stiffness[hinge] = args.hinge_k
if args.grip_open is not None:
    # The arm path doesn't depend on the opening, so only rescale the gripper reference.
    g_ref = g_ref * args.grip_open / g_ref.max()
    model.actuator_ctrlrange[6, 1] = max(model.actuator_ctrlrange[6, 1], args.grip_open)
# Plans close from open to 0; stretch the ramp so it ends at the negative closed offset instead.
g_top = g_ref.max()
g_ref = g_ref - args.close_offset_mm / 1000 * (1 - g_ref / g_top)
if args.close_offset_mm:
    label += f", closed command -{args.close_offset_mm:g} mm"
data = mujoco.MjData(model)


def reset():
    mujoco.mj_resetData(model, data)
    data.qpos[:ARM_DOF] = q_ref[0]
    data.qpos[6] = data.qpos[8] = g_ref[0]
    data.ctrl[:ARM_DOF], data.ctrl[6] = q_ref[0], g_ref[0]
    mujoco.mj_forward(model, data)


reset()
print(f"Playing {label}: {t_ref[-1]:.1f} s, phases {', '.join(PHASES)}")
with mujoco.viewer.launch_passive(model, data) as viewer:
    # The leaned plan only lifts 12 cm, so frame the edge close up.
    close_up = args.lean is not None
    viewer.cam.lookat[:] = [PAPER_CENTER[0], RIGHT_EDGE_Y, 0.04 if close_up else 0.2]
    viewer.cam.distance = 0.5 if close_up else 1.3
    viewer.cam.azimuth, viewer.cam.elevation = 60, -20
    last_phase = -1
    while viewer.is_running():
        wall0 = time.perf_counter()
        t = data.time
        if t > t_ref[-1]:
            if args.no_loop:
                time.sleep(0.02)
                viewer.sync()
                continue
            reset()
            last_phase = -1
            continue
        data.ctrl[:ARM_DOF] = [np.interp(t, t_ref, q_ref[:, j]) for j in range(ARM_DOF)]
        data.ctrl[6] = np.interp(t, t_ref, g_ref)
        k = min(int(t / dt), len(phase) - 1)
        if phase[k] != last_phase:
            last_phase = phase[k]
            print(f"  t = {t:4.1f} s  {PHASES[last_phase]}")
        mujoco.mj_step(model, data)
        viewer.sync()
        # The flex paper runs slower than real time on most machines; only sleep if ahead.
        ahead = model.opt.timestep / args.speed - (time.perf_counter() - wall0)
        if ahead > 0:
            time.sleep(ahead)
