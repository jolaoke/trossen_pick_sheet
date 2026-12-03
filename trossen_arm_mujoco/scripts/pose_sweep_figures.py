"""Figures for docs/pose_sweep.md, from the scoop sweep in results/task_sweep/v2 (task_sweep.py
calibrate2 + stage).

Usage:
    MUJOCO_GL=egl .venv/bin/python trossen_arm_mujoco/scripts/pose_sweep_figures.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
import mujoco
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import task_sweep as ts  # noqa: E402
from scoop_trajectories import DT  # noqa: E402

V2 = ts.V2_OUT
FIG = ts.ROOT / "docs" / "figures" / "pose_sweep"
REC = (34, 80, 50, 12)  # opening mm per carriage, approach deg, bend deg, tip mm outside the edge

SURF, INK, INK2, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#a8a7a2", "#e2e1dc"
BLUE, ORANGE, AQUA, GREY = "#2a78d6", "#eb6834", "#1baf7a", "#cfcdc6"
RAMP = LinearSegmentedColormap.from_list("blue", ["#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#104281"])
plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK2, "text.color": INK, "figure.facecolor": SURF, "axes.facecolor": SURF})


def clean(ax, grid="both"):
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    if grid:
        ax.grid(axis=grid, color=GRID, lw=0.6)
        ax.set_axisbelow(True)


def cells(ax):
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)


def fig_results():
    calib = json.loads((V2 / "calibration.json").read_text())
    summ = json.loads((V2 / "summary.json").read_text())
    r1 = {(c["opening"], c["approach"], c["bend"], c["tip_out"]): c for c in summ["rounds"][0]["configs"]}
    r3 = summ["rounds"][2]["configs"]
    O, A, T = ts.OPENINGS_MM, ts.V2_APPROACHES_DEG, ts.V2_TIP_OUT_MM

    fig = plt.figure(figsize=(15, 15))
    gs = fig.add_gridspec(3, 3, height_ratios=[1, 1, 1.35], hspace=0.45, wspace=0.34, top=0.88)
    fig.text(0.06, 0.955, "Pose sweep: which grasps scoop under the sheet and clamp it", fontsize=14, fontweight="bold")
    fig.text(0.06, 0.94, "Success = lifted to 200 mm and held 1 s with >= 0.02 N per finger, AND the compliant fingertip went under "
             "the sheet during the close, AND both fingers\nclamp along the closing direction at the hold. Fingertip-table friction 0.3, "
             "sheet shifted +-10 mm along the edge and turned +-5 deg, aiming error +-2 mm.", fontsize=9.5, color=INK2, va="top")

    # (a) reachability from the calibration
    ax = fig.add_subplot(gs[0, 0])
    for r, a in enumerate(A[::-1]):
        for c, o in enumerate(O):
            ok = [b for b in ts.V2_BENDS_DEG if calib[f"{o},{a},{b}"]["feasible"]]
            if ok:
                ax.add_patch(Rectangle((c + .04, r + .04), .92, .92, facecolor="#cde2fb", edgecolor=SURF, lw=2))
                ax.text(c + .5, r + .5, "\n".join(f"{b}°" for b in ok), ha="center", va="center", fontsize=7.5, color=INK)
            else:
                reasons = {calib[f"{o},{a},{b}"]["reason"].split()[0] for b in ts.V2_BENDS_DEG}
                ax.add_patch(Rectangle((c + .04, r + .04), .92, .92, facecolor=SURF, edgecolor=GRID, hatch="////", lw=.6))
                if "left" in reasons and len(reasons) == 2:
                    ax.text(c + .5, r + .5, "L", ha="center", va="center", fontsize=7, color=INK2)
    ax.set_xlim(0, len(O)); ax.set_ylim(0, len(A)); ax.set_aspect("equal")
    ax.set_xticks(np.arange(len(O)) + .5); ax.set_xticklabels(O); ax.set_yticks(np.arange(len(A)) + .5)
    ax.set_yticklabels(A[::-1]); cells(ax)
    ax.set_xlabel("opening per carriage (mm)"); ax.set_ylabel("approach angle (deg)")
    ax.set_title("(a) Reachable fingertip bends", loc="left", fontsize=10)
    ax.text(0, -0.32, "Blue: bends reachable with the rigid finger on\nthe paper and no other part pushing > 2 N.\n"
            "Hatched: none. L = the tip runs out of bend\nbefore the rigid finger reaches the paper.", transform=ax.transAxes, fontsize=7.5, color=INK2, va="top")

    # (b) round funnel
    ax = fig.add_subplot(gs[0, 1])
    rounds = summ["rounds"]
    names = [f"round {R['round']}\n{R['episodes']} episodes" for R in rounds]
    n_cfg = [len(R["configs"]) for R in rounds]
    n_pass = [sum(c["success"] >= k for c in R["configs"]) if k else sum(c["success"] == c["n"] for c in R["configs"])
              for R, (_, k, _) in zip(rounds, ts.V2_ROUNDS)]
    y = np.arange(len(rounds))[::-1]
    ax.barh(y, n_cfg, color=GREY, height=0.55, label="configurations run")
    ax.barh(y, n_pass, color=BLUE, height=0.55, label="passed (>= 2/5, >= 5/10) / 50 of 50")
    for yi, a_, b_ in zip(y, n_cfg, n_pass):
        ax.text(a_ + 1.5, yi, f"{b_} of {a_}", va="center", fontsize=9)
    ax.set_yticks(y); ax.set_yticklabels(names); ax.set_xlim(0, max(n_cfg) * 1.2); ax.set_xlabel("configurations")
    ax.legend(frameon=False, fontsize=8, loc="center right"); clean(ax, "x")
    ax.set_title("(b) Staged elimination", loc="left", fontsize=10)

    # (c) round-1 successes by setting
    ax = fig.add_subplot(gs[0, 2])
    groups = [("bend", ts.V2_BENDS_DEG[:3], "bend {}°"), ("approach", A[1:], "approach {}°"), ("tip_out", T, "tip {} mm out")]
    labels, rates, cols = [], [], []
    for key, vals, fmt in groups:
        for v in vals:
            rows = [c for c in r1.values() if c[key] == v]
            if not rows:
                continue
            labels.append(fmt.format(v)); rates.append(sum(c["success"] for c in rows) / sum(c["n"] for c in rows))
            cols.append({"bend": BLUE, "approach": AQUA, "tip_out": ORANGE}[key])
    y = np.arange(len(labels))[::-1]
    ax.barh(y, rates, color=cols, height=0.6)
    for yi, rt in zip(y, rates):
        ax.text(rt + 0.01, yi, f"{100 * rt:.0f} %", va="center", fontsize=8)
    ax.set_yticks(y); ax.set_yticklabels(labels, fontsize=8); ax.set_xlim(0, 1); ax.set_xlabel("round-1 success rate")
    clean(ax, "x")
    ax.set_title("(c) Round 1: success by setting\n(all reachable configurations)", loc="left", fontsize=10)

    # (d-f) round-1 grids per approach: opening x tip distance
    for i, a in enumerate([75, 80, 85]):
        ax = fig.add_subplot(gs[1, i])
        rows_o = [o for o in O if any((o, a, b, t) in r1 for b in ts.V2_BENDS_DEG for t in T)]
        for r, o in enumerate(rows_o[::-1]):
            bend = next(b for b in ts.V2_BENDS_DEG if (o, a, b, T[0]) in r1)
            for c, t in enumerate(T):
                cc = r1[(o, a, bend, t)]
                col = RAMP(0.15 + 0.85 * cc["rate"]) if cc["success"] else "#f1f0ec"
                ax.add_patch(Rectangle((c + .04, r + .04), .92, .92, facecolor=col, edgecolor=SURF, lw=2))
                ax.text(c + .5, r + .5, f"{cc['success']}/5", ha="center", va="center", fontsize=8,
                        color="white" if cc["rate"] > 0.5 else INK2)
                if (o, a, bend, t) == REC:
                    ax.add_patch(Rectangle((c, r), 1, 1, fill=False, edgecolor=ORANGE, lw=2.5))
        ax.set_xlim(0, len(T)); ax.set_ylim(0, max(1, len(rows_o))); ax.set_aspect("equal")
        ax.set_xticks(np.arange(len(T)) + .5); ax.set_xticklabels(T); ax.set_yticks(np.arange(len(rows_o)) + .5)
        ax.set_yticklabels([f"{o} mm, bend {next(b for b in ts.V2_BENDS_DEG if (o, a, b, T[0]) in r1)}°" for o in rows_o[::-1]], fontsize=8)
        cells(ax); ax.set_xlabel("compliant tip starts this far outside the edge (mm)")
        ax.set_title(f"({'def'[i]}) Round 1 at {a}° approach" + ("\n(orange outline = recommended)" if a == REC[1] else ""),
                     loc="left", fontsize=10)

    # (g) round-3 finalists
    ax = fig.add_subplot(gs[2, :2])
    fin = sorted(r3, key=lambda c: (c["rate"], c["grip_median"] or 0))
    y = np.arange(len(fin))
    for yi, c in zip(y, fin):
        rec = (c["opening"], c["approach"], c["bend"], c["tip_out"]) == REC
        col = ORANGE if rec else (BLUE if c["approach"] == 80 else AQUA)
        ax.plot([c["ci95"][0], c["ci95"][1]], [yi, yi], color=MUTED, lw=1.2)
        ax.plot([c["rate"]], [yi], "o", color=col, ms=7, markeredgecolor=SURF, markeredgewidth=1.5)
        ax.text(1.015, yi, f"{c['success']}/50, grip {c['grip_median']:.3f} N", va="center", fontsize=7.5,
                color=INK if rec else INK2, fontweight="bold" if rec else None)
    ax.set_yticks(y)
    ax.set_yticklabels([f"{c['opening']} mm · {c['approach']}° · bend {c['bend']}° · tip {c['tip_out']} mm out" for c in fin], fontsize=7.5)
    ax.set_xlim(0.4, 1.13); ax.set_xticks([0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    ax.set_xlabel("round-3 success rate (dot) with 95 % interval (line)")
    ax.plot([], [], "o", color=BLUE, label="80° approach"); ax.plot([], [], "o", color=AQUA, label="75° approach")
    ax.plot([], [], "o", color=ORANGE, label="recommended")
    ax.legend(frameon=False, fontsize=8, loc="upper left"); clean(ax, "x")
    ax.set_title("(g) Round 3: the 28 finalists, 50 new placements each", loc="left", fontsize=10)

    # (h) outcomes per round
    ax = fig.add_subplot(gs[2, 2])
    kinds = [("success", BLUE), ("lifted, not clamped", AQUA), ("lifted, not scooped and not clamped", GREY), ("dropped", ORANGE)]
    bottom = np.zeros(len(rounds))
    for k, col in kinds:
        vals = np.array([sum(c["outcomes"].get(k, 0) for c in R["configs"]) / sum(c["n"] for c in R["configs"]) for R in rounds])
        ax.bar(np.arange(len(rounds)), vals, bottom=bottom, color=col, edgecolor=SURF, lw=2, width=0.6,
               label={"lifted, not scooped and not clamped": "lifted, neither scooped nor clamped"}.get(k, k))
        bottom += vals
    ax.set_xticks(np.arange(len(rounds))); ax.set_xticklabels([f"round {R['round']}" for R in rounds])
    ax.set_ylabel("share of episodes"); ax.set_ylim(0, 1)
    ax.legend(frameon=False, fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2); clean(ax, "y")
    ax.set_title("(h) Episode outcomes by round", loc="left", fontsize=10)

    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / "pose_sweep_results.png", dpi=110, bbox_inches="tight", facecolor=SURF)


def run_traced(sim, opening, approach, press, edge, tip_out=None, offset=None, frames=None):
    e = edge if offset is None else edge + [0, offset / 1e3, 0]
    (q_ref, g_ref, phase), _ = ts.plan(sim, opening, approach, press, e, 0.0, tip_out_mm=tip_out)
    m, d = sim.m, sim.d
    m.actuator_ctrlrange[6, 1] = max(sim.ctrl_max0, opening / 1e3)
    d.qpos[:6] = q_ref[0]; d.qpos[6] = d.qpos[8] = g_ref[0]; d.ctrl[:6] = q_ref[0]; d.ctrl[6] = g_ref[0]
    mujoco.mj_forward(m, d)
    t_ref = np.arange(len(q_ref)) * DT
    t_close, t_lift = np.argmax(phase == 2) * DT, np.argmax(phase == 3) * DT
    shots = {} if frames is None else {"press": t_close + 0.02, "scoop": t_close + 0.9, "clamp": t_lift - 0.02,
                                        "lifted": t_ref[-1] - 0.05}
    out, trace = {}, []
    if frames is not None:
        m.vis.global_.offwidth, m.vis.global_.offheight = 900, 700
        rend, cam = mujoco.Renderer(m, 560, 640), mujoco.MjvCamera()
    jl = m.joint("left_carriage_joint").id
    while d.time < t_ref[-1]:
        t = d.time
        d.ctrl[:6] = [np.interp(t, t_ref, q_ref[:, j]) for j in range(6)]
        d.ctrl[6] = np.interp(t, t_ref, g_ref)
        mujoco.mj_step(m, d)
        if int(round(d.time / m.opt.timestep)) % 25 == 0:
            parts, _ = sim.contact_detail()
            ax = d.xmat[m.jnt_bodyid[jl]].reshape(3, 3) @ m.jnt_axis[jl]
            ft = parts["tip"][0]
            fl, fr = parts["L"][0], parts["tip"][0] + parts["prox"][0]
            trace.append([d.time, ft, parts["tip"][1][2] / ft if ft > 1e-6 else 0.0, fl, fr,
                          (parts["L"][1] @ ax) / fl if fl > 1e-6 else 0.0,
                          ((parts["tip"][1] + parts["prox"][1]) @ ax) / fr if fr > 1e-6 else 0.0])
        for k, tt in shots.items():
            if k not in out and d.time >= tt:
                ee = d.site_xpos[sim.arm.site].copy()
                if k == "lifted":
                    cam.lookat[:] = [ee[0], ee[1], ee[2] - 0.04]; cam.distance, cam.azimuth, cam.elevation = 0.42, 200, -12
                else:
                    cam.lookat[:] = [edge[0], edge[1] - 0.005, 0.012]; cam.distance, cam.azimuth, cam.elevation = 0.16, 180, -6
                rend.update_scene(d, cam)
                rend.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = False
                out[k] = rend.render().copy()
    return np.array(trace), out, (t_close, t_lift, t_ref[-1] - ts.T_HOLD)


def fig_recommended():
    ts._init_worker(ts.V2_TIP_TABLE_MU)
    sim = ts.SIM
    calib = json.loads((V2 / "calibration.json").read_text())
    mujoco.mj_resetData(sim.m, sim.d)
    edge = sim.place_paper(0.0, 0.0)
    rec, shots, marks = run_traced(sim, REC[0], REC[1], calib[f"{REC[0]},{REC[1]},{REC[2]}"]["press_mm"], edge,
                                   tip_out=REC[3], frames=True)
    old_calib = json.loads((ts.OUT / "calibration.json").read_text())
    mujoco.mj_resetData(sim.m, sim.d)
    edge = sim.place_paper(0.0, 0.0)
    old, _, _ = run_traced(sim, 36, 85, old_calib["36,85,50"]["press_mm"], edge, offset=0.0)

    fig = plt.figure(figsize=(15, 10))
    gs = fig.add_gridspec(2, 4, height_ratios=[1, 0.95], hspace=0.35, wspace=0.28, top=0.9)
    fig.text(0.06, 0.955, "Recommended grasp: 34 mm per carriage, 80° approach, 50° fingertip bend, tip 12 mm outside the edge",
             fontsize=13.5, fontweight="bold")
    fig.text(0.06, 0.937, "Compliant fingertip pressed 11.0 mm below the table; gripper closed to -2 mm while the arm lowers by "
             "half the tip's rise; lifted to 200 mm and held 1 s.", fontsize=9.5, color=INK2, va="top")
    caps = [("1  Press", "Fingertip pressed onto the table 12 mm\noutside the edge, bent 49°; rigid finger\non the sheet"),
            ("2  Scoop", "0.9 s into the close: the bent tip has\nslid under the edge and lifts it"),
            ("3  Clamp", "End of the close: the sheet stands between\nthe finger faces, pressed from both sides"),
            ("4  Lift and hold", "At 200 mm: the whole sheet is held,\n0.10-0.14 N per finger")]
    for i, k in enumerate(["press", "scoop", "clamp", "lifted"]):
        ax = fig.add_subplot(gs[0, i]); ax.imshow(shots[k]); ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_title(caps[i][0], loc="left", fontsize=11, fontweight="bold")
        ax.text(0, -0.03, caps[i][1], transform=ax.transAxes, va="top", fontsize=8.5, color=INK2)

    t_close, t_lift, t_hold = marks
    panels = [("Paper on the compliant tip (N)\n+ above the tip (scooping), - below it",
               lambda tr: -tr[:, 1] * np.sign(tr[:, 2]) * (np.abs(tr[:, 2]) > 0.3), "N", (-0.12, 0.12)),
              ("Grip on the weaker\nfinger (N)", lambda tr: np.minimum(tr[:, 3], tr[:, 4]), "N", (0, 0.16)),
              ("Clamp direction at the rigid finger\n(1 = force along the closing axis)", lambda tr: tr[:, 5], "", (-1.05, 1.05))]
    for i, (title, f, unit, lim) in enumerate(panels):
        ax = fig.add_subplot(gs[1, i if i < 2 else 2:4] if i == 2 else gs[1, i])
        for tr, col, lab in [(rec, ORANGE, "recommended (scoops and clamps)"), (old, MUTED, "85° on the edge (sheet trapped)")]:
            ax.plot(tr[:, 0], f(tr), color=col, lw=1.8 if col == ORANGE else 1.4, label=lab)
        for x0, lb in [(t_close, "close"), (t_lift, "lift"), (t_hold, "hold")]:
            ax.axvline(x0, color=MUTED, lw=0.8); ax.text(x0 + 0.15, lim[1] * 0.95, lb, fontsize=7.5, color=INK2, va="top")
        if i == 0:
            ax.set_xlim(t_close - 0.3, t_lift + 1.5); ax.axhline(0, color=INK2, lw=0.6)
        if i == 1:
            ax.axhline(ts.GRIP_MIN_N, color=INK2, lw=1, ls=":"); ax.text(0.3, ts.GRIP_MIN_N + 0.004, "success threshold", fontsize=7.5, color=INK2)
        if i == 2:
            ax.axhline(ts.CLAMP_ALONG, color=INK2, lw=1, ls=":"); ax.set_xlim(t_close, None)
            ax.legend(frameon=False, fontsize=8, loc="lower right")
        ax.set_ylim(*lim); ax.set_xlabel("time (s)"); ax.set_ylabel(unit); clean(ax)
        ax.set_title(title, loc="left", fontsize=10)
    fig.savefig(FIG / "pose_sweep_recommended.png", dpi=110, bbox_inches="tight", facecolor=SURF)


if __name__ == "__main__":
    fig_results()
    fig_recommended()
    print(f"-> {FIG}")
