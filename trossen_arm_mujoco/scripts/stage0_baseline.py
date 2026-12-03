"""Stage 0: run the scripted baseline (I0 with C0: the task's reference trajectory as joint
setpoints) through ScoopEnv and report success, safety and the tracking-error force estimate.

Usage:
    .venv/bin/python trossen_arm_mujoco/scripts/stage0_baseline.py --episodes 100
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from trossen_arm_mujoco.scoop_env import ScoopEnv, git_sha  # noqa: E402

OUT = ROOT / "results" / "stage0"
ENV = None


def _init():
    global ENV
    ENV = ScoopEnv()


def run_episode(seed, env=None):
    env = env or ENV
    env.reset(seed=seed)
    while True:
        _, _, term, trunc, info = env.step(env.reference_action())
        if term or trunc:
            break
    return dict(seed=seed, placement=info["placement"], success=info["success"], checks=info["checks"],
                metrics=info["metrics"])


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--episodes", type=int, default=100)
    ap.add_argument("--seed0", type=int, default=7000)
    ap.add_argument("--workers", type=int, default=30)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with mp.Pool(min(args.workers, args.episodes), _init) as pool:
        rows = pool.map(run_episode, range(args.seed0, args.seed0 + args.episodes), chunksize=1)
    wall = time.time() - t0

    # One recorded episode for the force-estimate trace.
    env = ScoopEnv(record=True)
    run_episode(args.seed0, env)
    trace = np.array(env.trace)

    k = sum(r["success"] for r in rows)
    m = [r["metrics"] for r in rows]
    fe = [x["force_estimate"] for x in m if x["force_estimate"]]
    agg = dict(
        success=k, episodes=len(rows),
        checks={c: sum(r["checks"][c] for r in rows) for c in ["lifted", "scooped", "clamped"]},
        hold_grip_weaker_n=dict(median=float(np.median([min(x["hold_min_grip_n"]) for x in m])),
                                min=float(np.min([min(x["hold_min_grip_n"]) for x in m]))),
        peak_tip_table_n=dict(median=float(np.median([x["peak_tip_table_n"] for x in m])),
                              max=float(np.max([x["peak_tip_table_n"] for x in m]))),
        episodes_with_nonfinger_table_contact=sum(x["nonfinger_table_s"] > 0 for x in m),
        episodes_with_self_collision=sum(x["self_collision_s"] > 0 for x in m),
        min_sigma_m=float(np.min([x["min_sigma_m"] for x in m])),
        near_joint_limit_s=dict(median=float(np.median([x["near_joint_limit_s"] for x in m])),
                                max=float(np.max([x["near_joint_limit_s"] for x in m]))),
        saturated_s_max=float(np.max([x["saturated_s"] for x in m])),
        peak_action_rate_rad_s=float(np.max([x["peak_action_rate_rad_s"] for x in m])),
        force_estimate=dict(z_rmse_n=float(np.median([f["z_rmse_n"] for f in fe])),
                            z_corr=float(np.median([f["z_corr"] for f in fe if f["z_corr"] is not None])),
                            xyz_rmse_n=float(np.median([f["xyz_rmse_n"] for f in fe])),
                            true_z_peak_n=float(np.median([f["true_z_peak_n"] for f in fe]))),
        unstable=sum(x["unstable"] for x in m), wall_s=round(wall))
    out = dict(git=git_sha(), seeds=[args.seed0, args.seed0 + args.episodes - 1], aggregate=agg, episodes=rows)
    (OUT / "baseline_summary.json").write_text(json.dumps(out, indent=1, default=float))
    np.save(OUT / "force_trace.npy", trace)
    plot_force(trace, agg["force_estimate"])
    print(json.dumps(agg, indent=1, default=float))
    print(f"-> {OUT}")


def plot_force(trace, fa, path=ROOT / "docs" / "figures" / "stage0" / "force_estimate.png"):
    """Estimated vs true contact force on the gripper over one episode, and the vertical scatter."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    surf, ink2, muted, grid, blue, orange = "#fcfcfb", "#52514e", "#a8a7a2", "#e2e1dc", "#2a78d6", "#eb6834"
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": muted, "axes.labelcolor": ink2, "xtick.color": ink2,
                         "ytick.color": ink2, "figure.facecolor": surf, "axes.facecolor": surf})
    t, ph, ft, fe = trace[:, 0], trace[:, 1], trace[:, 2:5], trace[:, 5:8]
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.3), gridspec_kw=dict(width_ratios=[1.6, 1.6, 1], wspace=0.3))
    bounds = [(t[np.argmax(ph >= k)], name) for k, name in [(1, "descend"), (2, "close"), (3, "lift"), (4, "hold")]]
    for ax, (i, name) in zip(axs[:2], [(2, "vertical (z)"), (1, "across the edge (y, closing direction)")]):
        ax.plot(t, ft[:, i], color=blue, lw=1.6, label="true contact force on the gripper (sim only)")
        ax.plot(t, fe[:, i], color=orange, lw=1.1, label="estimated from the tracking error")
        top = max(ft[:, i].max(), fe[:, i].max()) * 1.08
        for b, lb in bounds:
            ax.axvline(b, color=muted, lw=0.8)
            ax.text(b + 0.1, top, lb, fontsize=7.5, color=ink2, va="top")
        ax.set_xlim(2.5, t[-1]); ax.set_xlabel("time (s)"); ax.set_ylabel("N")
        ax.set_title(f"Force on the gripper, {name}", loc="left", fontsize=10)
        ax.grid(color=grid, lw=0.6); ax.set_axisbelow(True)
        for sp in ["top", "right"]:
            ax.spines[sp].set_visible(False)
    axs[0].legend(frameon=False, fontsize=8, loc="center right")
    ax = axs[2]
    sel = (np.abs(ft[:, 2]) > 0.05) | (np.abs(fe[:, 2]) > 0.05)
    ax.plot(ft[sel, 2], fe[sel, 2], ".", ms=3, color=blue, alpha=0.5)
    lim = [min(ft[sel, 2].min(), fe[sel, 2].min()) - 0.5, max(ft[sel, 2].max(), fe[sel, 2].max()) + 0.5]
    ax.plot(lim, lim, color=ink2, lw=1, ls=":"); ax.set_xlim(lim); ax.set_ylim(lim); ax.set_aspect("equal")
    ax.set_title(f"Vertical, estimate vs true\n(100 episodes: median RMS error {fa['z_rmse_n']:.2f} N, r = {fa['z_corr']:.2f})",
                 loc="left", fontsize=10)
    ax.set_xlabel("true (N)"); ax.set_ylabel("estimated (N)"); ax.grid(color=grid, lw=0.6)
    for sp in ["top", "right"]:
        ax.spines[sp].set_visible(False)
    fig.suptitle("Stage 0: tracking-error force estimate during the scripted baseline", x=0.06, ha="left",
                 fontsize=12, fontweight="bold", y=1.02)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=110, bbox_inches="tight", facecolor=surf)


if __name__ == "__main__":
    main()
