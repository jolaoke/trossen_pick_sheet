"""Stage 1: controller-only test of C0-C4 on the scoop task under perturbation (docs/stage1.md).

Subcommands (all write under results/stage1/; per-episode rows go to .jsonl, which is gitignored,
and runs resume from them):
    check     nominal: C0 over 100 episodes, C1-C4 at their default or tuned gains over 20
    tune      staged gain search (5 -> 10 -> 50 episodes, new placements each round) under the
              combined moderate perturbation set; C1 first, C2-C4 use C1's tuned k and lam
    oat       one perturbation at a time over 5-7 levels, every controller on the same 20 seeds
    combined  all perturbations drawn together, 200 episodes per controller (realistic and moderate)
    c3fn9     supplementary: C3 with its tuning runner-up (F_n* 9 N, from the close) on the realistic
              seeds, against C4 on fresh seeds, and one at a time on the four separating factors
    trace     force and fingertip-bend traces of every controller at table offsets -3, 0, +3 mm
    report    summaries and figures (docs/figures/stage1/)

Usage:
    .venv/bin/python trossen_arm_mujoco/scripts/stage1.py check
    .venv/bin/python trossen_arm_mujoco/scripts/stage1.py tune --ctrl C1
    .venv/bin/python trossen_arm_mujoco/scripts/stage1.py tune --ctrl C2 C3 C4
    .venv/bin/python trossen_arm_mujoco/scripts/stage1.py oat [--only table_dz hinge_scale]
    .venv/bin/python trossen_arm_mujoco/scripts/stage1.py combined
    .venv/bin/python trossen_arm_mujoco/scripts/stage1.py report
"""

from __future__ import annotations

import argparse
import itertools
import json
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from trossen_arm_mujoco.scoop_env import ScoopEnv, git_sha  # noqa: E402
from trossen_arm_mujoco.src.scoop_controllers import make_controller  # noqa: E402

# SCOOP_FORCE_SIGNAL=effort reruns with actuator_force as the force signal, into its own folders,
# keeping the controllers' gains tuned on the tracking-error signal
SIGNAL = os.environ.get("SCOOP_FORCE_SIGNAL", "error")
SUFFIX = "" if SIGNAL == "error" else f"_{SIGNAL}"
OUT = ROOT / "results" / f"stage1{SUFFIX}"
FIG = ROOT / "docs" / "figures" / f"stage1{SUFFIX}"
TUNED = ROOT / "results" / "stage1" / "tuned_gains.json"
CTRLS = ["C0", "C1", "C2", "C3", "C4"]
WORKERS = 24
GRIP_MIN = 0.02

# One-at-a-time sweeps: key, label, levels (env units), display scale and unit, nominal level.
# The levels extend past the agreed ranges (AGREED, display units) to find where each controller
# breaks: within the agreed ranges almost nothing fails on its own.
OAT = [
    ("table_dz", "1 Table height offset", [-6e-3, -5e-3, -4e-3, -3e-3, -2e-3, -1e-3, 0, 2e-3, 4e-3, 6e-3], 1e3, "mm", 0),
    ("hinge_scale", "3 Fingertip hinge stiffness", [1.0, 1.5, 2.0, 3.0, 4.0], 1, "x nominal", 1.0),
    ("aim", "2 Aiming error across the edge",
     [-14e-3, -8e-3, -4e-3, 0, 4e-3, 8e-3, 11e-3, 14e-3, 17e-3], 1e3, "mm, + = outward", 0),
    ("kp_scale", "6 Servo kp (estimator assumes nominal)", [0.4, 0.55, 0.7, 0.85, 1.0, 1.15, 1.3, 1.6], 1,
     "x nominal", 1.0),
    ("mu_tip_table", "4a Friction fingertip-table", [0.1, 0.2, 0.3, 0.4, 0.6, 0.8, 1.0], 1, "", 0.3),
    ("mu_paper_table", "4b Friction paper-table", [0.1, 0.2, 0.4, 0.6, 0.8], 1, "", 0.4),
    ("mu_tip_paper", "4c Friction finger-paper", [0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6], 1, "", 0.4),
    ("young", "5 Sheet Young's modulus", [1e9, 2e9, 4e9, 6e9, 8e9], 1e-9, "GPa", 4e9),
    ("frictionloss", "7 Joint friction loss", [0.05, 0.1, 0.2, 0.4], 1, "N m", 0.1),
    ("q_noise", "8a Joint position noise", [0, 5e-4, 1e-3, 2e-3, 4e-3], 1e3, "mrad", 0),
    ("latency", "8b Actuation latency", [0, 1, 2, 3, 5, 8], 20, "ms", 0),
    ("closed_m", "9 Gripper closed command", [-0.5e-3, -1e-3, -2e-3, -3e-3, -4e-3], 1e3, "mm", -2e-3),
    ("nudge_mm", "10a Sheet nudged during the close", [0, 4, 8, 15, 30], 1, "mm free slide", 0),
    ("push_n", "10b Push on the arm during the lift", [0, 2, 5, 10, 20, 40], 1, "N for 0.3 s", 0),
]
AGREED = dict(table_dz=(-3, 3), hinge_scale=(1, 2), aim=(-8, 8), kp_scale=(0.7, 1.3), mu_tip_table=(0.2, 0.6),
              mu_paper_table=(0.2, 0.6), mu_tip_paper=(0.2, 0.6), young=(2, 6), frictionloss=(0.05, 0.2),
              q_noise=(0, 0.5), latency=(20, 60), closed_m=(-3, -1), nudge_mm=(0, 8), push_n=(2, 5))

# Combined sets: uniform ranges (lo, hi); latency is an integer drawn from lo..hi.
MODERATE = dict(table_dz=(-1.5e-3, 1.5e-3), aim=(-3e-3, 3e-3), hinge_scale=(1.0, 1.5), mu_tip_table=(0.25, 0.45),
                mu_paper_table=(0.3, 0.5), mu_tip_paper=(0.3, 0.5), young=(3e9, 5e9), kp_scale=(0.85, 1.15),
                frictionloss=(0.07, 0.15), q_noise=(2.5e-4, 2.5e-4), latency=(0, 1), closed_m=(-2.5e-3, -1.5e-3),
                nudge_mm=(0, 2), push_n=(0, 3))
REALISTIC = dict(table_dz=(-3e-3, 3e-3), aim=(-5e-3, 5e-3), hinge_scale=(1.0, 2.0), mu_tip_table=(0.2, 0.6),
                 mu_paper_table=(0.2, 0.6), mu_tip_paper=(0.2, 0.6), young=(2e9, 6e9), kp_scale=(0.7, 1.3),
                 frictionloss=(0.05, 0.2), q_noise=(5e-4, 5e-4), latency=(1, 3), closed_m=(-3e-3, -1e-3),
                 nudge_mm=(0, 4), push_n=(2, 5))
SETS = dict(moderate=MODERATE, realistic=REALISTIC)

GRIDS = {
    "C1": dict(k=[0.5, 0.75, 1.0, 1.25, 1.5, 2.0], lam=[0.003, 0.01, 0.03, 0.06]),
    "C2": dict(stiff=[500.0, 2000.0, 8000.0], axes=["z", "xyz"], db=[0.5, 1.5], wn=[6.0, 15.0]),
    "C3": dict(f_n=[3.0, 4.5, 6.0, 7.5, 9.0], damping=[100.0, 300.0, 1000.0], start=["descend", "close"]),
    "C4": dict(f_n=[2.0, 4.0, 6.0, 8.0], press_frac=[0.0, 0.5, 1.0], ki=[0.0, 2.0]),
}
SEEDS = dict(check=7000, tune=100_000, oat=200_000, combined=300_000)
ROUNDS = [(5, 10), (10, 3), (50, 1)]  # (episodes per setting, settings kept for the next round)

ENV = None


def sample_perturb(seed, ranges):
    rng = np.random.default_rng([seed, 2])
    p = {}
    for k, (lo, hi) in ranges.items():
        p[k] = int(rng.integers(lo, hi + 1)) if k == "latency" else float(rng.uniform(lo, hi))
    return p


def _init():
    global ENV
    ENV = ScoopEnv()


def run_episode(job):
    env = ENV
    try:
        env.reset(seed=job["seed"], options=dict(perturb=job["perturb"]))
        ctrl = make_controller(job["ctrl"], **job["gains"])
        ctrl.reset(env)
        while True:
            _, _, term, trunc, info = env.step(ctrl.act(env))
            if term or trunc:
                break
    except Exception as e:  # noqa: BLE001  (a failed plan or IK counts as a failure, logged)
        return {**job, "success": False, "error": repr(e)}
    m = info["metrics"]
    keep = ["hold_min_grip_n", "under_s", "along", "unstable", "nonfinger_table_s", "self_collision_s",
            "peak_tip_table_n", "min_sigma_m", "near_joint_limit_s", "saturated_s", "peak_action_rate_rad_s"]
    return {**job, "success": info["success"], "checks": info["checks"], "metrics": {k: m[k] for k in keep}}


def job_key(j):
    return json.dumps([j.get("tag"), j["ctrl"], j["gains"], j["seed"], j["perturb"]], sort_keys=True)


def run_jobs(jobs, path, workers=WORKERS):
    """Run jobs not already in `path` (jsonl), append their rows, return all rows for `jobs`."""
    done = {}
    if path.exists():
        for line in path.read_text().splitlines():
            r = json.loads(line)
            done[job_key(r)] = r
    todo = [j for j in jobs if job_key(j) not in done]
    if todo:
        t0 = time.time()
        print(f"{path.name}: {len(todo)} episodes ({len(jobs) - len(todo)} cached)", flush=True)
        with mp.Pool(min(workers, len(todo)), _init) as pool, path.open("a") as f:
            for i, r in enumerate(pool.imap_unordered(run_episode, todo, chunksize=1)):
                f.write(json.dumps(r, default=float) + "\n")
                f.flush()
                done[job_key(r)] = r
                if (i + 1) % 200 == 0:
                    print(f"  {i + 1}/{len(todo)}  {time.time() - t0:.0f}s", flush=True)
        print(f"  done in {time.time() - t0:.0f}s", flush=True)
    return [done[job_key(j)] for j in jobs]


def grip(r):
    return min(r["metrics"]["hold_min_grip_n"]) if "metrics" in r else 0.0


def score(rows):
    """Success rate, then mean grip on the weaker finger, then lower peak fingertip-table force."""
    s = np.mean([r["success"] for r in rows])
    g = np.mean([min(grip(r), 1.0) for r in rows])
    f = np.mean([r["metrics"]["peak_tip_table_n"] if "metrics" in r else 50.0 for r in rows])
    return (s, g, -f)


def load_tuned():
    path = TUNED
    tuned = json.loads(path.read_text()) if path.exists() else {}
    return {c: tuned.get(c, {}).get("gains", {}) for c in CTRLS}


# ---------------------------------------------------------------------------------- commands

def cmd_check(args):
    tuned = load_tuned()
    jobs = [dict(tag="check", ctrl="C0", gains={}, seed=SEEDS["check"] + i, perturb={}) for i in range(100)]
    for c in CTRLS[1:]:
        jobs += [dict(tag="check", ctrl=c, gains=tuned[c], seed=SEEDS["check"] + i, perturb={}) for i in range(20)]
    # The paper-table friction hook at its nominal value (table priority switched on) must not change the outcome.
    jobs += [dict(tag="check", ctrl="C0", gains={}, seed=SEEDS["check"] + i, perturb=dict(mu_paper_table=0.4))
             for i in range(20)]
    rows = run_jobs(jobs, OUT / "check.jsonl")
    out = {}
    for c in CTRLS + ["C0 mu_paper_table=0.4"]:
        sel = [r for r in rows if (r["ctrl"] == c and not r["perturb"]) or
               (c.startswith("C0 mu") and r["perturb"])]
        out[c] = dict(success=int(sum(r["success"] for r in sel)), episodes=len(sel),
                      gains=sel[0]["gains"], grip_weaker_median_n=float(np.median([grip(r) for r in sel])))
        print(c, out[c])
    (OUT / "check_summary.json").write_text(json.dumps(dict(git=git_sha(), results=out), indent=1))


def cmd_tune(args):
    tuned_path = OUT / "tuned_gains.json"
    for c in args.ctrl:
        tuned = load_tuned()
        base = {k: tuned["C1"][k] for k in ("k", "lam") if k in tuned["C1"]} if c in ("C2", "C3") else {}
        if c == "C4" and "lam" in tuned["C1"]:
            base = dict(lam=tuned["C1"]["lam"])
        grid = GRIDS[c]
        settings = [{**base, **dict(zip(grid, v))} for v in itertools.product(*grid.values())]
        history = {json.dumps(s, sort_keys=True): [] for s in settings}
        seed = SEEDS["tune"] + 10_000 * CTRLS.index(c)
        rounds = []
        alive = settings
        for n_ep, keep in ROUNDS:
            seeds = list(range(seed, seed + n_ep))
            seed += n_ep
            jobs = [dict(tag=f"tune-{c}", ctrl=c, gains=s, seed=sd, perturb=sample_perturb(sd, MODERATE))
                    for s in alive for sd in seeds]
            rows = run_jobs(jobs, OUT / f"tune_{c}.jsonl")
            for r in rows:
                history[json.dumps(r["gains"], sort_keys=True)].append(r)
            ranked = sorted(alive, key=lambda s: score(history[json.dumps(s, sort_keys=True)]), reverse=True)
            rounds.append([dict(gains=s, episodes=len(history[json.dumps(s, sort_keys=True)]),
                                success=float(score(history[json.dumps(s, sort_keys=True)])[0]),
                                grip_n=float(score(history[json.dumps(s, sort_keys=True)])[1]),
                                peak_tip_table_n=float(-score(history[json.dumps(s, sort_keys=True)])[2]))
                           for s in ranked])
            print(f"{c} round {len(rounds)} ({n_ep} ep): " + "; ".join(
                f"{x['gains']} {x['success']:.2f}" for x in rounds[-1][:keep]), flush=True)
            alive = ranked[:keep]
        best = rounds[-1][0]
        tuned = json.loads(tuned_path.read_text()) if tuned_path.exists() else {}
        tuned[c] = dict(gains=alive[0], success=best["success"], episodes=best["episodes"],
                        grip_n=best["grip_n"], rounds=rounds, git=git_sha())
        tuned_path.write_text(json.dumps(tuned, indent=1))
        print(f"{c} tuned: {alive[0]}  success {best['success']:.2f} over {best['episodes']}", flush=True)


def oat_jobs(only=None, n=20):
    tuned = load_tuned()
    jobs = []
    for key, _, levels, *_ in OAT:
        if only and key not in only:
            continue
        for lv in levels:
            for c in CTRLS:
                jobs += [dict(tag=f"oat-{key}", ctrl=c, gains=tuned[c], seed=SEEDS["oat"] + i, perturb={key: lv})
                         for i in range(n)]
    return jobs


def cmd_oat(args):
    run_jobs(oat_jobs(args.only), OUT / "oat.jsonl")


def trace_episode(job):
    """One episode with the true vertical force on the gripper, the hinge angle and the ee height
    every control step."""
    env = ENV
    env.reset(seed=job["seed"], options=dict(perturb=job["perturb"]))
    ctrl = make_controller(job["ctrl"], **job["gains"])
    ctrl.reset(env)
    rows = []
    while True:
        _, _, term, trunc, info = env.step(ctrl.act(env))
        rows.append([env.data.time, env.phase_at(env.data.time), env.true_gripper_force()[2], env.sense()[2][2],
                     float(np.degrees(env.data.qpos[env.sim.hinge])), float(env.data.site_xpos[env.site][2])])
        if term or trunc:
            break
    return dict(job=job, success=info["success"], trace=rows)


def cmd_trace(args):
    tuned = load_tuned()
    jobs = [dict(ctrl=c, gains=tuned[c], seed=SEEDS["oat"], perturb=dict(table_dz=dz))
            for dz in (-3e-3, 0.0, 3e-3) for c in CTRLS]
    with mp.Pool(len(jobs), _init) as pool:
        res = pool.map(trace_episode, jobs)
    (OUT / "traces.json").write_text(json.dumps(res, default=float))
    plot_traces(res)


def plot_traces(res):
    plt = _style()
    dzs = sorted({r["job"]["perturb"]["table_dz"] for r in res})
    fig, axs = plt.subplots(2, len(dzs), figsize=(5.0 * len(dzs), 6.0), sharex=True, sharey="row", squeeze=False)
    for j, dz in enumerate(dzs):
        for r in res:
            if r["job"]["perturb"]["table_dz"] != dz:
                continue
            tr = np.array(r["trace"])
            c = r["job"]["ctrl"]
            lab = NAMES[c] + ("" if r["success"] else " (failed)")
            axs[0, j].plot(tr[:, 0], tr[:, 2], color=COLORS[c], lw=1.2, label=lab)
            axs[1, j].plot(tr[:, 0], tr[:, 4], color=COLORS[c], lw=1.2, label=lab)
        tr = np.array(res[0]["trace"])
        for ax in axs[:, j]:
            for k in (1, 2, 3):
                ax.axvline(tr[np.argmax(tr[:, 1] >= k), 0], color=STYLE["muted"], lw=0.8)
            ax.set_xlim(3.0, 10.5)
            _clean(ax)
        axs[0, j].set_title(f"table {dz * 1e3:+.0f} mm", loc="left", fontsize=10)
        axs[0, j].legend(frameon=False, fontsize=7.5, loc="upper left")
        axs[1, j].set_xlabel("time (s)   (lines: descend | close | lift)")
    axs[0, 0].set_ylabel("true vertical force on the gripper (N)")
    axs[1, 0].set_ylabel("fingertip bend (deg)")
    fig.suptitle("Pressing force and fingertip bend through the descent and close, seed 200000", x=0.02, ha="left",
                 fontsize=11.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIG / "traces_table_height.png", dpi=110, bbox_inches="tight", facecolor=STYLE["surf"])
    plt.close(fig)


def cmd_c3fn9(args):
    tuned = json.loads(TUNED.read_text())
    alt = tuned["C3"]["rounds"][2][1]["gains"]  # round-3 runner-up: F_n* 9 N from the close
    s0, s1 = SEEDS["combined"], SEEDS["combined"] + 20_000
    same = run_jobs([dict(tag="combined-realistic-alt", ctrl="C3", gains=alt, seed=s0 + i,
                          perturb=sample_perturb(s0 + i, REALISTIC)) for i in range(200)],
                    OUT / "combined_realistic_C3alt.jsonl")
    fresh = run_jobs([dict(tag="confirm-realistic", ctrl=c, gains=g, seed=s1 + i, perturb=sample_perturb(s1 + i, REALISTIC))
                      for c, g in (("C3", alt), ("C4", tuned["C4"]["gains"])) for i in range(200)],
                     OUT / "confirm_realistic.jsonl")
    keys = ("table_dz", "kp_scale", "mu_tip_paper", "aim")
    oat = run_jobs([dict(tag=f"oat-{k}", ctrl="C3", gains=alt, seed=SEEDS["oat"] + i, perturb={k: lv})
                    for k, _, levels, *_ in OAT if k in keys for lv in levels for i in range(20)],
                   OUT / "oat_C3alt.jsonl")

    def res(rows):
        k = int(sum(r["success"] for r in rows))
        return dict(success=k, episodes=len(rows), ci95=wilson(k, len(rows)), **safety(rows))
    out = dict(git=git_sha(), gains=alt, note="C3's tuning round-3 runner-up. Chosen after seeing the realistic "
               "combined seeds, so confirmed against C4 on fresh seeds.", realistic_same_seeds=res(same),
               realistic_fresh_seeds={"C3_fn9": res([r for r in fresh if r["ctrl"] == "C3"]),
                                      "C4": res([r for r in fresh if r["ctrl"] == "C4"])}, oat={})
    for key, _, levels, sc, _, nom in OAT:
        sel = [r for r in oat if key in r["perturb"]]
        if sel:
            rates = [float(np.mean([r["success"] for r in sel if r["perturb"][key] == lv])) for lv in levels]
            out["oat"][key] = dict(levels=[lv * sc for lv in levels], success=rates,
                                   tolerance=tolerance([lv * sc for lv in levels], rates, nom * sc))
    (OUT / "supplementary_C3_fn9.json").write_text(json.dumps(out, indent=1, default=float))
    print(json.dumps({k: (v["success"] if "success" in v else {c: x["success"] for c, x in v.items()})
                      for k, v in out.items() if k.startswith("realistic")}))


def cmd_combined(args):
    tuned = load_tuned()
    for name in args.sets:
        seed0 = SEEDS["combined"] + (0 if name == "realistic" else 10_000)
        jobs = [dict(tag=f"combined-{name}", ctrl=c, gains=tuned[c], seed=seed0 + i,
                     perturb=sample_perturb(seed0 + i, SETS[name])) for c in CTRLS for i in range(args.episodes)]
        run_jobs(jobs, OUT / f"combined_{name}.jsonl")


# ---------------------------------------------------------------------------------- report

def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return (float(c - h), float(c + h))


def safety(rows):
    ok = [r for r in rows if "metrics" in r]
    m = [r["metrics"] for r in ok]
    gr = [grip(r) for r in ok if r["success"]]
    return dict(
        grip_margin_median_n=float(np.median(gr) - GRIP_MIN) if gr else None,
        grip_margin_p10_n=float(np.percentile(gr, 10) - GRIP_MIN) if gr else None,
        peak_tip_table_median_n=float(np.median([x["peak_tip_table_n"] for x in m])) if m else None,
        peak_tip_table_max_n=float(np.max([x["peak_tip_table_n"] for x in m])) if m else None,
        nonfinger_table_episodes=int(sum(x["nonfinger_table_s"] > 0 for x in m)),
        self_collision_episodes=int(sum(x["self_collision_s"] > 0 for x in m)),
        saturated_episodes=int(sum(x["saturated_s"] > 0 for x in m)),
        unstable_episodes=int(sum(x["unstable"] for x in m)),
        errors=len(rows) - len(ok),
        min_sigma_m=float(np.min([x["min_sigma_m"] for x in m])) if m else None,
        peak_action_rate_rad_s=float(np.max([x["peak_action_rate_rad_s"] for x in m])) if m else None)


def tolerance(levels, rates, nominal, thr=0.9):
    """Largest distance from nominal on each side such that every level up to it succeeds >= thr."""
    out = {}
    near = lambda i: abs(levels[i] - nominal)  # noqa: E731  (walk outward from nominal)
    for side, sel in (("low", sorted([i for i in range(len(levels)) if levels[i] <= nominal], key=near)),
                      ("high", sorted([i for i in range(len(levels)) if levels[i] >= nominal], key=near))):
        best = None
        for i in sel:
            if rates[i] < thr:
                break
            best = levels[i]
        out[side] = best
    return out


def cmd_report(args):
    FIG.mkdir(parents=True, exist_ok=True)
    summary = dict(git=git_sha())
    path = OUT / "oat.jsonl"
    if path.exists():
        rows = [json.loads(x) for x in path.read_text().splitlines()]
        by = {}
        for r in rows:
            (key, lv), = r["perturb"].items()
            by.setdefault((key, r["ctrl"], lv), []).append(r)
        oat = {}
        for key, label, levels, scale, unit, nom in OAT:
            if not any((key, c, levels[0]) in by for c in CTRLS):
                continue
            oat[key] = dict(label=label, unit=unit, levels=[lv * scale for lv in levels], controllers={})
            for c in CTRLS:
                cells = [by.get((key, c, lv), []) for lv in levels]
                if not all(cells):
                    continue
                rates = [float(np.mean([r["success"] for r in cell])) for cell in cells]
                tol = tolerance([lv * scale for lv in levels], rates, nom * scale)
                oat[key]["controllers"][c] = dict(
                    success=rates, n=[len(cell) for cell in cells], tolerance=tol,
                    grip_margin_median_n=[safety(cell)["grip_margin_median_n"] for cell in cells],
                    peak_tip_table_median_n=[safety(cell)["peak_tip_table_median_n"] for cell in cells],
                    safety=safety([r for cell in cells for r in cell]))
        summary["oat"] = oat
        plot_oat(oat)
    for name in SETS:
        path = OUT / f"combined_{name}.jsonl"
        if not path.exists():
            continue
        rows = [json.loads(x) for x in path.read_text().splitlines()]
        res = {}
        for c in CTRLS:
            sel = [r for r in rows if r["ctrl"] == c]
            if not sel:
                continue
            k = int(sum(r["success"] for r in sel))
            res[c] = dict(success=k, episodes=len(sel), rate=k / len(sel), ci95=wilson(k, len(sel)),
                          checks={ch: int(sum(r.get("checks", {}).get(ch, False) for r in sel))
                                  for ch in ("lifted", "scooped", "clamped")},
                          gains=sel[0]["gains"], **safety(sel))
        summary[f"combined_{name}"] = res
        failures_by_factor(rows, name, summary)
    plot_combined(summary)
    tuned_path = TUNED
    if tuned_path.exists():
        summary["tuned"] = {c: {k: v for k, v in t.items() if k != "rounds"}
                            for c, t in json.loads(tuned_path.read_text()).items()}
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1, default=float))
    print(json.dumps({k: v for k, v in summary.items() if k.startswith("combined") or k == "tuned"}, indent=1,
                     default=float))
    if "oat" in summary:
        for key, o in summary["oat"].items():
            print(o["label"], {c: (v["tolerance"], [round(x, 2) for x in v["success"]])
                               for c, v in o["controllers"].items()})


def failures_by_factor(rows, name, summary):
    """For the combined set: success rate in the lower and upper half of each factor's range,
    pooled over controllers, to show which factors drive the failures."""
    ranges = SETS[name]
    out = {}
    for k, (lo, hi) in ranges.items():
        if lo == hi:
            continue
        mid = 0.5 * (lo + hi)
        if k in ("table_dz", "aim"):
            a = [r["success"] for r in rows if abs(r["perturb"][k]) <= 0.5 * hi]
            b = [r["success"] for r in rows if abs(r["perturb"][k]) > 0.5 * hi]
            lab = ("|x| small", "|x| large")
        else:
            a = [r["success"] for r in rows if r["perturb"][k] <= mid]
            b = [r["success"] for r in rows if r["perturb"][k] > mid]
            lab = ("low half", "high half")
        out[k] = {lab[0]: float(np.mean(a)) if a else None, lab[1]: float(np.mean(b)) if b else None}
    summary[f"combined_{name}_by_factor"] = out


STYLE = dict(surf="#fcfcfb", ink="#1f1e1c", ink2="#52514e", muted="#a8a7a2", grid="#e2e1dc")
COLORS = {"C0": "#52514e", "C1": "#2a78d6", "C2": "#1b9e77", "C3": "#eb6834", "C4": "#8e5bc9"}
NAMES = {"C0": "C0 joint setpoints", "C1": "C1 Cartesian IK", "C2": "C2 admittance", "C3": "C3 hybrid force",
         "C4": "C4 setpoint offset"}


def _style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    s = STYLE
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": s["muted"], "axes.labelcolor": s["ink2"],
                         "xtick.color": s["ink2"], "ytick.color": s["ink2"], "figure.facecolor": s["surf"],
                         "axes.facecolor": s["surf"]})
    return plt


def _clean(ax):
    ax.grid(color=STYLE["grid"], lw=0.6)
    ax.set_axisbelow(True)
    for sp in ["top", "right"]:
        ax.spines[sp].set_visible(False)


def plot_oat(oat):
    plt = _style()
    keys = list(oat)
    nc = 4
    nr = int(np.ceil(len(keys) / nc))
    fig, axs = plt.subplots(nr, nc, figsize=(4.1 * nc, 3.0 * nr), squeeze=False)
    for ax, key in zip(axs.flat, keys):
        o = oat[key]
        x = o["levels"]
        for j, (c, v) in enumerate(o["controllers"].items()):
            off = (j - 2) * 0.006 * (max(x) - min(x))  # small horizontal offset so overlapping lines show
            ax.plot(np.array(x) + off, np.array(v["success"]) * 100, "-o", ms=3.5, lw=1.5, color=COLORS[c],
                    label=NAMES[c])
        ax.axhline(90, color=STYLE["muted"], lw=0.8, ls="--")
        lo, hi = AGREED[key]
        ax.axvspan(lo, hi, color=STYLE["grid"], alpha=0.45, lw=0)
        ax.set_title(o["label"], loc="left", fontsize=9.5, color=STYLE["ink"])
        ax.set_xlabel(o["unit"])
        ax.set_ylim(-5, 105)
        ax.set_xticks(x)
        ax.set_xticklabels([f"{v:g}" for v in x], fontsize=8)
        _clean(ax)
    for ax in axs.flat[len(keys):]:
        ax.axis("off")
    for ax in axs[:, 0]:
        ax.set_ylabel("success (%)")
    h, lab = axs.flat[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper center", ncol=5, frameon=False, bbox_to_anchor=(0.5, 1.0))
    fig.suptitle("Stage 1: success rate under one perturbation at a time (20 episodes per point, same seeds; "
                 "dashed = 90 %, shaded = agreed range)", x=0.02, ha="left", fontsize=11.5, fontweight="bold", y=1.03)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(FIG / "oat_success.png", dpi=110, bbox_inches="tight", facecolor=STYLE["surf"])
    plt.close(fig)


def plot_combined(summary):
    sets = [s for s in SETS if f"combined_{s}" in summary]
    if not sets:
        return
    plt = _style()
    fig, axs = plt.subplots(1, len(sets), figsize=(5.2 * len(sets), 3.4), squeeze=False)
    for ax, s in zip(axs[0], sets):
        res = summary[f"combined_{s}"]
        cs = list(res)
        rates = [res[c]["rate"] * 100 for c in cs]
        lo = [rates[i] - res[c]["ci95"][0] * 100 for i, c in enumerate(cs)]
        hi = [res[c]["ci95"][1] * 100 - rates[i] for i, c in enumerate(cs)]
        ax.bar(range(len(cs)), rates, color=[COLORS[c] for c in cs], width=0.6)
        ax.errorbar(range(len(cs)), rates, yerr=[lo, hi], fmt="none", ecolor=STYLE["ink"], lw=1, capsize=3)
        for i, r in enumerate(rates):
            ax.text(i, r + hi[i] + 2, f"{r:.0f}%", ha="center", fontsize=8.5, color=STYLE["ink"])
        ax.set_xticks(range(len(cs)))
        ax.set_xticklabels([NAMES[c].replace(" ", "\n", 1) for c in cs], fontsize=8)
        ax.set_ylim(0, 110)
        ax.set_ylabel("success (%)")
        n = res[cs[0]]["episodes"]
        ax.set_title(f"All perturbations together, {s} ranges ({n} episodes, 95 % CI)", loc="left", fontsize=9.5)
        _clean(ax)
    fig.tight_layout()
    fig.savefig(FIG / "combined_success.png", dpi=110, bbox_inches="tight", facecolor=STYLE["surf"])
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("check")
    p = sub.add_parser("tune")
    p.add_argument("--ctrl", nargs="+", default=["C1", "C2", "C3", "C4"])
    p = sub.add_parser("oat")
    p.add_argument("--only", nargs="*")
    p = sub.add_parser("combined")
    p.add_argument("--episodes", type=int, default=200)
    p.add_argument("--sets", nargs="+", default=["realistic", "moderate"])
    sub.add_parser("trace")
    sub.add_parser("c3fn9")
    sub.add_parser("report")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    dict(check=cmd_check, tune=cmd_tune, trace=cmd_trace, c3fn9=cmd_c3fn9, oat=cmd_oat, combined=cmd_combined, report=cmd_report)[args.cmd](args)


if __name__ == "__main__":
    main()
