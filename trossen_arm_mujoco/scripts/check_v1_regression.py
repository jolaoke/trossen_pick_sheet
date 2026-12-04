"""v1 regression check after the v2 changes (docs/stage2_v2.md, Before launching).

Re-runs a sample of stored v1 episodes with the current code and compares them with the stored rows:
- Stage 1 controllers on the tracking-error signal (results/stage1/combined_realistic.jsonl);
- Stage 1 controllers on the effort signal (results/stage1_effort_retune/combined_realistic.jsonl);
- Stage 2 v1 policies (results/stage2/<run>/eval_best_combined_realistic.jsonl).
Run it without SCOOP_PROTOCOL set (v1 is the default):

    .venv/bin/python trossen_arm_mujoco/scripts/check_v1_regression.py [--n 4]
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
assert os.environ.get("SCOOP_PROTOCOL", "v1") == "v1", "run without SCOOP_PROTOCOL=v2"


def _controller_episode(job):
    from trossen_arm_mujoco.scoop_env import ScoopEnv
    from trossen_arm_mujoco.src.scoop_controllers import make_controller

    env = ScoopEnv(force_signal=job["signal"])
    env.reset(seed=job["seed"], options=dict(perturb=job["perturb"]))
    ctrl = make_controller(job["ctrl"], **job["gains"])
    ctrl.reset(env)
    while True:
        _, _, term, trunc, info = env.step(ctrl.act(env))
        if term or trunc:
            break
    return bool(info["success"]), info["metrics"]["peak_tip_table_n"]


def _policy_episode(job):
    from trossen_arm_mujoco.scripts import stage2 as s2

    params, stats = s2.policy_of(job["run"], "best")
    r = s2._episode(dict(combo=job["run"][0], seed=job["seed"], perturb=job["perturb"], params=params, stats=stats))
    return bool(r["success"]), r["ret"]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--n", type=int, default=4, help="episodes per controller or run")
    p.add_argument("--workers", type=int, default=12)
    args = p.parse_args()

    ctrl_jobs = []
    for path, signal in (("results/stage1/combined_realistic.jsonl", "error"),
                         ("results/stage1_effort_retune/combined_realistic.jsonl", "effort")):
        rows = [json.loads(x) for x in (ROOT / path).read_text().splitlines()]
        for c in sorted({r["ctrl"] for r in rows}):
            for r in [r for r in rows if r["ctrl"] == c and "metrics" in r][:args.n]:
                ctrl_jobs.append((dict(signal=signal, seed=r["seed"], perturb=r["perturb"], ctrl=c, gains=r["gains"]),
                                  (r["success"], r["metrics"]["peak_tip_table_n"]), f"{path} {c}"))
    pol_jobs = []
    for run in ("A1", "B1", "C1", "D1", "E1"):
        path = ROOT / "results/stage2" / run / "eval_best_combined_realistic.jsonl"
        if not path.exists():
            continue
        for r in [json.loads(x) for x in path.read_text().splitlines()][:args.n]:
            pol_jobs.append((dict(run=run, seed=r["seed"], perturb=r["perturb"]), (r["success"], r["ret"]),
                             f"stage2 {run}"))

    ok = True
    with mp.get_context("forkserver").Pool(args.workers) as pool:
        for jobs, fn in ((ctrl_jobs, _controller_episode), (pol_jobs, _policy_episode)):
            got = pool.map(fn, [j for j, _, _ in jobs])
            by = {}
            for (_, want, label), g in zip(jobs, got):
                same = g[0] == want[0] and abs(g[1] - want[1]) < 1e-9
                by.setdefault(label, []).append(same)
            for label, same in by.items():
                ok &= all(same)
                print(f"{label}: {sum(same)}/{len(same)} identical", flush=True)
    print("v1 REPRODUCED" if ok else "v1 CHANGED", flush=True)


if __name__ == "__main__":
    main()
