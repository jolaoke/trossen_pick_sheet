"""Stage 2, REALISTIC protocol (v2): PPO combinations A-E trained and evaluated on REALISTIC v2
(docs/stage2_v2.md).

Same training and evaluation code as stage2.py, with these changes:
- SCOOP_PROTOCOL=v2: combinations A (residual on C0), B (on C4), C (on C3), D (Cartesian through
  C1), E (full setpoints, cloned from C0), every base at its Stage 1 v2 gains
  (results/stage1_v2/tuned_gains.json); training episodes drawn from REALISTIC v2, no curriculum;
- 3 seeds per combination, queue A1..E1, A2..E2, A3..E3; 3M steps with early stopping (never before
  2.5M), and a run still improving at 3M (best validation in its last two) continued to 5M;
- seeds offset by 5,000,000 from v1: training 6,000,000+, E's warm start 6,500,000+, validation
  7,000,000+; E's gate on REALISTIC v2 episodes;
- evaluation on Stage 1 v2's test set (results/stage1_v2/combined_realistic.jsonl, 400 episodes).

Everything goes to results/stage2_v2/. Commands:
    S=trossen_arm_mujoco/scripts/stage2_v2.py
    .venv/bin/python $S check          # determinism, A-E
    .venv/bin/python $S check_zero     # zero residual reproduces the Stage 1 v2 base controllers
    .venv/bin/python $S check_dist     # training draws come from exactly the test distribution
    .venv/bin/python $S bc             # E's warm start and gate
    .venv/bin/python $S train          # the queue, with continuation (resumes)
    .venv/bin/python $S eval           # every finished run on the test set
"""

from __future__ import annotations

import os

os.environ["SCOOP_PROTOCOL"] = "v2"  # read by ppo_env in this process and every worker
os.environ["SCOOP_FORCE_SIGNAL"] = "effort"

import argparse  # noqa: E402
import json  # noqa: E402
import multiprocessing as mp  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402

from trossen_arm_mujoco.scripts import stage2 as s2  # noqa: E402
from trossen_arm_mujoco.src import ppo_env  # noqa: E402

assert ppo_env.PROTOCOL == "v2"

s2.OUT = s2.ROOT / "results" / "stage2_v2"
s2.STAGE1 = s2.ROOT / "results" / "stage1_v2"
s2.QUEUE = [f"{c}{seed}" for seed in (1, 2, 3) for c in "ABCDE"]
s2.VAL_SEED = 7_000_000
s2.VAL_RANGES = ppo_env.REALISTIC_V2
s2.EVAL_SETS = ("combined_realistic",)
s2.CURRIC_SUCCESS = 2.0  # no curriculum: the level never advances (set_scale has no effect in v2 anyway)
s2.BC_COMBO, s2.BC_SEED = "E", 6_500_000
s2.CHECK_COMBOS = "ABCDE"
s2.CHECK_PERTURB = dict(table_dz=-2e-3, kp_scale=0.8, f_scale=0.05, f_grav=-0.03)
CONTINUE_TO = 5_000_000
BASE = {"A": "C0", "B": "C4", "C": "C3", "D": "C1"}  # zero residual = this Stage 1 v2 controller


def gate_perturb(i):
    """E's gate episodes: REALISTIC v2 draws on their own seeds."""
    return ppo_env.sample_v2_perturb(np.random.default_rng([s2.BC_SEED + 10_000 + i, 2]))


s2.gate_perturb = gate_perturb


# ---------------------------------------------------------------------------------- training

def needs_continuation(run):
    """Reached the 3M cap (no early stop) with its best validation in one of its last two."""
    d = s2.OUT / run
    if (d / "continued").exists() or not (d / "done").exists():
        return False
    if json.loads((d / "done").read_text())["steps"] < s2.TOTAL:
        return False
    ev = [json.loads(line) for line in (d / "evals.jsonl").read_text().splitlines()]
    best = max(e["success"] for e in ev)
    first_best = next(i for i, e in enumerate(ev) if e["success"] == best)
    return first_best >= len(ev) - 2


def cmd_train(args):
    s2.OUT.mkdir(parents=True, exist_ok=True)
    lock = s2.OUT / "train.lock"
    if lock.exists():
        pid = int(lock.read_text() or 0)
        try:
            os.kill(pid, 0)
            sys.exit(f"another train is running (pid {pid})")
        except (ProcessLookupError, ValueError):
            pass
    lock.write_text(str(os.getpid()))
    try:
        with mp.get_context("forkserver").Pool(args.eval_workers) as pool:
            for run in args.runs or s2.QUEUE:
                d = s2.OUT / run
                init = s2.OUT / "bc" / "E_bc.zip" if run[0] == "E" else None
                if init is not None and not init.exists():
                    sys.exit("E needs the warm start first: stage2_v2.py bc")
                if not (d / "done").exists():
                    total = CONTINUE_TO if (d / "continued").exists() else s2.TOTAL
                    t0 = time.time()
                    s2.Trainer(run, total=total, out=s2.OUT, pool=pool, init_from=init).train()
                    print(f"{run}: finished in {(time.time() - t0) / 3600:.2f} h", flush=True)
                if needs_continuation(run):
                    print(f"{run}: still improving at {s2.TOTAL}, continuing to {CONTINUE_TO}", flush=True)
                    (d / "continued").write_text(json.dumps(dict(time=time.time())))
                    (d / "done").unlink()
                    t0 = time.time()
                    s2.Trainer(run, total=CONTINUE_TO, out=s2.OUT, pool=pool, init_from=init).train()
                    print(f"{run}: continuation finished in {(time.time() - t0) / 3600:.2f} h", flush=True)
                elif (d / "done").exists():
                    print(f"{run}: done", flush=True)
    finally:
        lock.unlink(missing_ok=True)


# ---------------------------------------------------------------------------------- checks

def _zero_episode(job):
    """A combination with zero action on one test-set episode: success and peak fingertip force."""
    env = ppo_env.PPOScoopEnv(job["combo"], force_signal="effort")
    env.reset(seed=job["seed"], options=dict(perturb=job["perturb"]))
    while True:
        _, _, term, trunc, info = env.step(np.zeros(7))
        if term or trunc:
            break
    return dict(seed=job["seed"], success=bool(info["success"]),
                peak=info.get("metrics", {}).get("peak_tip_table_n"))


def cmd_check_zero(args):
    """Zero residual must reproduce the Stage 1 v2 base controller exactly on its test-set episodes."""
    rows = [json.loads(x) for x in (s2.STAGE1 / "combined_realistic.jsonl").read_text().splitlines()]
    ok = True
    for combo, ctrl in BASE.items():
        ref = [r for r in rows if r["ctrl"] == ctrl][:args.n]
        jobs = [dict(combo=combo, seed=r["seed"], perturb=r["perturb"]) for r in ref]
        with mp.get_context("forkserver").Pool(min(args.workers, len(jobs))) as pool:
            got = pool.map(_zero_episode, jobs)
        same = [g["success"] == r["success"] and abs(g["peak"] - r["metrics"]["peak_tip_table_n"]) < 1e-9
                for g, r in zip(got, ref)]
        ok &= all(same)
        print(f"{combo} vs {ctrl}: {sum(same)}/{len(same)} identical "
              f"({sum(r['success'] for r in ref)} successes in the reference)", flush=True)
    print("ALL IDENTICAL" if ok else "MISMATCH", flush=True)


def cmd_check_dist(args):
    """Training draws (ppo_env.sample_v2_perturb) against the test set's (stage1.sample_perturb)."""
    from trossen_arm_mujoco.scripts import stage1 as s1

    rng = np.random.default_rng(0)
    train = [ppo_env.sample_v2_perturb(rng) for _ in range(args.n)]
    test = [s1.sample_perturb(5_300_000 + i, ppo_env.REALISTIC_V2) for i in range(args.n)]
    ok = all(set(p) == set(ppo_env.REALISTIC_V2) for p in train + test)
    print(f"keys identical in every draw: {ok}")
    for k, (lo, hi) in ppo_env.REALISTIC_V2.items():
        a, b = np.array([p[k] for p in train]), np.array([p[k] for p in test])
        inside = a.min() >= lo and a.max() <= hi and b.min() >= lo and b.max() <= hi
        ok &= inside
        print(f"{k:15s} range [{lo:.4g}, {hi:.4g}]  train mean {a.mean():.4g} sd {a.std():.4g}  "
              f"test mean {b.mean():.4g} sd {b.std():.4g}  uniform sd {(hi - lo) / np.sqrt(12):.4g}  "
              f"{'ok' if inside else 'OUT OF RANGE'}")
    print("SAME DISTRIBUTION" if ok else "MISMATCH", flush=True)


def main():
    if len(sys.argv) > 1 and sys.argv[1] in ("check_zero", "check_dist", "train"):
        p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
        sub = p.add_subparsers(dest="cmd", required=True)
        s = sub.add_parser("check_zero")
        s.add_argument("--n", type=int, default=20, help="test-set episodes per combination")
        s.add_argument("--workers", type=int, default=20)
        s = sub.add_parser("check_dist")
        s.add_argument("--n", type=int, default=20_000)
        s = sub.add_parser("train")
        s.add_argument("--runs", nargs="+")
        s.add_argument("--eval-workers", type=int, default=s2.N_ENVS)
        a = p.parse_args()
        dict(check_zero=cmd_check_zero, check_dist=cmd_check_dist, train=cmd_train)[a.cmd](a)
        return
    if len(sys.argv) > 1 and sys.argv[1] in ("timing", "sanity", "oat"):
        sys.exit(f"{sys.argv[1]} is not part of the v2 protocol")
    s2.main()  # check, bc, eval


if __name__ == "__main__":
    main()
