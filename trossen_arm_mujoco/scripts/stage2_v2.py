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
- evaluation on Stage 1 v2's test set (results/stage1_v2/combined_realistic.jsonl, 400 episodes), with
  the Stage 1 v2 audit (stage1_v2_audit.py) attached: each row carries the stored checks and the
  audit's labels, in eval_<which>_<set>.audited.jsonl.

Everything goes to results/stage2_v2/. Commands:
    S=trossen_arm_mujoco/scripts/stage2_v2.py
    .venv/bin/python $S check          # determinism, A-E
    .venv/bin/python $S check_zero     # zero residual reproduces the Stage 1 v2 base controllers
    .venv/bin/python $S check_dist     # training draws come from exactly the test distribution
    .venv/bin/python $S bc             # E's warm start (C0 demonstrations) and gate
    .venv/bin/python $S dagger         # DAgger rounds on E's clone until the teacher-relative gate passes
    .venv/bin/python $S train          # the queue, with continuation (resumes)
    .venv/bin/python $S eval           # every finished run on the test set, audited
"""

from __future__ import annotations

import os

os.environ.setdefault("SCOOP_PROTOCOL", "v2")  # read by ppo_env in this process and every worker (v3 sets its own)
os.environ["SCOOP_FORCE_SIGNAL"] = "effort"

import argparse  # noqa: E402
import json  # noqa: E402
import multiprocessing as mp  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402

from trossen_arm_mujoco.scripts import stage2 as s2  # noqa: E402
from trossen_arm_mujoco.src import ppo_env  # noqa: E402

assert ppo_env.PROTOCOL in ("v2", "v3")  # v3 (stage2_v3.py) reuses this module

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


# ---------------------------------------------------------------------------------- E's warm start: DAgger

DAGGER_SEED = 6_600_000
GATE_REL = 0.9  # the clone must reach 90 % of C0's success on the same gate episodes


def _returns(rewards):
    """Discounted return-to-go (critic target) and VecNormalize's running return, per step."""
    g, run, gs, runs = 0.0, 0.0, [], []
    for r in rewards[::-1]:
        g = r + s2.GAMMA * g
        gs.append(g)
    for r in rewards:
        run = run * s2.GAMMA + r
        runs.append(run)
    return np.array(gs[::-1]), np.array(runs)


def _dagger_episode(job):
    """Run the current clone (deterministic) and label every state it visits with C0's action."""
    from trossen_arm_mujoco.src.ppo_env import FULL_ARM, FULL_GRIP
    env = ppo_env.PPOScoopEnv("E", rank=job["seed"], force_signal="effort")
    obs, _ = env.reset()
    bound = np.r_[[FULL_ARM] * 6, FULL_GRIP]
    A, C, Y, R = [], [], [], []
    while True:
        e = env.env
        q, _, _ = e.sense()
        here = np.r_[q, e.data.qpos[e.model.jnt_qposadr[e.left_jnt]]]
        A.append(obs["actor"])
        C.append(obs["critic"])
        Y.append(np.clip((e.reference_action() - here) / bound, -1, 1))
        obs, r, term, trunc, info = env.step(s2.act_np(job["params"], job["stats"], obs["actor"]))
        R.append(r)
        if term or trunc:
            break
    return np.array(A), np.array(C), np.array(Y), np.array(R), bool(info["success"])


def _teacher_episode(i):
    """C0 alone on gate episode i (the same seed and perturbation as the clone's gate)."""
    from trossen_arm_mujoco.scoop_env import ScoopEnv
    from trossen_arm_mujoco.src.scoop_controllers import make_controller
    env = ScoopEnv(force_signal="effort")
    env.reset(seed=s2.BC_SEED + 10_000 + i, options=dict(perturb=gate_perturb(i)))
    ctrl = make_controller("C0")
    ctrl.reset(env)
    while True:
        _, _, term, trunc, info = env.step(ctrl.act(env))
        if term or trunc:
            return bool(info["success"])


def _clone_policy():
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
    out = s2.OUT / "bc"
    vn = VecNormalize.load(str(out / "E_bc.vecnorm.pkl"), DummyVecEnv([lambda: ppo_env.PPOScoopEnv("E")]))
    model = PPO.load(str(out / "E_bc.zip"), device="cpu")
    return s2.actor_params(model), s2.obs_stats(vn)


def cmd_dagger(args):
    """DAgger (Ross et al. 2011) for E's clone: roll out the clone, label its states with C0, aggregate,
    refit (stage2.cmd_bc on the aggregated data), and repeat until the teacher-relative gate passes."""
    out = s2.OUT / "bc"
    gate_path, log = out / "gate.json", out / "dagger.jsonl"
    with mp.get_context("forkserver").Pool(args.workers) as pool:
        teacher = float(np.mean(pool.map(_teacher_episode, range(args.gate))))
    need = GATE_REL * teacher
    print(f"C0 on the {args.gate} gate episodes: {teacher:.2f}; the clone needs {need:.2f}", flush=True)
    data = out / "data.npz"
    if not (out / "data_bc.npz").exists():  # the original C0 demonstrations, kept as iteration 0
        (out / "data_bc.npz").write_bytes(data.read_bytes())
    done = len(log.read_text().splitlines()) if log.exists() else 0
    for it in range(done + 1, args.iters + 1):
        g = json.loads(gate_path.read_text())
        if g["success"] >= need:
            break
        params, stats = _clone_policy()
        jobs = [dict(seed=DAGGER_SEED + 1000 * it + i, params=params, stats=stats) for i in range(args.episodes)]
        with mp.get_context("forkserver").Pool(args.workers) as pool:
            eps = pool.map(_dagger_episode, jobs)
        d = dict(np.load(data))
        G, RET = zip(*[_returns(e[3]) for e in eps])
        new = dict(A=np.concatenate([e[0] for e in eps]), C=np.concatenate([e[1] for e in eps]),
                   Y=np.concatenate([e[2] for e in eps]), G=np.concatenate(G), RET=np.concatenate(RET))
        np.savez(data, **{k: np.concatenate([d[k], new[k]]) for k in d})
        rollout = float(np.mean([e[4] for e in eps]))
        print(f"DAgger {it}: clone rollouts succeed {rollout:.2f}; +{len(new['A'])} labelled states, "
              f"{len(d['A']) + len(new['A'])} in total", flush=True)
        s2.cmd_bc(argparse.Namespace(episodes=0, epochs=args.epochs, gate=args.gate, workers=args.workers))
        g = json.loads(gate_path.read_text())
        g.update(teacher=teacher, need=need, dagger_iter=it)
        gate_path.write_text(json.dumps(g))
        with log.open("a") as f:
            f.write(json.dumps(dict(iter=it, rollout_success=rollout, gate=g["success"], teacher=teacher,
                                    samples=len(d["A"]) + len(new["A"]), time=time.time())) + "\n")
        print(f"DAgger {it}: gate {g['success']:.2f} (need {need:.2f}) "
              f"{'PASS' if g['success'] >= need else 'not yet'}", flush=True)
    g = json.loads(gate_path.read_text())
    g.update(teacher=teacher, need=need)
    gate_path.write_text(json.dumps(g))
    print(f"gate {g['success']:.2f}, need {need:.2f}: {'PASS' if g['success'] >= need else 'FAIL'}", flush=True)


# ---------------------------------------------------------------------------------- evaluation

def _episode_audited(job):
    """s2._episode with the Stage 1 v2 audit attached (stage1_v2_audit.py): the row also carries the
    audit's per-episode data and its labels, so policies are scored the same way as C0-C4."""
    from trossen_arm_mujoco.scripts import stage1_v2_audit as audit

    key = (job["combo"], tuple(job.get("hide", ())))
    if key not in s2._W:
        env = s2._W[key] = s2.PPOScoopEnv(job["combo"], hide=job.get("hide", ()), force_signal=s2.FORCE_SIGNAL)
        env.env.auditor = audit.Auditor(env.env)
        inner = env._reset_inner

        def reset_inner(seed, perturb=None):
            inner(seed, perturb)
            env.env.auditor.reset()
        env._reset_inner = reset_inner
    row = s2._episode(job)
    if "error" not in row:
        row["audit"] = s2._W[key].env.auditor.result()
        row["geo"] = audit.labels(row["audit"])
    return row


def run_eval(run, which, jobs, path, workers):
    """s2.run_eval with the audited episode; results go to eval_<which>_<set>.audited.jsonl."""
    path = path.with_suffix(".audited.jsonl")
    params, stats = s2.policy_of(run, which)
    done = {}
    if path.exists():
        for line in path.read_text().splitlines():
            r = json.loads(line)
            done[s2.job_key(r)] = r
    todo = [j for j in jobs if s2.job_key(j) not in done]
    full = [dict(j, combo=run[0], params=params, stats=stats) for j in todo]
    with mp.get_context("forkserver").Pool(workers) as pool, path.open("a") as f:
        for j, r in zip(todo, pool.imap(_episode_audited, full)):
            r["tag"] = j.get("tag")
            f.write(json.dumps(r, default=float) + "\n")
            f.flush()
            done[s2.job_key(r)] = r
    rows = [done[s2.job_key(j)] for j in jobs]
    geo = np.mean([r.get("geo", {}).get("success", False) for r in rows])
    print(f"{run} {which}: audited {geo:.3f}", flush=True)
    return float(np.mean([r["success"] for r in rows])), len(rows)


s2.run_eval = run_eval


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
    assert ppo_env.PROTOCOL == "v2" or s2.OUT.name != "stage2_v2", "SCOOP_PROTOCOL is set to v3: use stage2_v3.py"
    if len(sys.argv) > 1 and sys.argv[1] in ("check_zero", "check_dist", "train", "dagger"):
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
        s = sub.add_parser("dagger")
        s.add_argument("--iters", type=int, default=6)
        s.add_argument("--episodes", type=int, default=100, help="clone rollouts per iteration")
        s.add_argument("--epochs", type=int, default=40)
        s.add_argument("--gate", type=int, default=50)
        s.add_argument("--workers", type=int, default=12)
        a = p.parse_args()
        dict(check_zero=cmd_check_zero, check_dist=cmd_check_dist, train=cmd_train, dagger=cmd_dagger)[a.cmd](a)
        return
    if len(sys.argv) > 1 and sys.argv[1] in ("timing", "sanity", "oat"):
        sys.exit(f"{sys.argv[1]} is not part of the v2 protocol")
    s2.main()  # check, bc, eval


if __name__ == "__main__":
    main()
