"""Stage 2, protocol v3: PPO combinations A-E trained and evaluated on the audited success
(docs/stage2_v3.md).

Stage 2 v2 (stage2_v2.py) with one change: the success is the geometric audit's headline label
everywhere (SCOOP_PROTOCOL=v3, ScoopEnv with SCOOP_SUCCESS=audited):
- the reward's hold-success term, and its scooped and clamped milestones (from the audit's running
  state; ppo_env.py), and the critic's underside time;
- validation, checkpoint choice and early stopping;
- E's C0 demonstrations, DAgger and its gate (90 % of C0's audited success on the same episodes);
- every base at its Stage 1 v3 gains (results/stage1_v3/tuned_gains.json), and zero residual checked
  against Stage 1 v3's episodes.
Everything else is v2's: the combinations, the action bounds, the reward weights, the PPO settings,
3 seeds and the 3M / 5M budget, and every seed block (training 6,000,000+, E 6,500,000+, validation
7,000,000+). Evaluation is on Stage 1 v3's test set (v2's 400 episodes); each row also keeps the
stored checks (``stored``) and the audit's record (``audit``).

Everything goes to results/stage2_v3/. Commands:
    S=trossen_arm_mujoco/scripts/stage2_v3.py
    .venv/bin/python $S check          # determinism, A-E
    .venv/bin/python $S check_zero     # zero residual reproduces the Stage 1 v3 base controllers
    .venv/bin/python $S check_dist     # training draws come from exactly the test distribution
    .venv/bin/python $S bc             # E's warm start (C0 demonstrations) and gate
    .venv/bin/python $S dagger         # DAgger rounds on E's clone until the gate passes
    .venv/bin/python $S train          # the queue, with continuation (resumes)
    .venv/bin/python $S eval           # every finished run on the test set
"""

from __future__ import annotations

import os

os.environ["SCOOP_PROTOCOL"] = "v3"  # read by ppo_env in this process and every worker
os.environ["SCOOP_SUCCESS"] = "audited"  # read by ScoopEnv
os.environ["SCOOP_FORCE_SIGNAL"] = "effort"

import json  # noqa: E402
import multiprocessing as mp  # noqa: E402

import numpy as np  # noqa: E402

from trossen_arm_mujoco.scripts import stage2 as s2  # noqa: E402
from trossen_arm_mujoco.scripts import stage2_v2 as v2  # noqa: E402  (v2's settings and commands)
from trossen_arm_mujoco.src import ppo_env  # noqa: E402

assert ppo_env.PROTOCOL == "v3"

s2.OUT = s2.ROOT / "results" / "stage2_v3"
s2.STAGE1 = s2.ROOT / "results" / "stage1_v3"


def _episode(job):
    """stage2._episode, keeping the stored checks and the audit's record with each row."""
    key = (job["combo"], tuple(job.get("hide", ())))
    if key not in s2._W:
        s2._W[key] = s2.PPOScoopEnv(job["combo"], hide=job.get("hide", ()), force_signal=s2.FORCE_SIGNAL)
    env = s2._W[key]
    try:
        obs, _ = env.reset(seed=job["seed"], options=dict(perturb=job["perturb"]))
    except RuntimeError as e:
        return dict(seed=job["seed"], success=False, error=repr(e))
    ret, n = 0.0, 0
    while True:
        obs, r, term, trunc, info = env.step(s2.act_np(job["params"], job["stats"], obs["actor"]))
        ret += r
        n += 1
        if term or trunc:
            break
    row = dict(seed=job["seed"], perturb=job["perturb"], success=bool(info["success"]), ret=ret, steps=n,
               terminated=bool(term), terms=info["episode_terms"], flags=info["episode_flags"])
    if "metrics" in info:  # absent when the episode ended early (crash or drop): a failure on every scoring
        m = info["metrics"]
        row.update(checks=info["checks"], stored=info["stored"], audit=info["audit"])
        row["metrics"] = {k: m[k] for k in ["hold_min_grip_n", "under_s", "along", "nonfinger_table_s",
                                            "self_collision_s", "peak_tip_table_n", "min_sigma_m",
                                            "near_joint_limit_s", "saturated_s", "peak_action_rate_rad_s"]}
    return row


def run_eval(run, which, jobs, path, workers):
    """Every job with the run's checkpoint `which`, deterministic; resumable. Returns (success rate, n)."""
    params, stats = s2.policy_of(run, which)
    done = {}
    if path.exists():
        for line in path.read_text().splitlines():
            r = json.loads(line)
            done[s2.job_key(r)] = r
    todo = [j for j in jobs if s2.job_key(j) not in done]
    full = [dict(j, combo=run[0], params=params, stats=stats) for j in todo]
    with mp.get_context("forkserver").Pool(workers) as pool, path.open("a") as f:
        for j, r in zip(todo, pool.imap(_episode, full)):
            r["tag"] = j.get("tag")
            f.write(json.dumps(r, default=float) + "\n")
            f.flush()
            done[s2.job_key(r)] = r
    rows = [done[s2.job_key(j)] for j in jobs]
    stored = np.mean([r.get("stored", {}).get("success", False) for r in rows])
    print(f"{run} {which}: stored checks {stored:.3f}", flush=True)
    return float(np.mean([r["success"] for r in rows])), len(rows)


s2.run_eval = run_eval

main = v2.main

if __name__ == "__main__":
    main()
