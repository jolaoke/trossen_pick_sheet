"""Stage 1, protocol v3: C0-C4 tuned and evaluated on the audited success (docs/stage1_v3.md).

Stage 1 v2 (stage1_v2.py) with one change: every episode's success is the geometric audit's headline
label (src/scoop_audit.py; ScoopEnv with SCOOP_SUCCESS=audited) instead of the contact-force checks.
Gain ranking in the tuning rounds, the 400-episode test set, the one-at-a-time sweeps and the choice
of the best controller all use it. Everything else is v2's: REALISTIC v2, the effort force signal,
the grids, the staged tuning and every seed block (so the test set is v2's 400 episodes). Each row
also keeps the stored checks (``stored``) and the audit's record (``audit``).

Everything goes to results/stage1_v3/ and docs/figures/stage1_v3/.

    S=trossen_arm_mujoco/scripts/stage1_v3.py
    .venv/bin/python $S check
    .venv/bin/python $S tune --ctrl C1
    .venv/bin/python $S tune --ctrl C2 C3 C4
    .venv/bin/python $S combined               # the 400-episode test set
    .venv/bin/python $S oat
    .venv/bin/python $S report
"""

from __future__ import annotations

import os

os.environ["SCOOP_FORCE_SIGNAL"] = "effort"  # read by ScoopEnv in every worker
os.environ["SCOOP_SUCCESS"] = "audited"

from trossen_arm_mujoco.scripts import stage1 as s1  # noqa: E402
from trossen_arm_mujoco.scripts import stage1_v2  # noqa: E402  (the v2 settings, seeds and test set)

s1.OUT = s1.ROOT / "results" / "stage1_v3"
s1.FIG = s1.ROOT / "docs" / "figures" / "stage1_v3"
s1.TUNED = s1.OUT / "tuned_gains.json"


def run_episode(job):
    """stage1.run_episode, keeping the stored checks and the audit's record with each row."""
    env = s1.ENV
    try:
        env.reset(seed=job["seed"], options=dict(perturb=job["perturb"]))
        ctrl = s1.make_controller(job["ctrl"], **job["gains"])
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
    return {**job, "success": info["success"], "checks": info["checks"], "metrics": {k: m[k] for k in keep},
            "stored": info["stored"], "audit": info["audit"]}


s1.run_episode = run_episode  # the pool forks, so its workers see this


def main():
    s1.OUT.mkdir(parents=True, exist_ok=True)
    stage1_v2.main()


if __name__ == "__main__":
    main()
