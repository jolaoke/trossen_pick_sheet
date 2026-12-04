"""Stage 1, REALISTIC protocol (v2): C0-C4 tuned and evaluated on REALISTIC v2 (docs/stage1_v2.md).

Same procedure and code as stage1.py, with these changes:
- one distribution for tuning and evaluation, REALISTIC v2: the trimmed perturbation set of
  docs/literature_controllers_perturbations.md plus finger-paper friction and the force-estimate
  error (f_scale, f_grav). Every perturbation is on in every episode, uniform within its range;
- the effort force signal (actuator_force) throughout;
- C3 and C4 share one force-target grid, F_n* in {2, 4, 6, 8, 10, 12} N (0.25x-1.5x the Stage 0
  nominal press of 8.3 N), set without v1's results;
- every seed block offset by 5,000,000 from v1, so no episode is shared;
- one test set of 400 episodes per controller (seeds 5,300,000+), no moderate set; one-at-a-time
  sweeps over the v2 perturbations only.

Everything goes to results/stage1_v2/ and docs/figures/stage1_v2/; nothing from v1 is
read or written, apart from reusing stage1.py's functions.

    S=trossen_arm_mujoco/scripts/stage1_v2.py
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

from trossen_arm_mujoco.scripts import stage1 as s1  # noqa: E402

# REALISTIC v2 is defined once, in ppo_env.py, so Stage 2 v2 trains on exactly these ranges. Dropped
# from v1 (held at their nominal values): hinge_scale, frictionloss, q_noise, latency, closed_m,
# push_n. Added: f_scale, f_grav (effort reading scale error, gravity-model error).
from trossen_arm_mujoco.src.ppo_env import REALISTIC_V2, V2_KEYS  # noqa: E402

s1.OUT = s1.ROOT / "results" / "stage1_v2"
s1.FIG = s1.ROOT / "docs" / "figures" / "stage1_v2"
s1.TUNED = s1.OUT / "tuned_gains.json"
s1.MODERATE = REALISTIC_V2  # cmd_tune samples its tuning episodes from MODERATE
s1.REALISTIC = REALISTIC_V2
s1.SETS = dict(realistic=REALISTIC_V2)
F_GRID = [2.0, 4.0, 6.0, 8.0, 10.0, 12.0]  # N, 0.25x-1.5x the Stage 0 nominal press (8.3 N)
s1.GRIDS = {**s1.GRIDS, "C3": {**s1.GRIDS["C3"], "f_n": F_GRID}, "C4": {**s1.GRIDS["C4"], "f_n": F_GRID}}
s1.SEEDS = dict(check=5_007_000, tune=5_100_000, oat=5_200_000, combined=5_300_000)
s1.OAT = [o for o in s1.OAT if o[0] in V2_KEYS] + [
    ("f_scale", "11a Force estimate: effort scale error", [-0.3, -0.2, -0.1, 0.0, 0.1, 0.2, 0.3], 100, "%", 0.0),
    ("f_grav", "11b Force estimate: gravity-model error", [-0.15, -0.1, -0.05, 0.0, 0.05, 0.1, 0.15], 100, "%", 0.0),
]
s1.AGREED = {k: v for k, v in s1.AGREED.items() if k in V2_KEYS} | dict(
    aim=(-8, 8), nudge_mm=(0, 4), f_scale=(-10, 10), f_grav=(-5, 5))


def cmd_combined(args):
    tuned = s1.load_tuned()
    for name in args.sets:
        seed0 = s1.SEEDS["combined"]
        jobs = [dict(tag=f"combined-{name}", ctrl=c, gains=tuned[c], seed=seed0 + i,
                     perturb=s1.sample_perturb(seed0 + i, REALISTIC_V2))
                for c in s1.CTRLS for i in range(args.episodes)]
        s1.run_jobs(jobs, s1.OUT / f"combined_{name}.jsonl")


s1.cmd_combined = cmd_combined


def main():
    import sys

    if len(sys.argv) > 1 and sys.argv[1] == "combined":
        sys.argv += [a for a in (["--sets", "realistic"] if "--sets" not in sys.argv else [])
                     + (["--episodes", "400"] if "--episodes" not in sys.argv else [])]
    if len(sys.argv) > 1 and sys.argv[1] in ("trace", "c3fn9"):
        sys.exit(f"{sys.argv[1]} is a v1-only command")
    s1.main()


if __name__ == "__main__":
    main()
