"""Side experiment: C3 vs C4 with neither affected by the tracking-error signal.

Both controllers are retuned with the effort force signal (actuator_force) on the REALISTIC
ranges, with Stage 1's grids, rounds (5 -> 10 -> 50 episodes) and ranking, then evaluated on
Stage 1's combined seeds (realistic, moderate) and on the 200 fresh realistic seeds of the
C3-at-9-N check. C3 keeps C1's tuned k and lam, C4 its lam (C1 doesn't read the force signal).

This is a separate C3-vs-C4 result: C1 and C2 were tuned on MODERATE, so these numbers don't
belong in Stage 1's five-controller table. Nothing in results/stage1/ or results/stage1_effort/
is changed; everything goes to results/stage1_effort_retune/.

``--signal error`` runs the same retune with Stage 1's tracking-error signal instead, into
results/stage1_error_retune/: with Stage 1 (error, MODERATE) and the effort retune, it separates
the effect of the signal from that of the tuning ranges.

    .venv/bin/python trossen_arm_mujoco/scripts/stage1_retune.py [--workers 6] [--signal effort|error]
"""

from __future__ import annotations

import argparse
import os

_p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
_p.add_argument("--workers", type=int, default=6)
_p.add_argument("--signal", choices=["effort", "error"], default="effort")
ARGS = _p.parse_args()
os.environ["SCOOP_FORCE_SIGNAL"] = ARGS.signal  # read by ScoopEnv in every worker

import itertools  # noqa: E402
import json  # noqa: E402

from trossen_arm_mujoco.scripts import stage1 as s1  # noqa: E402
from trossen_arm_mujoco.scoop_env import git_sha  # noqa: E402

OUT = s1.ROOT / "results" / f"stage1_{ARGS.signal}_retune"
CTRLS = ["C3", "C4"]


def tune(c, base, workers):
    grid = s1.GRIDS[c]
    settings = [{**base, **dict(zip(grid, v))} for v in itertools.product(*grid.values())]
    key = lambda s: json.dumps(s, sort_keys=True)  # noqa: E731
    history = {key(s): [] for s in settings}
    seed = s1.SEEDS["tune"] + 10_000 * s1.CTRLS.index(c)
    rounds, alive = [], settings
    for n_ep, keep in s1.ROUNDS:
        seeds = list(range(seed, seed + n_ep))
        seed += n_ep
        jobs = [dict(tag=f"tune-{c}", ctrl=c, gains=s, seed=sd, perturb=s1.sample_perturb(sd, s1.REALISTIC))
                for s in alive for sd in seeds]
        for r in s1.run_jobs(jobs, OUT / f"tune_{c}.jsonl", workers):
            history[key(r["gains"])].append(r)
        ranked = sorted(alive, key=lambda s: s1.score(history[key(s)]), reverse=True)
        rounds.append([dict(gains=s, episodes=len(history[key(s)]), success=float(s1.score(history[key(s)])[0]),
                            grip_n=float(s1.score(history[key(s)])[1]),
                            peak_tip_table_n=float(-s1.score(history[key(s)])[2])) for s in ranked])
        print(f"{c} round {len(rounds)} ({n_ep} ep): " + "; ".join(
            f"{x['gains']} {x['success']:.2f}" for x in rounds[-1][:keep]), flush=True)
        alive = ranked[:keep]
    best = rounds[-1][0]
    return dict(gains=alive[0], success=best["success"], episodes=best["episodes"], grip_n=best["grip_n"],
                rounds=rounds, tuning_set="realistic", force_signal=ARGS.signal, git=git_sha())


def main():
    args = ARGS
    OUT.mkdir(parents=True, exist_ok=True)
    stage1_tuned = json.loads(s1.TUNED.read_text())
    c1 = stage1_tuned["C1"]["gains"]
    bases = dict(C3=dict(k=c1["k"], lam=c1["lam"]), C4=dict(lam=c1["lam"]))
    path = OUT / "tuned_gains.json"
    tuned = json.loads(path.read_text()) if path.exists() else {}
    for c in CTRLS:
        if c not in tuned:
            tuned[c] = tune(c, bases[c], args.workers)
            path.write_text(json.dumps(tuned, indent=1))
        print(f"{c} tuned: {tuned[c]['gains']}  success {tuned[c]['success']:.2f} over {tuned[c]['episodes']}",
              flush=True)

    sets = dict(realistic=(s1.SEEDS["combined"], s1.REALISTIC),
                moderate=(s1.SEEDS["combined"] + 10_000, s1.MODERATE),
                realistic_fresh=(s1.SEEDS["combined"] + 20_000, s1.REALISTIC))
    summary = dict(git=git_sha(), force_signal=ARGS.signal, tuning_set="realistic",
                   gains={c: tuned[c]["gains"] for c in CTRLS},
                   stage1_gains={c: stage1_tuned[c]["gains"] for c in CTRLS}, results={})
    for name, (seed0, ranges) in sets.items():
        jobs = [dict(tag=f"combined-{name}", ctrl=c, gains=tuned[c]["gains"], seed=seed0 + i,
                     perturb=s1.sample_perturb(seed0 + i, ranges)) for c in CTRLS for i in range(200)]
        rows = s1.run_jobs(jobs, OUT / f"combined_{name}.jsonl", args.workers)
        summary["results"][name] = {}
        for c in CTRLS:
            sel = [r for r in rows if r["ctrl"] == c]
            k = int(sum(r["success"] for r in sel))
            checks = {x: int(sum(r.get("checks", {}).get(x, False) for r in sel)) for x in ("lifted", "scooped", "clamped")}
            summary["results"][name][c] = dict(success=k, episodes=len(sel), rate=k / len(sel),
                                               ci95=s1.wilson(k, len(sel)), checks=checks, **s1.safety(sel))
            print(f"{name} {c}: {k}/{len(sel)}", flush=True)
        (OUT / "summary.json").write_text(json.dumps(summary, indent=1, default=float))


if __name__ == "__main__":
    main()
