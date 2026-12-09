"""Stage 2 v3: A-E on the test set under the audited (headline), stored and strict success, the decision
rule, the range over the audit's 243 threshold settings, and every episode where the audited and stored
success disagree (docs/stage2_v3.md). Writes results/stage2_v3/eval_summary.md and disagreements.json.

    .venv/bin/python trossen_arm_mujoco/scripts/stage2_v3_summary.py
"""
import itertools
import json
from collections import Counter
from pathlib import Path

from trossen_arm_mujoco.scripts.stage1 import wilson
from trossen_arm_mujoco.scripts.stage1_v2_audit import mcnemar
from trossen_arm_mujoco.src.scoop_audit import CLAMP_FRAC, DEEP_M, LIFT_Z, SCOOP_S, THROUGH_M, labels

ROOT = Path(__file__).resolve().parents[2]
S2 = ROOT / "results/stage2_v3"
BASE = {"A": "C0", "B": "C4", "C": "C3", "D": "C1", "E": "C0"}  # E: C0 is its warm-start expert


def read(p):
    return [json.loads(x) for x in p.read_text().splitlines()]


def strict(r):
    return bool("audit" in r and r["success"] and labels(r["audit"])["success_strict"])


# episodes that ended early (crash or drop) have no audit record: failures under every scoring
LAB = {"audited": lambda r: r["success"], "stored": lambda r: r.get("stored", {}).get("success", False), "strict": strict}

ctrl = {}
for r in read(ROOT / "results/stage1_v3/combined_realistic.jsonl"):
    ctrl.setdefault(r["ctrl"], {})[r["seed"]] = r
runs = {f"{c}{s}": {r["seed"]: r for r in read(S2 / f"{c}{s}" / "eval_best_combined_realistic.jsonl")}
        for c in BASE for s in (1, 2, 3)}
seeds = sorted(ctrl["C0"])
assert len(seeds) == 400 and all(sorted(x) == seeds for x in [*ctrl.values(), *runs.values()])

out = ["# Stage 2 v3, A-E on the test set (400 episodes x 3 training seeds)"]
for lab, f in LAB.items():
    rate = {c: sum(f(r) for r in ctrl[c].values()) / 400 for c in ctrl}
    bar = max(rate, key=rate.get)
    out += [f"\n## {lab}: " + ", ".join(f"{c} {100 * v:.1f} %" for c, v in rate.items()) + f"; best {bar}\n",
            "| Combination (base) | Seed 1 | Seed 2 | Seed 3 | Pooled (95 % CI) | Only policy / only base, p | "
            f"Only policy / only {bar}, p | Beats {bar} |", "|---|---|---|---|---|---|---|---|"]
    for combo, b in BASE.items():
        rs = [runs[f"{combo}{s}"] for s in (1, 2, 3)]
        per = [sum(f(x[s]) for s in seeds) / 400 for x in rs]
        pol = [f(x[s]) for x in rs for s in seeds]
        k = sum(pol)
        lo, hi = wilson(k, 1200)
        (x0, y0, p0), (x, y, p) = (mcnemar(pol, [f(ctrl[c][s]) for _ in rs for s in seeds]) for c in (b, bar))
        beats = k / 1200 > rate[bar] and p < 0.05 and sum(v > rate[bar] for v in per) >= 2
        out.append(f"| {combo} ({b}) | " + " | ".join(f"{100 * v:.1f} %" for v in per)
                   + f" | {k}/1200 = {100 * k / 1200:.1f} % ({100 * lo:.1f}-{100 * hi:.1f}) | {x0} / {y0}, p = {p0:.2g} | "
                   f"{x} / {y}, p = {p:.2g} | {'yes' if beats else 'no'} |")

out += ["\n## Audited success over the 243 threshold settings\n", "| | Default | Lowest | Highest | Settings above C4 |", "|---|---|---|---|---|"]
grid = list(itertools.product(DEEP_M, SCOOP_S, CLAMP_FRAC, LIFT_Z, THROUGH_M))


def sweep(rows):
    return [sum("audit" in r and labels(r["audit"], *g)["success"] for r in rows) / len(rows) for g in grid]


rates = {c: sweep(list(ctrl[c].values())) for c in sorted(ctrl)}
rates |= {c: sweep([r for s in (1, 2, 3) for r in runs[f"{c}{s}"].values()]) for c in BASE}
mid = grid.index((DEEP_M[1], SCOOP_S[1], CLAMP_FRAC[1], LIFT_Z[1], THROUGH_M[1]))
for c, v in rates.items():
    above = sum(a > b + 1e-12 for a, b in zip(v, rates["C4"]))
    out.append(f"| {c} | {100 * v[mid]:.1f} % | {100 * min(v):.1f} % | {100 * max(v):.1f} % | {'' if c == 'C4' else f'{above}/243'} |")

out += ["\n## Audited success by the depth threshold (the others at their defaults)\n",
        "| | " + " | ".join(f"{1e3 * d:g} mm" for d in DEEP_M) + " |", "|---|---|---|---|"]
for c, v in rates.items():
    out.append(f"| {c} | " + " | ".join(f"{100 * v[grid.index((d, *grid[mid][1:]))]:.1f} %" for d in DEEP_M) + " |")
for d in DEEP_M:
    f = lambda r: "audit" in r and labels(r["audit"], dm=d)["success"]  # noqa: E731
    best = max(ctrl, key=lambda c: sum(f(r) for r in ctrl[c].values()))
    res = []
    for c in BASE:
        x, y, p = mcnemar([f(runs[f"{c}{s}"][q]) for s in (1, 2, 3) for q in seeds], [f(ctrl[best][q]) for _ in range(3) for q in seeds])
        res.append(f"{c} {x} / {y} (p = {p:.2g})")
    out.append(f"\nDepth {1e3 * d:g} mm, only policy / only {best} (best controller): " + ", ".join(res))

dis, early = [], Counter()
for name, rows in [*((f"controller {c}", ctrl[c]) for c in sorted(ctrl)), *runs.items()]:
    for s, r in rows.items():
        if "audit" not in r:
            early[name] += 1
        elif r["success"] != r["stored"]["success"]:
            diff = [k for k in ("scooped", "clamped", "lifted") if r["checks"][k] != r["stored"]["checks"][k]]
            dis.append(dict(run=name, seed=s, audited=r["success"], stored=r["stored"]["success"], differ=diff,
                            anchor_through=labels(r["audit"])["anchor_through"], checks=r["checks"],
                            stored_checks=r["stored"]["checks"]))
(S2 / "disagreements.json").write_text(json.dumps(dis, indent=0))
out += ["\n## Episodes where the audited and stored success disagree\n",
        "| Run | Audited only | of which anchor through | Stored only | Checks that differ (audited only) | Checks that differ (stored only) | Ended early |",
        "|---|---|---|---|---|---|---|"]
for name in [*(f"controller {c}" for c in sorted(ctrl)), *runs]:
    a = [d for d in dis if d["run"] == name and d["audited"]]
    b = [d for d in dis if d["run"] == name and not d["audited"]]
    fmt = lambda x: ", ".join(f"{k or 'none'} {n}" for k, n in Counter("+".join(d["differ"]) for d in x).most_common())  # noqa: E731
    out.append(f"| {name} | {len(a)} | {sum(d['anchor_through'] for d in a)} | {len(b)} | {fmt(a)} | {fmt(b)} | {early[name]} |")
text = "\n".join(out) + "\n"
(S2 / "eval_summary.md").write_text(text)
print(text)
