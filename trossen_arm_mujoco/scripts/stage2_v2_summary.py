"""Stage 2 v2 A-E evaluation: stored vs audited (headline) vs strict success, with the v2 decision rule under each
(docs/stage2_v2.md). Reads each run's eval_best_combined_realistic.audited.jsonl (stage2_v2.py eval) and the Stage 1 v2
audit (stage1_v2_audit.py); writes results/stage2_v2/eval_audited_summary.md.

    .venv/bin/python trossen_arm_mujoco/scripts/stage2_v2_summary.py
"""
import json
from pathlib import Path

from trossen_arm_mujoco.scripts.stage1 import wilson
from trossen_arm_mujoco.scripts.stage1_v2_audit import load, mcnemar

ROOT = Path(__file__).resolve().parents[2]
S2 = ROOT / "results/stage2_v2"
BASE = {"A": "C0", "B": "C4", "C": "C3", "D": "C1", "E": "C0"}  # E: C0 is its DAgger warm-start expert
LAB = {"stored": lambda r: r["success"] if "stored" not in r else r["stored"]["success"],
       "audited": lambda r: r["geo"]["success"], "strict": lambda r: r["geo"]["success_strict"]}

ctrl = {}
for r in load():
    ctrl.setdefault(r["ctrl"], {})[r["seed"]] = r
runs = {}
for combo in BASE:
    for s in (1, 2, 3):
        p = S2 / f"{combo}{s}" / "eval_best_combined_realistic.audited.jsonl"
        if p.exists():
            rows = [json.loads(x) for x in p.read_text().splitlines()]
            runs[f"{combo}{s}"] = {r["seed"]: r for r in rows}

out = []
for lab, f in LAB.items():
    rate = {c: sum(f(r) for r in ctrl[c].values()) / len(ctrl[c]) for c in ctrl}
    bar = max(rate, key=rate.get)
    out.append(f"\n## {lab}: bar = {bar} ({100 * rate[bar]:.1f} %)\n")
    out.append("| Combination (base) | Seed 1 | Seed 2 | Seed 3 | Pooled (95 % CI) | vs base: only policy / only base, p | "
               "vs bar: only policy / only bar, p | Beats the bar |")
    out.append("|---|---|---|---|---|---|---|---|")
    for combo in BASE:
        rs = [runs.get(f"{combo}{s}") for s in (1, 2, 3)]
        if not all(rs):
            out.append(f"| {combo} ({BASE[combo]}) | incomplete |||||||")
            continue
        seeds = sorted(set.intersection(*(set(x) for x in rs)) & set(ctrl["C0"]))
        per = [sum(f(x[s]) for s in seeds) / len(seeds) for x in rs]
        pol = [f(x[s]) for x in rs for s in seeds]
        k, n = sum(pol), len(pol)
        lo, hi = wilson(k, n)
        cmp = {}
        for name, c in (("base", BASE[combo]), ("bar", bar)):
            other = [f(ctrl[c][s]) for _ in rs for s in seeds]
            cmp[name] = mcnemar(pol, other)
        x, y, p = cmp["bar"]
        beats = k / n > rate[bar] and p < 0.05 and sum(v > rate[bar] for v in per) >= 2
        out.append(f"| {combo} ({BASE[combo]}) | " + " | ".join(f"{100 * v:.1f} %" for v in per)
                   + f" | {100 * k / n:.1f} % ({100 * lo:.1f}-{100 * hi:.1f}) | {cmp['base'][0]} / {cmp['base'][1]}, "
                   f"p = {cmp['base'][2]:.3g} | {x} / {y}, p = {p:.3g} | {'yes' if beats else 'no'} |")
text = "# Stage 2 v2 A-E on the test set: stored, audited and strict success\n" + "\n".join(out) + "\n"
(S2 / "eval_audited_summary.md").write_text(text)
print(text)
