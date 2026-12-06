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


def slide_table():
    """Audited-only results table as an image for slides: docs/figures/stage2_v2/ppo_audited_table.png."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    f = LAB["audited"]
    action = {"A": "joint residual on C0", "B": "joint residual on C4", "C": "joint residual on C3",
              "D": "Cartesian residual on C1", "E": "full setpoints, no controller"}
    name = {"A": "P0", "B": "P1", "C": "P2", "D": "P3", "E": "P4"}  # slide names
    bar = "C4"
    bar_rate = sum(f(r) for r in ctrl[bar].values()) / len(ctrl[bar])
    head = ["Policy", "Action", "Base alone", "Seed 1", "Seed 2", "Seed 3", "Pooled (95 % CI)",
            "Only PPO / only\nbase succeeds"]
    cells = []
    for combo, b in BASE.items():
        rs = [runs[f"{combo}{s}"] for s in (1, 2, 3)]
        seeds = sorted(set.intersection(*(set(x) for x in rs)) & set(ctrl["C0"]))
        pol = [f(x[s]) for x in rs for s in seeds]
        k, n = sum(pol), len(pol)
        lo, hi = wilson(k, n)
        x, y, _ = mcnemar(pol, [f(ctrl[b][s]) for _ in rs for s in seeds])
        base = sum(f(ctrl[b][s]) for s in seeds) / len(seeds)
        cells.append([name[combo], action[combo], f"{b}  {100 * base:.1f} %"]
                     + [f"{100 * sum(f(r[s]) for s in seeds) / len(seeds):.1f} %" for r in rs]
                     + [f"{100 * k / n:.1f} %  ({100 * lo:.1f}–{100 * hi:.1f})", f"{x} / {y}", k / n])
    cells = [c[:-1] for c in sorted(cells, key=lambda c: -c[-1])]  # highest pooled success first

    fig = plt.figure(figsize=(13, 3.9), dpi=200)
    ax = fig.add_axes([0.01, 0.16, 0.98, 0.72])
    ax.axis("off")
    t = ax.table(cellText=cells, colLabels=head, bbox=[0, 0, 1, 1], cellLoc="center",
                 colWidths=[0.06, 0.21, 0.12, 0.08, 0.08, 0.08, 0.20, 0.17])
    t.auto_set_font_size(False)
    t.set_fontsize(11)
    for (i, j), c in t.get_celld().items():
        c.set_edgecolor("#d0d0d0")
        if i == 0:
            c.set_facecolor("#2f3b4c")
            c.set_text_props(color="white", weight="bold")
        elif j == 0:
            c.set_text_props(weight="bold")
        if i > 0 and j == 6:
            c.set_text_props(weight="bold")
    ax.set_title(f"Stage 2 PPO on the test set, audited success (bar: C4 alone, {100 * bar_rate:.1f} %)",
                 fontsize=14, weight="bold", loc="left", pad=8)
    fig.text(0.01, 0.02,
             "400 REALISTIC test episodes × 3 training seeds per combination (1,200 pooled), best-validation checkpoint. "
             "Audited scoring: anchor pass-through grasps count as success.\n"
             "No combination beats the bar (needs higher pooled success, paired McNemar p < 0.05, and 2 of 3 seeds above).",
             fontsize=9, color="#444")
    out = ROOT / "docs/figures/stage2_v2/ppo_audited_table.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight", pad_inches=0.15, facecolor="white")
    out.with_suffix(".tsv").write_text("\n".join("\t".join(r) for r in [head[:-1] + ["Only PPO / only base succeeds"]] + cells) + "\n")
    print(out)


if all(f"{c}{s}" in runs for c in BASE for s in (1, 2, 3)):
    slide_table()
