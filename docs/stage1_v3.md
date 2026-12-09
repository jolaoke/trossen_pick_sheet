# Stage 1, protocol v3: C0–C4 tuned and evaluated on the audited success

**Branch:** `mj4` · **Protocol agreed:** 7 Dec 2026 · **Status:** done, 8 Dec 2026
**Builds on:** [Stage 1 v2](stage1_v2.md) (everything but the scoring) and its audit of the success checks
**Code:** [`src/scoop_audit.py`](../trossen_arm_mujoco/src/scoop_audit.py) (the audit, now shared),
[`scoop_env.py`](../trossen_arm_mujoco/scoop_env.py) (`SCOOP_SUCCESS=audited`),
[`scripts/stage1_v3.py`](../trossen_arm_mujoco/scripts/stage1_v3.py) (v3 on top of `stage1_v2.py`)
**Data:** `results/stage1_v3/` · **Figures:** `docs/figures/stage1_v3/`
**Next:** [Stage 2, protocol v3](stage2_v3.md)

v2 tuned the controllers and chose the bar on the contact-force checks, and only re-scored the test
set with the geometric audit afterwards. **v3 uses the audit's headline labels as the success from
the start**: gains are ranked on them, the test set and the one-at-a-time sweeps are scored on them,
and the best controller on them is the bar for Stage 2 v3. Stage 2 v3 trains and evaluates the PPO
policies on the same labels, so nothing is tuned or trained on one scoring and evaluated on another.

## Plan

### The one change: the success

**Success = the audit's headline label** at its default thresholds (decided 5 Dec, before any v3 run;
[`stage1_v2.md`](stage1_v2.md), "Audit of the success checks"):

| Check | Audited definition (default threshold) |
|---|---|
| Scooped | the compliant fingertip on the sheet's underside (geometric side test), not deeper than 1.5 mm into it, for at least 0.05 s of the close; and the tip has not passed through the sheet |
| Clamped | in the hold, the two fingers on opposite sides of the sheet for at least 80 % of the hold. With the anchor fingertip through the sheet, the right finger on the underside is enough |
| Lifted | in the hold, every sheet vertex at least 5 mm above the table, no sheet–table contact, the sheet at a steady distance from the gripper, and the fingers (not the housing) carrying it |
| Fails the episode | a finger deeper than 1.5 mm into the sheet for over half the hold (skewered); the compliant tip passing through the sheet (over 1 mm); numerical instability |

An anchor pass-through counts as a success when the rest succeeds (headline scoring). The strict
count, where any pass-through fails, and the stored contact-force checks are kept in every row and
reported alongside, but nothing is ranked or chosen on them. The "edge entry after deep contact" flag
stays reported only, as in v2.

### What stays as in v2

Everything else: REALISTIC v2 (every perturbation on, uniform within its range), the effort force
signal and its error, the five controllers, the gain grids, the staged tuning (5 → 10 → 50 episodes,
ranked on success, then grip, then lower peak fingertip–table force), C1 tuned first, and **every seed
block**. The test set is v2's 400 episodes (5,300,000–5,300,399), so v2 and v3 differ only in the
scoring. Those episodes were never used for tuning or training; the audit's rules were written while
looking at some of them, which is noted with the results.

### Implementation

- The audit's code moved from `scripts/stage1_v2_audit.py` to `src/scoop_audit.py`, unchanged in what
  it computes, so the environment can use it. Its per-step geometry was rewritten to compute every
  triangle's normal and centroid once per physics step instead of once per contact: an audited
  episode took 1.8× an unaudited one before, and must give exactly the same labels after (checked
  below).
- `ScoopEnv` with `SCOOP_SUCCESS=audited` attaches the auditor, and at the end of the episode sets
  `info["success"]` and `info["checks"]` to the headline labels, keeping the contact-force checks in
  `info["stored"]` and the audit's record in `info["audit"]`. Without the variable nothing changes.
- `stage1_v3.py` runs `stage1_v2.py`'s commands with that setting, into `results/stage1_v3/`.

### Checks before launching (7 Dec, all passed)

1. The rewritten audit gives the same record as the stored audit on **all 2,000** Stage 1 v2 test
   episodes: every label and every recorded value, crossings included. It runs much faster: the
   PPO environment with the audit attached steps 15 % slower than without it (584 vs 689 steps/s
   with 30 environments), against 1.8× before.
2. `ScoopEnv` with `SCOOP_SUCCESS=audited`, run with the v2 gains on 64 v2 test episodes, gives the
   stored audit's headline success and checks in 64/64, and its `info["stored"]` equals v2's stored
   checks in 64/64.
3. Without the setting, v2 test episodes reproduce exactly (64/64: success, checks and peak force), and
   `check_v1_regression.py` reproduces v1.

### Run

`check`, `tune --ctrl C1`, `tune --ctrl C2 C3 C4`, `combined` (5 × 400), `oat` (about 7,000
episodes), `report`. Reported as in v2, plus: the stored and strict success beside the audited one,
the episodes where they disagree, and the range over the audit's 243 threshold settings.

**Time:** about 3–4 h (v2 took about 2.5–3 h without the audit).

**The bar for Stage 2 v3:** the best controller on the audited test-set success; where intervals
overlap, the paired test decides.

## Results

**C4 is the bar for Stage 2 v3: 395/400 = 98.8 %.**

| Controller | Tuned gains | Audited | Stored | Strict | Audited over the 243 threshold settings |
|---|---|---|---|---|---|
| C0 | none | 64.2 % | 59.2 % | 47.0 % | 58.2–64.8 % |
| C1 | K 2, λ 0.03 | 61.0 % | 62.7 % | 44.0 % | 53.0–64.8 % |
| C2 | K_adm 8000, z, dead band 1.5 N, ω_n 15 | 63.2 % | 62.0 % | 43.8 % | 56.0–65.0 % |
| C3 | F_n* 10 N, D 1000, start "close" | 96.5 % | 91.0 % | 72.8 % | 78.0–97.8 % |
| **C4** | F_n* 12 N, press_frac 1, k_i 0 | **98.8 %** | 87.2 % | 82.5 % | 69.2–99.8 % |

- C4 against C3, paired: 13 episodes only C4 succeeds on, 4 only C3, p = 0.049.
- With k_i = 0, C4 uses no force feedback: it adds a fixed setpoint offset worth 12 N.
- **The choice of C4 depends on the audit's depth threshold.** C4 is above C3 at 1.5 mm (default) and
  2 mm, but at 1.25 mm C3 leads, 80.0 % to 69.2 %. C0–C2 are below C4 at all 243 settings.
- The nominal check first ran before tuning, so C4 had untuned gains and failed it (0/20). Rerun with
  the tuned gains, every controller passed. `v3_chain.sh` now tunes first.

## Commands

```bash
S=trossen_arm_mujoco/scripts/stage1_v3.py
.venv/bin/python $S tune --ctrl C1
.venv/bin/python $S tune --ctrl C2 C3 C4
.venv/bin/python $S check  # after tuning: uses the tuned gains
.venv/bin/python $S combined
.venv/bin/python $S oat
.venv/bin/python $S report
```
