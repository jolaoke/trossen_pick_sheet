# Stage 2, protocol v3: PPO combinations trained and evaluated on the audited success

**Branch:** `mj4` · **Protocol agreed:** 7 Dec 2026 · **Status:** done, 8 Dec 2026
**Builds on:** [Stage 1 v3](stage1_v3.md) (tuned gains, the bar, the test set) and
[Stage 2 v2](stage2_v2.md) (everything but the scoring)
**Code:** [`src/ppo_env.py`](../trossen_arm_mujoco/src/ppo_env.py) (v3 mode),
[`src/scoop_audit.py`](../trossen_arm_mujoco/src/scoop_audit.py),
[`scripts/stage2_v3.py`](../trossen_arm_mujoco/scripts/stage2_v3.py) (v3 on top of `stage2_v2.py`)
**Data:** `results/stage2_v3/`

Stage 2 v2 trained the policies on the contact-force checks (reward, validation, checkpoint choice)
and scored them with the geometric audit only afterwards. One policy (E2) learned to pass the
stored lift check with the sheet only partly lifted. **v3 trains, selects and evaluates every policy on the
audit's headline success**, the same scoring Stage 1 v3 tunes the controllers and sets the bar with.

## Plan

### What changes from v2

| | v2 | v3 |
|---|---|---|
| Reward for a successful hold (+5) | stored checks | audited headline success |
| "Scooped" milestone (+1) | contact normal under the tip for 0.05 s | the audit's running state: tip on the underside (geometric side test, ≤ 1.5 mm deep) for 0.05 s of the close, and no tip pass-through so far |
| "Clamped" milestone (+1) | contact normals along the closing axis | from the lift on, with both fingers gripping: fingers on opposite sides of the sheet (side test); with the anchor through the sheet, the right finger underneath |
| "Lifted off" milestone (+1) | every sheet vertex 5 mm up | unchanged (already geometric) |
| Critic's privileged underside time | stored | audited |
| Validation, checkpoint choice, early stopping, continuation | stored | audited |
| E's warm start: gate and DAgger | 90 % of C0's stored success on the gate episodes | 90 % of C0's audited success on the same episodes |
| Base controllers' gains | Stage 1 v2 | Stage 1 v3 |
| Zero-residual check against | Stage 1 v2's test episodes | Stage 1 v3's |
| The bar | best v2 controller (stored) | best v3 controller (audited) |

The milestone changes keep the reward's shape: each milestone pays once, at the moment the audit's
running state first shows it. The final scoop label is stricter than the milestone (a tip
pass-through later in the close removes it), and the final clamp needs 80 % of the hold; the +5 at the
end of the episode uses the final labels.

### What stays as in v2

The combinations (A residual on C0, B on C4, C on C3, D Cartesian through C1, E full setpoints from a
C0 clone), the action bounds, the observations, every reward weight and penalty, the PPO settings, 3
seeds per combination, 3M steps with early stopping (never before 2.5M) and continuation to 5M, the
queue order, and every seed block (training 6,000,000+, E's demonstrations 6,500,000+, its gate
6,510,000+, DAgger 6,600,000+, validation 7,000,000+). Training draws the same episodes as v2; only
what is rewarded and selected changes.

**Reward tuning is not part of v3.** Changing the reward weights to push PPO further is a separate
next step, compared on the validation episodes, never on the test set.

### Evaluation and decision

As v2: each run's best-validation checkpoint on the test set (v2's 400 episodes), deterministic,
pooled over 3 seeds; Wilson intervals; paired McNemar tests against its base and against the bar; the
decision rule (higher pooled success with paired p < 0.05 and at least 2 of 3 seeds above the bar).
Every row also keeps the stored checks and the audit's record, so the stored and strict success are
reported alongside.

**Note on the bar.** If the bar is C4 near its v2 audited rate (99.5 %, 6 failures in 1,200 pooled
episodes), a combination can beat it significantly only by rescuing nearly all of its failures without
adding any. That is a property of the bar, not of PPO's potential: reward tuning is the follow-up.

### Review of episodes where the scorings disagree

PPO may find gaps in the audit's checks, as E2 did in the stored ones. For every policy, every test
episode where the audited and stored success disagree is listed with which checks differ. For each
combination, a random sample from each direction (audited success with stored failure, and the
reverse; up to 4 each, more if a pattern shows) is rendered with the same video layout as Stage 1 and
labelled by eye, blind to the scoring. Any pattern of audited successes that are not real grasps is
reported, and the audit fixed before any further use.

### Checks before launching

Done 7 Dec, with the v2 gains standing in for the v3 gains (Stage 1 v3 not yet run):
1. With zero residual, A–D give exactly the stored audit's headline success and checks of their base
   controller (C0, C4, C3, C1) on 24 test episodes each: 96/96.
2. The milestones agree with the final labels on the same episodes: every audited scoop got the scoop
   milestone (96/96), and the clamp milestone matched the final clamp (96/96).
3. Training draws come from exactly the test distribution (`check_dist`).
4. The v2 scripts refuse to run with `SCOOP_PROTOCOL=v3`, so v2's folders can't be overwritten by v3.

After Stage 1 v3, before training: `check_zero` against Stage 1 v3's own episodes and `check`
(determinism), both with the v3 gains.

### Run order and time

Stage 1 v3, then E's warm start (`bc`, `dagger`), then A1 B1 C1 D1 E1, A2 … E3, then the evaluation,
in one detached chain that stops if a check fails.

**Time:** v2's runs took 1.4–1.5 h each at about 560 steps/s; with the audit about 15 % slower, about
1.7 h each, so 15 runs take about 25–27 h, plus about 1 h for E's warm start and 2.5 h for the
evaluation, plus any continuation to 5M. With Stage 1 v3, about 32–35 h in total.

## Results

Full tables: `results/stage2_v3/eval_summary.md` (`scripts/stage2_v3_summary.py`).

**No combination beats C4 (98.8 %). A and B tie with it; C, D and E are significantly below it.**
Audited success, 400 test episodes × 3 training seeds:

| Combination (base) | Seed 1 | Seed 2 | Seed 3 | Pooled (95 % CI) | Base alone | Only policy / only C4, p | Stored | Strict |
|---|---|---|---|---|---|---|---|---|
| A (C0) | 98.5 % | 99.2 % | 99.8 % | **99.2 %** (98.5–99.5) | 64.2 % | 15 / 10, 0.42 | 90.8 % | 77.6 % |
| B (C4) | 98.2 % | 99.5 % | 99.2 % | **99.0 %** (98.3–99.4) | 98.8 % | 8 / 5, 0.58 | 86.8 % | 82.2 % |
| C (C3) | 96.2 % | 96.8 % | 96.2 % | 96.4 % (95.2–97.3) | 96.5 % | 12 / 40, 0.0001 | 91.2 % | 73.7 % |
| D (C1) | 96.0 % | 94.2 % | 89.2 % | 93.2 % (91.6–94.5) | 61.0 % | 13 / 80, < 0.0001 | 86.4 % | 65.4 % |
| E (C0 clone) | 87.0 % | 90.8 % | 97.8 % | 91.8 % (90.1–93.3) | 64.2 % | 15 / 98, < 0.0001 | 86.9 % | 74.6 % |

- PPO adds a lot to the weak bases (A and D: +35 and +32 points) and nothing measurable to the strong
  ones (B on C4, C on C3).
- E1 ended 16 episodes early and E2 5 (crash or drop); they count as failures. No other run had any.

### Sensitivity to the audit's depth threshold

A finger deeper into the sheet than this limit for over half the hold fails the episode, and deeper
contact does not count towards the scoop. Other thresholds at their defaults:

| Depth limit | C3 | C4 | A | B | C | D | E |
|---|---|---|---|---|---|---|---|
| 1.25 mm | 80.0 % | 69.2 % | 89.8 % | 69.6 % | 82.0 % | 83.7 % | 66.0 % |
| **1.5 mm (default)** | 96.5 % | 98.8 % | 99.2 % | 99.0 % | 96.4 % | 93.2 % | 91.8 % |
| 2 mm | 97.8 % | 99.8 % | 99.2 % | 99.8 % | 97.7 % | 94.1 % | 92.6 % |

At 1.25 mm the best controller is C3, and A is far above it (169 / 51 paired, p < 0.0001). At 1.5 and 2 mm
A, B and C4 are tied. The default was fixed before v3 ran, so it decides the result.

### Review of the disagreements

52 episodes were drawn as unlabelled stills and labelled (by Claude, not a person) before opening the
key: 20 audited-only, 16 stored-only, and 16 controls where both scorings agree. All 52 reproduced
their stored result (`scripts/stage2_v3_review.py`; `results/stage2_v3/review/`).

| Scoring | Episodes | Seen in the stills |
|---|---|---|
| Audited success, stored failure | 20 | all 20: the sheet held between the fingers and lifted; in 15 the anchor fingertip visibly pokes through the sheet during the grasp |
| Stored success, audited failure | 16 | 14 look held; 2 (both E1) lower the sheet again during the hold |
| Both success | 8 | all 8 held (3 with the anchor visibly through) |
| Both failure | 8 | all 8 not scooped |

- **No sign of PPO exploiting the audit:** every sampled audited success is a lifted grasp.
- **The anchor pass-through is the main caveat.** A real fingertip can't pass through paper without
  tearing it. The headline score accepts it by decision; the strict score does not.
- Of all 58 stored-only episodes, 41 fail the depth limit in the hold (one of them also fails the lift),
  12 miss the scoop and 5 fail the lift alone. The held-looking ones sampled fail by the depth limit or by a
  few milliseconds of scoop time, so there the audit is strict rather than fooled.

## Commands

```bash
S=trossen_arm_mujoco/scripts/stage2_v3.py
.venv/bin/python $S check
.venv/bin/python $S check_zero
.venv/bin/python $S check_dist
.venv/bin/python $S bc
.venv/bin/python $S dagger
.venv/bin/python $S train
.venv/bin/python $S eval
```
