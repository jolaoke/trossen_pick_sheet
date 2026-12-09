# Stage 2, REALISTIC protocol (v2): PPO combinations A–E

**Branch:** `mj4` · **Protocol agreed:** 4 Dec 2026 · **Status:** A–E complete and evaluated (5 Dec 2026)
**Builds on:** [Stage 1, REALISTIC protocol](stage1_v2.md) (tuned gains, the best controller,
the test set) and [Stage 0](stage0.md) (environment, baseline)
**Code:** [`src/ppo_env.py`](../trossen_arm_mujoco/src/ppo_env.py) (environment, reward,
combinations; v2 mode), [`src/ppo_policy.py`](../trossen_arm_mujoco/src/ppo_policy.py) (asymmetric
actor-critic), [`scripts/stage2_v2.py`](../trossen_arm_mujoco/scripts/stage2_v2.py) (v2 settings on top of
[`scripts/stage2.py`](../trossen_arm_mujoco/scripts/stage2.py)),
[`scripts/stage2_v2_summary.py`](../trossen_arm_mujoco/scripts/stage2_v2_summary.py) (stored vs audited results)
**Data:** `results/stage2_v2/`

This is a standalone run of Stage 2 under the REALISTIC protocol: **PPO trains on the same
distribution the controllers were tuned on and everything is evaluated on, REALISTIC v2**. It is not
meant to be compared with the first run ([`stage2.md`](stage2.md), "v1"), and it uses none of v1's
results. Nothing from v1 is read or overwritten.

## Plan

### Stages

| Stage | What |
|---|---|
| 1 v2 | Tune and evaluate C0–C4 on REALISTIC v2 ([`stage1_v2.md`](stage1_v2.md)) |
| 2 v2 | Train 5 PPO combinations × 3 seeds on REALISTIC v2; evaluate on Stage 1 v2's test set; compare with the best v2 controller |
| 4, 5 | As in the v1 plan (sensor ablations on the winner, robustness by evaluation only), run on the v2 winner |

### The task

Unchanged: [`config/scoop_task.json`](../trossen_arm_mujoco/config/scoop_task.json), lift to 200 mm and
hold 1 s, for both training and evaluation.

### Combinations

The combinations are fixed in advance by role, not chosen from any result.

| | Combination | Base | Policy output |
|---|---|---|---|
| **A** | joint residual | C0, the scripted reference | residual on the joint setpoints |
| **B** | joint residual | C4, setpoint-offset force (v2-tuned gains) | residual on C4's setpoints |
| **C** | joint residual | C3, hybrid force/position (v2-tuned gains) | residual on C3's setpoints |
| **D** | Cartesian residual | through C1's DLS IK (v2-tuned gains) | ±10 mm, ±0.05 rad, turned into joint setpoints by C1 |
| **E** | full setpoints, no controller | warm-started by behaviour cloning of C0 | setpoints relative to the measured position |

**Why these:** A, B and C put the same residual on the three kinds of base: none, open-loop force and
closed-loop force. D tests a Cartesian action space through the plain IK. E tests replacing the
controller entirely.

**C2 is not a base.** C2 is admittance on top of C1: it moves the reference in response to the
measured force. A Cartesian residual on top of it would compete with the admittance loop for the same
target. C2 is still tuned and evaluated in Stage 1 v2, so it can be the best controller and set the bar.

**Actions** at 50 Hz, the same rate as C0–C4. Bounds (7 policy outputs in [−1, 1]):
- joint residuals (A, B, C): ±0.05 rad;
- Cartesian residual (D): ±10 mm and ±0.05 rad;
- no gripper residual for A–D: the gripper follows the base controller, as in C0–C4. The 7th action
  is ignored and not penalized;
- E: setpoints within ±0.1 rad of the measured joint positions and ±5 mm of the measured gripper
  position.

The actor's output layer starts at zero, so A–D begin exactly at their base controller.

### Observations: asymmetric actor-critic

Unchanged from the design. The critic is only used during training, so it may see anything the
simulator knows; the actor gets only signals the real arm has.

**Actor:** joint positions, velocities and tracking error; gripper position and gripper tracking
error; the force estimate at `ee_site` (effort signal, low-passed with τ = 50 ms, **with REALISTIC v2's
force-estimate error**); the fingertip hinge angle; sheet keypoints from the wrist camera with a
visibility flag; the reference setpoint (A–D only); the previous action, the phase one-hot and the
time left.

**Critic:** everything the actor gets, plus true per-finger contact forces and the fingertip–table
force, clean keypoints and hinge angle, the success-check quantities, and the episode's perturbation
values scaled to [−1, 1] over the REALISTIC v2 ranges.

**Sensing noise on the actor's inputs** (part of the observation model, not a world perturbation):
keypoints 2.5 mm Gaussian noise with dropout during the close, hinge angle 0.5°, edge pose 2 mm and 1°.

### Reward

Unchanged from the design, the same for every combination:

| Term | Value |
|---|---|
| Scooped, clamped, lifted off | +1 each, once |
| Hold succeeded | +5, end of episode |
| Sheet height | 10 · (γ·Φ(s′) − Φ(s)), Φ = sheet centroid height above the table, capped at 200 mm |
| Fingertip–table force | −0.002 per N above 5 N, per step |
| Residual size | −0.001 · Σ(res / bound)² |
| Residual rate | −0.001 · Σ(Δres / bound)² |
| Non-finger table contact, self-collision, instability | −5, ends the episode |
| Sheet dropped after lift-off | −3, ends the episode |

For E, "residual" is the deviation from C0's reference, as designed. Running out of time is a
truncation, not a termination.

### Randomization

**One distribution, no curriculum.** Every training episode draws its perturbations with the same
sampler and ranges as Stage 1 v2's tuning and test set: all REALISTIC v2 perturbations on, uniform
within their ranges ([`stage1_v2.md`](stage1_v2.md), Protocol). v1's MODERATE → TRAIN
curriculum, its widened TRAIN ranges and its partial (p = 0.7) and nominal episodes are not used.
Robustness beyond REALISTIC v2 is a Stage 5 question.

**Seeds** (all offset by 5,000,000 from v1, so no episode is shared):

| Use | Block |
|---|---|
| PPO training (one stream per environment and run seed) | 6,000,000 + |
| E's warm-start data | 6,500,000 + |
| Validation for early stopping | 7,000,000 – 7,000,049 |
| Test set (Stage 1 v2's) | 5,300,000 – 5,300,399 |
| One-at-a-time sweeps (Stage 1 v2's) | 5,200,000 + |

At evaluation, actions are deterministic (the mean), so a given seed, perturbation and policy always
give the same episode.

### PPO settings (fixed for all combinations, no tuning)

| Setting | Value |
|---|---|
| Parallel environments | 30 (`SubprocVecEnv`) |
| `n_steps` | 1024 (30,720 steps per update) |
| Minibatch | 2048 |
| Epochs | 5, with `target_kl` 0.02 |
| Learning rate | 3e-4 |
| Clip | 0.2 |
| γ, λ | 0.998, 0.95 |
| Networks | actor 2×128, critic 2×256 |
| Initial action noise | `log_std_init` −1.6 |
| Normalization | `VecNormalize` (observations and rewards) |
| **Seeds** | **3 per combination** |
| **Budget** | **3M steps per run**, continued to 5M only by the rule below |
| Validation | every 250k steps, 50 fixed REALISTIC v2 episodes, deterministic |
| Early stopping | after 3 validations without improvement, never before 2.5M; the best-validation checkpoint is the one evaluated |
| Checkpoints | every 250k steps |

**Continuation rule,** decided from each run's own validation curve: if a run reaches 3M and its best
validation came in one of its last two validations, it is resumed from its 3M checkpoint and trained up
to 5M with the same early stopping.

**Why 3 seeds × 3M rather than 2 × 5M:** the decision rule asks for consistency across seeds, and with
2 seeds a disagreement can't be resolved. With early stopping, a 5M cap is used only by runs still
improving, which the continuation rule covers. The compute is about the same (9M vs 10M steps per
combination).

### E: behaviour-cloning warm start

As designed: about 200 C0 episodes collected under REALISTIC v2 (seeds 6,500,000+), with about
0.01 rad action noise on the executed action and the clean reference as the label. E's actor does not
see the reference setpoint. Actor fitted by MSE, critic on the episodes' discounted returns, and
`VecNormalize` started from the data's statistics.

**Gate (revised 4 Dec, after the first attempt failed):** the cloned policy alone must reach at least
**90 % of C0's success on the same 50 REALISTIC v2 gate episodes** (seeds 6,510,000+). The original
gate (90 % absolute on REALISTIC v2) couldn't be met by any clone, since C0 itself succeeds only about
60 % on this distribution; v1's 90 % was on nominal episodes, where C0 succeeds 100 %. On the gate
episodes C0 succeeds 62 %, so the clone needs 56 %.

**DAgger** (Ross, Gordon & Bagnell, AISTATS 2011), chosen 4 Dec to close the gap between the clone and
its teacher: run the current clone (deterministic) on 100 new REALISTIC v2 episodes (seeds 6,600,000+),
label every state it visits with C0's action (the reference setpoint relative to the measured
position, the same label as the demonstrations), add these to the data, refit the actor and critic
from scratch, and check the gate. Up to 6 rounds (`stage2_v2.py dagger`, log
`results/stage2_v2/bc/dagger.jsonl`). E1–E3 start only after the gate passes.

### Run order

A1 B1 C1 D1 E1, then A2 B2 C2 D2 E2, then A3 B3 C3 D3 E3. (Run names share letters with controllers:
"run C1" is combination C, seed 1.) One driver script, resumable from checkpoints, with a done marker
per run and a lock file, as in v1.

**Time:** at about 560 steps/s, 15 runs of 2.5–3M steps take about 21–23 h, plus any continuations,
after Stage 1 v2 (about 2.5 h).

### Evaluation and decision

**Every policy:** its best-validation checkpoint on Stage 1 v2's test set (400 episodes, the same
seeds and perturbations as C0–C4), deterministic. Reported per seed and pooled over the 3 seeds:
success with 95 % Wilson intervals (scooped, clamped, lifted); paired McNemar tests against its base
controller and against the best v2 controller; peak fingertip–table force and grip; residual size and
smoothness; steps to 50 % and 80 % validation; learning curves with each reward term separately.

**The bar:** the best controller on Stage 1 v2's test set.

**Decision rule**, in order:
1. success on the test set, against the bar;
2. one-at-a-time tolerance at the edges of the REALISTIC v2 ranges;
3. peak force and smoothness, as tie-breakers.

A combination beats the bar only if its pooled success is higher with a paired p < 0.05 **and** at
least 2 of its 3 seeds are individually above the bar. If no combination beats the bar, that is the
result: the controller is the solution, and Stages 4–5 run on it.

**The winner's seeds:** the one-at-a-time sweeps of Stage 1 v2, for tolerance curves next to C0–C4.

### Before launching

1. Stage 1 v2 finished: tuned gains and the test set.
2. `ppo_env.py` v2 mode: the REALISTIC v2 sampler with no curriculum, the v2 combination table A–E,
   v2-tuned gains for every base, the critic's perturbation inputs over the v2 keys. v1's mode stays
   the default, so v1 results remain reproducible.
3. `stage2_v2.py`: v2 output folder, seeds, validation set, test set, 3 seeds, warm start for E.
4. Checks: v1 regression (v1 episodes reproduce exactly); zero residual reproduces the v2-tuned base
   controllers exactly (A, B, C, D); determinism; training episodes drawn from exactly the test
   distribution; E's gate.

## Process

**Checks before launch** (4 Dec): v1 regression 36/36 stored episodes identical; training and test
samplers draw the same distribution; determinism identical for A–E; zero residual reproduces the
Stage 1 v2 base controllers on 20 test episodes each (A–D, 80/80).

**E's warm start failed its gate (18:24).** 200 C0 episodes under REALISTIC v2, actor MSE 0.0010,
but the clone succeeds on only 10 of 50 REALISTIC v2 gate episodes (20 %). The gate as specified
(90 % on REALISTIC v2) can't be met: the teacher, C0, itself succeeds only 53 % in the collected
data and 59 % on the test set. v1's 90 % gate was on nominal episodes, where C0 succeeds 100 %.
The clone also falls well short of its teacher (20 % against about 55 %), which is a separate gap.
E is on hold until the gate and the warm start are decided.

**E's warm start with DAgger (18:37–19:12).** Gate revised to 90 % of C0's success on the same
episodes (C0: 31/50 = 62 %, so the clone needs 56 %).

| Round | Clone rollouts (the policy being corrected) | Labelled states | Actor MSE | Gate |
|---|---|---|---|---|
| 0 (C0 demonstrations) | — | 166k | 0.0010 | 20 % |
| 1 | 22 % | 250k | 0.0047 | 0 % |
| 2 | 0 % | 330k | 0.0070 | **76 % (pass)** |

The round-2 clone does better than its teacher on the gate episodes (76 % against 62 %, 50 episodes
each). A plausible reason: the DAgger labels point back to C0's plan from wherever the clone is, so the
clone acts as a feedback controller on the measured state, whereas C0 replays its plan open loop. This
hasn't been checked beyond the 50 gate episodes. E1–E3 are queued after the A–D chain
(`results/stage2_v2_chain_E.sh`, log `results/stage2_v2/train_E.log`).

**A–D launched 18:27** with `results/stage2_v2_chain_AD.sh` (queue A1 B1 C1 D1, A2 … D3, then
evaluation; log `results/stage2_v2/train.log`). E1–E3 follow once E's warm start passes.

**A–D training finished 5 Dec, 10:46.** Every run stopped early: 11 at 2.5M steps, and A3 at
2.75M. None needed continuing. Best validation success (50 episodes, stored checks):

| | Seed 1 | Seed 2 | Seed 3 |
|---|---|---|---|
| A | 0.90 | 0.94 | 0.88 |
| B | 0.90 | 0.94 | 0.92 |
| C | 0.92 | 0.88 | 0.92 |
| D | 0.82 | 0.92 | 0.86 |

**Stage 2 paused for the audit.** The automatic evaluation and E's queue were stopped. Stage 1 v2's
success checks were audited first (see [`stage1_v2.md`](stage1_v2.md), "Audit of the success
checks"). The evaluation then ran with that audit attached: `stage2_v2.py eval` scores every episode
with the stored checks and with the audit's labels in one pass.

Two checks passed before the evaluation:
- with the audit attached, policy episodes are identical (success, return, length);
- with zero residual, B and C get exactly Stage 1's audit labels for C4 and C3 (12/12).

**A–D evaluation:** 5 Dec, 12:08–14:12. One D3 episode (5300389) went numerically unstable and fails
under every scoring.

**E trained and evaluated after A–D:** 5 Dec, 14:44–19:37, from the DAgger round-2 clone
(`results/stage2_v2_chain_E.sh`, log `results/stage2_v2/train_E.log`). Each run stopped early at
2.5M steps after 1.4–1.5 h. The evaluation, with the audit attached, ran 19:06–19:37. Best
validation success (50 episodes, stored checks):

| | Seed 1 | Seed 2 | Seed 3 |
|---|---|---|---|
| E | 0.94 | 0.82 | 0.92 |

E1's validation success fell to 0.10 by its last validation, at 2.5M steps. Its best checkpoint is
the one evaluated, so the test result is not affected.

## Results

Each run's best-validation checkpoint on Stage 1 v2's 400-episode test set, deterministic. Pooled
over 3 seeds, that is 1,200 episodes per combination; paired tests compare the same episodes. Each
scoring has its own bar: the best controller under that scoring. Full table, with per-seed rates and
the tests against each base: `results/stage2_v2/eval_audited_summary.md`.

| Combination (base) | Stored (bar C3 92.0 %) | Audited, headline (bar C4 99.5 %) | Strict (bar C4 84.0 %) |
|---|---|---|---|
| A (C0) | 90.7 % (89.0 / 92.2 / 90.8) | 98.7 % | 77.8 % |
| B (C4) | 90.2 % (90.2 / 90.0 / 90.2) | 99.6 % | 83.2 % |
| C (C3) | 91.2 % (91.2 / 90.8 / 91.8) | 97.2 % | 74.3 % |
| D (C1) | 84.7 % (82.2 / 88.2 / 83.5) | 90.2 % | 64.4 % |
| E (C0) | 87.8 % (93.2 / 79.8 / 90.5) | 76.8 % (87.0 / 49.5 / 93.8) | 63.0 % (70.2 / 36.8 / 82.0) |

The per-seed rates in brackets are, in order, seed 1 / seed 2 / seed 3. E's base is C0, its
warm-start expert.

- **No combination beats the bar under any scoring, so the controller is the solution.** That is C4
  under the audit, or C3 under the stored checks.
  - Under the stored checks, A, B and C are within 2 points of C3, and none is significantly
    different (p ≥ 0.07).
  - Under the audit, B ties C4 at its own level (3 / 2 discordant episodes, p = 1). A, C and D are
    significantly below C4.
- **PPO lifts the weak bases to near the bar.** On the same episodes, audited:
  - A over C0: 413 episodes only A succeeds, 0 only C0.
  - D over C1: 353 to 3.

  So a residual policy recovers about 35 points that the position-only bases lose.
- **PPO adds little to the strong bases.**
  - B equals C4 under every scoring.
  - C is slightly above C3 under the audit (20 / 8, p = 0.04), but not under stored or strict
    (p ≥ 0.3).
- **Seeds are consistent for A, B and C, and spread for D** (82–88 % stored) **and E** (80–93 %
  stored, 50–94 % audited).
- **E, with no controller, is the weakest under the audit and the only combination the audit scores
  lower than the stored checks.** It beats C0 (audited 318 / 168, p = 1e-11) but is far below the
  bar under every scoring.
  - Under the stored checks E1 reaches 93.2 %, above C3, but E as a whole is significantly below C3
    (75 / 125, p = 0.0005).
  - E2 passes the stored checks in 149 episodes the audit fails. In 145 of them the audit finds the
    sheet only partly lifted: the policy keeps the stored lift check's 0.02 N grip while part of the
    sheet still touches the table in the hold. E1 has 42 such episodes and E3 19, mostly partly lifted (E1) or skewered (E3).
  - So without a controller's structure, PPO exploits the stored checks rather than learning the
    grasp. A–D, which keep their base controller, have at most 9 such episodes per run (0 for A and B).
- **Caveat: training used the stored checks.** The reward's scoop, clamp and success terms, and the
  validation that picked the checkpoints and stopped training, all used them. The policies were
  therefore trained against the same labelling errors the audit found, such as no credit for anchor
  pass-through grasps. They are scored here with the audit but were not trained with it. E2 shows
  what that can lead to.

## Commands

```bash
.venv/bin/python trossen_arm_mujoco/scripts/check_v1_regression.py   # v1 episodes still reproduce
S=trossen_arm_mujoco/scripts/stage2_v2.py
.venv/bin/python $S check                   # determinism for every combination
.venv/bin/python $S check_zero              # zero residual reproduces the Stage 1 v2 bases (after Stage 1 v2)
.venv/bin/python $S check_dist              # training draws come from exactly the test distribution
.venv/bin/python $S bc                      # E's warm start and gate
.venv/bin/python $S train                   # A1..E3, with continuation (resumes)
.venv/bin/python $S eval                    # every finished run on the test set, with the Stage 1 v2 audit
.venv/bin/python trossen_arm_mujoco/scripts/stage2_v2_summary.py   # stored / audited / strict table
```

**How v2 is selected in code:** `stage2_v2.py` sets `SCOOP_PROTOCOL=v2` before importing anything;
`ppo_env.py` then uses the v2 combination table, the Stage 1 v2 gains, the REALISTIC v2 sampler and
the v2 perturbation keys for the critic. Workers inherit the variable. Without it (`stage2.py`), v1
behaves exactly as before; `stage2.py`'s new hooks (`BC_COMBO`, `VAL_RANGES`, `EVAL_SETS`,
`CHECK_COMBOS`) default to v1's values.
