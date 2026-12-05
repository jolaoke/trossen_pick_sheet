# Stage 2, REALISTIC protocol (v2): PPO combinations A–E

**Branch:** `mj4` · **Protocol agreed:** 4 Dec 2026 · **Status:** running (A–D, then E)
**Builds on:** [Stage 1, REALISTIC protocol](stage1_v2.md) (tuned gains, the best controller,
the test set) and [Stage 0](stage0.md) (environment, baseline)
**Code (written, not yet run):** [`src/ppo_env.py`](../trossen_arm_mujoco/src/ppo_env.py) (environment, reward,
combinations; v2 mode), [`src/ppo_policy.py`](../trossen_arm_mujoco/src/ppo_policy.py) (asymmetric
actor-critic), [`scripts/stage2_v2.py`](../trossen_arm_mujoco/scripts/stage2_v2.py) (v2 settings on top of
[`scripts/stage2.py`](../trossen_arm_mujoco/scripts/stage2.py))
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

## Results

Not run yet.

## Commands

```bash
.venv/bin/python trossen_arm_mujoco/scripts/check_v1_regression.py   # v1 episodes still reproduce
S=trossen_arm_mujoco/scripts/stage2_v2.py
.venv/bin/python $S check                   # determinism for every combination
.venv/bin/python $S check_zero              # zero residual reproduces the Stage 1 v2 bases (after Stage 1 v2)
.venv/bin/python $S check_dist              # training draws come from exactly the test distribution
.venv/bin/python $S bc                      # E's warm start and gate
.venv/bin/python $S train                   # A1..E3, with continuation (resumes)
.venv/bin/python $S eval                    # every finished run on the test set
```

**How v2 is selected in code:** `stage2_v2.py` sets `SCOOP_PROTOCOL=v2` before importing anything;
`ppo_env.py` then uses the v2 combination table, the Stage 1 v2 gains, the REALISTIC v2 sampler and
the v2 perturbation keys for the critic. Workers inherit the variable. Without it (`stage2.py`), v1
behaves exactly as before; `stage2.py`'s new hooks (`BC_COMBO`, `VAL_RANGES`, `EVAL_SETS`,
`CHECK_COMBOS`) default to v1's values.
