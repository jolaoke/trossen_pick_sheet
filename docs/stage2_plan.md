# Stage 2 onward: PPO plan

**Branch:** `mj4` · **Agreed:** 3 Dec 2026 · **Replaces:** the full-scale design in
[`scoop_task_plan.md`](scoop_task_plan.md) §4.3–4.6 for this project's two-day deadline · **Builds
on:** [Stage 0](stage0.md) (environment, baseline, force estimate) and [Stage 1](stage1.md)
(controllers C0–C4, perturbation hooks, tuned gains)

This is the plan agreed before any PPO code was written. It records the decisions and the reasons
behind them; results go in a separate `stage2.md`.

## Stages

| Stage | What | Machine time |
|---|---|---|
| 2 | Train 4 PPO combinations × 2 seeds × 3M steps; evaluate; pick the winner | ~10.6 h training + ~1 h evaluation (overnight) |
| ~~3~~ | ~~Finalists at a longer budget~~: dropped (see [Why no Stage 3](#why-no-stage-3)) | — |
| 4 | Sensor ablations on the winner, at 2.5M | ~6.1 h (2 seeds) or ~3.1 h (1 seed), decided after Stage 2 |
| 5 | Robustness: evaluation only, no new training | ~1–2 h |

**Throughput, measured 4 Dec 2026:** 680 env steps/s with 30 environments, not the 1,470 assumed
from Stage 0. PPO updates take under 1 s per 30,720-step rollout; the rest is simulation. The
machine has 18 physical cores (36 threads), the 30 environments step in lockstep (each step waits
for the slowest, including one re-planning at reset, 0.17 s), and physics is about 70 % of a step.
The budget was cut from 5M to 3M steps per run so all 8 runs fit overnight.

## The task

Unchanged from Stage 1: [`config/scoop_task.json`](../trossen_arm_mujoco/config/scoop_task.json),
lift to 200 mm and hold 1 s, for both training and evaluation.

A shorter training task (150 mm, 0.5 s) was considered and rejected. Training on a shorter task
than the one evaluated would score the policy on states it never trained on. Shortening the task
itself would have meant re-running Stage 1's evaluations. Training on the full episode costs about
1.3 h more machine time in total and changes nothing in Stage 1.

## Combinations (Stage 2)

| | Combination | Policy output |
|---|---|---|
| A | I2 on C0 | joint-space residual on the scripted setpoints |
| B | I2 on C4, Stage 1's best controller (183/200 on `REALISTIC`, vs C3 143–154) | joint-space residual on C4's setpoints |
| C | I1 through C1 | Cartesian residual, turned into joint setpoints by C1's DLS IK |
| D | I5 | full joint setpoints (no controller), warm-started by behaviour cloning on C0 |

**Actions** run at **50 Hz**, the same rate as C0–C4. This keeps the comparison with the
controllers direct, and keeps the latency perturbation (counted in 50 Hz steps) meaning the same
thing. An earlier draft had a 25 Hz policy; it would halve the policy's decisions but not the
simulation cost (physics still runs at 2 ms).

**Action bounds**, fixed for all combinations (the policy outputs 7 values in [−1, 1]):
- joint residuals (A, B): ±0.05 rad, about twice the largest corrections the Stage 1 controllers
  make;
- Cartesian residual (C): ±10 mm and ±0.05 rad;
- no gripper residual for A–C: the gripper follows the base controller, as in C0–C4, so a PPO win
  can't come from a grip channel the controllers don't have (Stage 1 also found the closed command
  makes no difference from −0.5 to −4 mm). The 7th action is ignored and not penalized;
- D: setpoints within ±0.1 rad of the measured joint positions and ±5 mm of the measured gripper
  position (D has no reference to add a residual to).

The actor's output layer starts at zero, so A–C begin exactly at their base controller. Outputs are
clipped to the actuator ranges.

## Observations: asymmetric actor-critic

The critic is only used during training, so it may see anything the simulator knows. The actor
runs on the robot and gets only signals the real arm has.

**Actor (deployable):**
- joint positions, velocities and tracking error (setpoint − position);
- gripper position and gripper tracking error (the only proxy for grip force);
- the force estimate at `ee_site`, low-pass filtered (τ = 50 ms). It uses the **effort signal**
  (`force_signal="effort"`: the servo's `actuator_force`, like the real arm's effort reading), added
  in Stage 1's second run; on `REALISTIC` it gave C3 154/200 vs 143 with the tracking-error
  signal and left C4 unchanged;
- the fingertip hinge angle: the real fingertip is assumed to have a sensor; removing it is
  ablation 1;
- sheet keypoints from the wrist camera (mounted on top of the wrist), with a visibility flag;
- the reference setpoint for this step (A–C only; see D below), the previous action, the phase
  one-hot and the time left.

**Critic (privileged):** everything the actor gets, plus
- true per-finger contact forces (normal and tangential) and the fingertip–table force;
- clean sheet keypoints and hinge angle;
- the success-check quantities (tip under the sheet, clamp direction);
- the episode's perturbation values, scaled to [−1, 1] over the `TRAIN` range.

The actor's inputs all pass through `sense()` and the new sensing noise; the critic's are clean.

**Implementation:** SB3 has no asymmetric critic built in. The env returns a Dict observation with
`actor` and `critic` keys, and a small custom policy sends each key to its own network.

## Reward (tentative baseline)

Designed so a clean success scores about +9 and an early failure about −5, with shaping penalties
around 1–2 per episode, so they guide the policy without outweighing success.

| Term | Value | Shape and reason |
|---|---|---|
| Scooped | +1 once | the task's scooped check |
| Clamped | +1 once | the task's clamped check |
| Lifted off | +1 once | every sheet vertex > 5 mm above the table |
| Hold succeeded | +5, end of episode | the task's lifted check (both fingers ≥ 0.02 N through the 1 s hold) |
| Sheet height | 10 · (γ·Φ(s′) − Φ(s)), Φ = sheet centroid height above the table, capped at 200 mm | potential-based: +2 over the full lift, and it provably doesn't change which policy is optimal |
| Fingertip–table force | −0.002 per N above 5 N, per step | linear above a threshold: the press needed for the scoop is free; the baseline's 8.3 N peak costs about −1 per episode |
| Residual size | −0.001 · Σ(res / bound)² | quadratic: small corrections are nearly free |
| Residual rate | −0.001 · Σ(Δres / bound)² | quadratic, on the residual, not the setpoint (the reference itself moves at up to 1.37 rad/s). Was −0.01: the sanity run showed it cost −4.6 per episode, mostly by charging PPO's exploration noise |
| Non-finger table contact, self-collision, instability | −5, ends the episode | |
| Sheet dropped after lift-off | −3, ends the episode | |

No inverse (1/x) terms: they blow up near zero and destabilize the value targets.

For D, "residual" means the deviation from the reference trajectory, which D doesn't have to follow.
Running out of time is a truncation, not a termination, so PPO bootstraps the value there.

Expected returns: clean success about +9; scoops then drops about 0; misses the scoop about 0 to −1;
hits the table about −5.

**Check before launch:** a 200k-step sanity run on one combination, logging every term separately.
If a weight is clearly wrong, it's fixed once for all combinations. This is a bug check, not
tuning.

**Sanity run (A, 200k steps):** milestones +6.4 → +7.1, height +0.9, force −0.05, residual −0.24,
rate −4.8 → −4.5 per episode. The rate weight was lowered to 0.001 for all combinations. The force
penalty is smaller than estimated (the fingertip–table force exceeds 5 N only briefly), so it
won't push much toward gentler pressing.

## Randomization

### The three ranges

All 14 Stage 1 perturbations (`PERTURB_KEYS` in `scoop_env.py`), with ranges from `stage1.py`:

| Set | Used for | Idea |
|---|---|---|
| `MODERATE` | Stage 1 gain tuning; start of PPO's curriculum | small, everyday deviations: hard enough to separate good gains from bad, not so hard that everything fails |
| `REALISTIC` | **evaluation of everything** (C0–C4 and every PPO policy, same seeds) | best guess of how far the real setup could differ from the model; the headline numbers |
| `TRAIN` | end of PPO's curriculum | about 1.3× `REALISTIC` around nominal, so the real robot's unknown values sit inside the training range, not at its edge |

`TRAIN` was set from Stage 1's one-at-a-time tolerances (agreed 3 Dec 2026): 1.3× each
`REALISTIC` range around nominal, cut back wherever even the best controller drops below about
10 %. It shouldn't extend into conditions where nothing can succeed; those only add noise to
training.

| Perturbation | Nominal | `REALISTIC` | `TRAIN` |
|---|---|---|---|
| Table height | 0 | ±3 mm | ±3.9 mm |
| Aiming error | 0 | ±5 mm | ±6.5 mm |
| Hinge stiffness | ×1 | ×1–2 | ×1–2.3 |
| Fingertip–table friction | 0.3 | 0.2–0.6 | 0.17–0.69 |
| Paper–table friction | 0.4 | 0.2–0.6 | 0.14–0.66 |
| Finger–paper friction | 0.4 | 0.2–0.6 | 0.2–0.6 (not widened: every controller fails at 0.15; above 0.6 untested) |
| Sheet stiffness | 4 GPa | 2–6 GPa | 1.4–6.6 GPa |
| Servo kp | ×1 | ±30 % | ±39 % |
| Joint friction loss | 0.1 N·m | 0.05–0.2 | 0.035–0.23 N·m |
| Joint noise | 0 | 0.5 mrad | 0–0.65 mrad |
| Latency | 0 | 1–3 steps | 0–4 steps |
| Gripper closed command | −2 mm | −3 to −1 mm | −3.3 to −0.7 mm |
| Sheet nudge | 0 | 0–4 mm | 0–5.2 mm |
| Push during lift | 0 | 2–5 N | 0–6.5 N |

Only three perturbations cause failures on their own in Stage 1: table height (lower), finger–paper
friction (both directions) and, for C3 on the tracking-error signal, servo kp. The rest matter
only in combination. Evaluation stays on `REALISTIC`, because
`TRAIN` deliberately exaggerates; the exaggerated cases belong in Stage 5.

**Fairness note.** The controllers' gains were tuned on `MODERATE`, while PPO trains up to `TRAIN`.
Training on a distribution is PPO's form of tuning and both are scored on the same `REALISTIC` set,
so this is acceptable. If PPO wins only narrowly, re-run the controllers' final tuning round on
`REALISTIC` (50 episodes × top settings, a few minutes) before drawing conclusions.

### Training wrapper

SB3 resets environments without `options`, so a Gymnasium wrapper samples the perturbations and
passes them to `reset(options={"perturb": ...})`:
- each perturbation is on with probability 0.7, independently, so the policy sees single effects
  and combinations;
- about 10 % of episodes stay nominal;
- values are uniform within the current range; latency is a whole number of steps.

**Curriculum:** the range scale steps from `MODERATE` to `TRAIN` in three steps, each when rolling
success over the last 200 episodes reaches 80 %. A callback sets it on every environment. This is
a stripped-down form of automatic domain randomization. If the policy learns fine at full width
from the start, the curriculum can be dropped.

### New sensing randomization

Stage 1 already covers joint noise and latency. Added for PPO:
- keypoints: about 2–3 mm Gaussian noise, plus dropout during the close, when the fingers and the
  rising sheet block the camera; dropped keypoints hold their last value and the visibility flag
  turns off;
- hinge angle: about 0.5° noise, plus the switch that removes it for ablation 1.

### Seeds

Training seeds come from their own block (1,000,000 and up, one stream per environment), so
training never sees an evaluation episode. Evaluation reuses Stage 1's seeds and `sample_perturb`
(`combined` = 300,000, `oat` = 200,000) with deterministic actions, so PPO is scored on exactly the
same episodes as C0–C4.

### Does PPO behave differently on identical conditions?

During training, yes, on purpose: actions are sampled from a Gaussian, which is PPO's exploration.
At evaluation, no: actions are the mean (`deterministic=True`), and MuJoCo is deterministic, so a
given seed, perturbation and policy always give the same episode. The policy reacts to what it
observes, not to the hidden perturbation values: a stiffer hinge shows up as a smaller hinge angle
for the same press.

## PPO settings (fixed for all combinations, no tuning)

| Setting | Value | Reason |
|---|---|---|
| Parallel environments | 30 (`SubprocVecEnv`) | one per core |
| `n_steps` | 1024 (30,720 steps per update, ~37 episodes) | GAE bootstraps across episode boundaries |
| Minibatch | 2048 | fewer, larger gradient steps |
| Epochs | 5, with `target_kl` 0.02 | stops an update early if the policy moves too far |
| Learning rate | 3e-4 | |
| Clip | 0.2 | |
| γ | **0.998** | an episode is 839 steps; with 0.99 the +5 hold bonus is worth 0.4 % of itself by the time the policy acts in the close; 0.998 keeps about a third |
| λ | 0.95 | |
| Networks | actor 2×128, critic 2×256 | the critic has more inputs |
| Initial action noise | `log_std_init` −1.6 (std ≈ 0.2 of the bound) | **the most important setting**: default noise (std 1) would break the baseline's grasp in the first episodes and waste the budget relearning it |
| Normalization | `VecNormalize` (observations and rewards) | |
| Budget | 3M steps per run (~3,600 episodes) | cut from 5M to fit the measured throughput |
| In-training evaluation | every 250k steps, 50 fixed validation episodes on `REALISTIC` ranges (seeds from 2,000,000, separate from the test seeds), deterministic | early stop after 3 evaluations without improvement, never before 2.5M; the best-validation checkpoint is the one evaluated |

No hyperparameter tuning per combination: it would use up the budget and mix how good a
combination is with how well it was tuned. Caveat: C0–C4 had their gains tuned in Stage 1. If the
winner trails the best controller by only a few points, one small sweep (learning rate × initial
noise, 4 runs, about 2 h) on that combination is justified before calling it.

## D: behaviour-cloning warm start

D starts from random actions and wouldn't learn the scoop in 5M steps. It's warm-started from C0, the
same baseline as A, so D shows what a policy does when it replaces the controller entirely.

1. **Collect** about 200 episodes with `reference_action()`, under the training randomization and
   training seeds. Record the actor observation, the critic observation and the reference setpoint
   as the label. About 2 minutes on 30 cores, about 170,000 samples.
2. **Add small action noise while collecting** (about 0.01 rad on the executed action), keeping the
   clean reference as the label. A policy that only copies perfect demonstrations drifts once its
   own errors push it off-track; because setpoints are absolute, a clean label from an off-track
   state points back to the plan.
3. **D's actor doesn't see the reference setpoint.** Otherwise cloning would learn to copy one input
   to the output, and D would be a residual policy in disguise, nearly the same as A.
4. **Fit** the actor by mean-squared error on normalized actions. Fit the critic on the discounted
   returns of the same episodes, so PPO's first updates don't start from a random critic and undo
   the clone. Use the data's observation statistics as `VecNormalize`'s starting values.
   `log_std_init` −1.6 as for the others.
5. **Gate:** the cloned policy alone must succeed in at least 90 % of 50 nominal episodes before PPO
   starts; otherwise add data or a larger network.

## Running overnight

The runs don't use Claude usage limits: PPO is ordinary local Python. They're launched from the
Claude session (the computer stays awake) and checked once an hour to catch failures.

- **One driver script, one queue:** the 8 runs, then the evaluations.
- **Checkpoints every 250k steps:** model, optimizer state, `VecNormalize` statistics, curriculum
  level and step count, written to a temporary file and renamed into place. A resumed run uses a new
  environment seed stream, so it never replays episodes. A crash loses at most about 6 minutes.
- **Resumable:** each finished run leaves a "done" marker. Re-running the same command skips
  finished runs, resumes the interrupted one from its last checkpoint and continues the queue. A
  lock file stops a second copy.
- **Status on disk:** logs, learning curves and results in `results/stage2/`, plus a one-line status
  file (current run, step, latest evaluation success).

## Stage 2 evaluation and decision

**All 8 policies:** combined `REALISTIC` and `MODERATE` sets (200 episodes each, deterministic,
Stage 1's seeds), compared with C0–C4. Reported per seed and pooled:
- success, split into scooped, clamped and lifted;
- peak fingertip–table force, grip on the weaker finger;
- residual size and smoothness;
- sample efficiency (steps to 50 % and 80 % success);
- learning curves with each reward term logged separately.

**The winner's 2 seeds:** the full one-at-a-time sweeps (14 perturbations, 87 levels, 20 seeds per
level, about 35 min), for tolerance curves next to C0–C4. If the top two can't be separated, both.

**Decision rule**, in order:
1. success on `REALISTIC`, against the best non-PPO controller;
2. success at the edges of the `TRAIN` range;
3. peak force and smoothness, as tie-breakers.

A difference counts only if it's consistent across both seeds and the 95 % bootstrap intervals
over episodes separate. Two seeds aren't enough for the IQM statistics `scoop_task_plan.md` calls
for; the write-up says so.

If no PPO combination beats the best Stage 1 controller on `REALISTIC`, that is the result: the
controller is the solution, and Stages 4–5 run on it instead (the ablations become sensing tests for
that controller).

If the winner's evaluation success is still rising at 5M, it can be continued from its checkpoint
(about 1.1 h per 3M steps per seed). A third seed for the winner is optional (about 1.7 h).

### Why no Stage 3

The original plan screened at a short budget, then trained the top combinations longer. With a
single finalist, that stage only measures the winner more carefully; it can't change the choice. A
short screening budget also favours combinations that learn fast (the residuals start at the
baseline; D may need longer). Training all four to 5M costs about the same as screening at 2.5M and
continuing the top two to 8M (40M vs 42M steps), gives every combination the same budget, and
needs no rule for how many go forward.

## Stage 4: sensor ablations on the winner

Each ablation removes one input from the **actor only**. The critic keeps everything; any
controller underneath keeps its own sensing. They answer hardware questions for the real arm.

| # | Removed from the actor | Question |
|---|---|---|
| 1 | Fingertip hinge angle | Does the real fingertip need a sensor? |
| 2 | Tracking-error force estimate | Does the policy need it? (The real servo may have integral action, which would hide steady contact forces.) |
| 3 | Keypoints over time, keeping only the edge pose from reset | Does the camera need to track the sheet during the grasp, or only locate it once? |
| 4 | Hinge angle and force estimate together | Only if 1 and 2 each show little effect: both mostly reflect how hard the fingertip presses (the hinge is a spring), so each may cover for the other |

**Two ways to remove an input:**
- **Retrain without it** (2 seeds): is the sensor needed at all?
- **Remove it at test time** from the trained winner (frozen at its last value or its average): does
  the policy rely on it, and what happens if the sensor fails on the robot? Evaluation only, a few
  minutes.

A large drop at test time but little after retraining means the winner uses the sensor but doesn't
need it.

**Evaluation:** combined `REALISTIC`, plus targeted one-at-a-time sweeps where each input should
matter most:
- hinge angle: hinge stiffness, table height;
- force estimate: table height, servo kp, joint friction;
- keypoints: aiming error, sheet nudge, paper–table friction.

Same significance rule as Stage 2.

**Budget: open.**

| Budget | Ablations 1–3 | Compared with | Trade-off |
|---|---|---|---|
| 2.5M | ~3.1 h | the winner's 2.5M checkpoint | a policy may not have learned to use a sensor yet; a small effect means "not needed at this level of training" |
| 5M | ~6.3 h | the 5M winner, the reported policy | 3 h more |

Ablation 4 adds about 1 h (2.5M) or 2 h (5M). Checkpoints every 500k steps keep the 2.5M
comparison available either way.

Dropped from the original Stage 4 for time: action representation, policy rate and I3 variable
impedance (each needs new interface code); reward shaping vs sparse + demos and curriculum on/off
are optional extras (about 1 h each at 2.5M).

## Stage 5: robustness

Evaluation only, on the final configuration (the Stage 2 winner, with only the inputs Stage 4 showed
are needed):
- widened randomization (`TRAIN` and beyond);
- a second sheet bending stiffness;
- added latency and sensing noise.

Keep only components that help under these conditions, not just in the nominal case.

## Before launching Stage 2

1. ~~Stage 1 session reports; choose B's controller and set `TRAIN` from the tolerances.~~ Done:
   B = C4, `TRAIN` above.
2. `ScoopEnv`: Dict actor/critic observation, reward, new sensing hooks; randomization wrapper and
   curriculum callback.
3. Install gymnasium, stable-baselines3 and torch.
4. Training/evaluation driver with checkpoints, resume and status file.
5. D's warm start and its gate.
6. Reward sanity run (200k steps) and timing test (5 minutes).

## Open decisions

- Stage 4 budget: 2.5M or 5M.
- Reward weights are a first guess; confirmed or fixed by the sanity run.

## Launch (4 Dec 2026, ~00:40)

- D's warm start redone with the final reward: actor MSE 0.0013, gate 50/50.
- Code state recorded in `results/stage2/code_snapshot/` (HEAD, diff of tracked files, the new
  files, installed packages), since the Stage 2 code isn't committed yet.
- `results/stage2_chain.sh` runs the queue and then the evaluation; re-running it resumes. Log:
  `results/stage2/train.log`; progress: `results/stage2/status.json`.

## B′: residual on the retuned C3 (added 4 Dec, ~08:45)

**On hold (08:55):** the queue was stopped before E1 started. First comes the tracking-error
retune on REALISTIC (`results/stage1_error_retune/`), the fourth cell of the signal × ranges design,
in case it changes which C3 gains E should use. To queue E again, rerun `results/stage2_bprime.sh`.
**Result (10:40):** it doesn't change them. Tuned on REALISTIC, C3 picks the same gains on both
signals (9 N, damping 300, from the close), so E's base stays as above.

Added after the C3/C4 retune (`docs/stage1.md`, addendum), in which C3 retuned on REALISTIC with
the effort signal beat C4 by about 4 points. B′ asks whether a better base controller gives a
better PPO policy. B itself is unchanged.

- Combination `E` in `ppo_env.py`: the same as B (joint residual ±0.05 rad, no gripper residual,
  same observation, reward, TRAIN ranges, curriculum, PPO settings and early stopping), with C3 at
  its retuned gains (F_n* 9 N, damping 300, from the close; `results/stage1_effort_retune/tuned_gains.json`).
- Runs E1 and E2 use the same seeds as B1 and B2 (policy initialization and environment streams).
- Fair to compare with B: B's C4 (Stage 1 gains) tied for first when C4 was retuned on REALISTIC,
  so both bases are what realistic tuning selects. The only intended difference is the base controller.
- Check before launch: E with zero residual reproduced 18 retuned-C3 episodes exactly (6 failures,
  12 successes; success, checks and peak fingertip force).
- The change to `ppo_env.py` only adds code, so A–D behave the same. It is recorded in
  `results/stage2/code_snapshot_E/`.
- `results/stage2_bprime.sh` waits for `stage2_chain.sh` (training A1–D2 and its evaluation) to
  exit, then trains E1 and E2 and evaluates them on the same combined sets. Log:
  `results/stage2/bprime.log`.
