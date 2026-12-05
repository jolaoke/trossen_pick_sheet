# Chat summary: Stage 1 v2 presentation help and success-check audit

Branch `mj4`, 5 Dec 2026. Nothing from this chat is committed yet.

## 1. Presentation help (done)

From `docs/stage1_v2.md`, I explained the material for a class presentation:
- how controllers are tuned and evaluated;
- perturbation timing: all 10 REALISTIC v2 perturbations are drawn once at reset and stay fixed for the episode;
- each controller's command equation and where its gain grid comes from (`GRIDS` in `trossen_arm_mujoco/scripts/stage1.py`);
- the ranking method;
- the one-at-a-time stress test;
- a pasteable perturbation table;
- a breakdown of the Stage 2 PPO evaluation, in prose because the user asked for no table;
- a results breakdown, with a short slide table.

## 2. Failure videos

`trossen_arm_mujoco/scripts/stage1_v2_videos.py` renders each controller's most common failure mode on the test set. It picks the episode nearest the median perturbation of that mode. Each video shows a wide view and a side-on close-up at half speed. Output goes to `docs/figures/stage1_v2/videos/`:
- `C0/C1/C2_failure_lifted_clamped.mp4` (shared seed 5300312);
- `C3_failure_clamped.mp4` (5300164);
- `C4_failure_clamped.mp4` (5300019);
- `C4_failure_scooped.mp4` (5300300).

## 3. What the videos showed: the success checks mislabel episodes

The user watched the videos and saw two problems.
- **C0–C2:** the scoop slides over the *top* of the sheet, yet the checks credit a scoop.
- **C3/C4:** the "failures" look like real scoops and clamps, and the rigid anchor finger pokes through the sheet.

**Causes:**
- **False scoops.** The scoop check is "tip force > 5 mN with contact normal z < −0.3 for ≥ 0.05 s". When the tip penetrates past the sheet's mid-plane, the contact normal flips, so a tip pressing down through the top reads as "under the sheet". This produces false scoops in C0–C2.
- **Hard thresholds.** These produce false negatives. For example, C4 5300300 has its tip genuinely under the sheet, but the force stays below 5 mN.
- **Anchor pass-through.** The anchor fingertip (left finger box, geom 39) passes through the sheet interior during the *close*, not on landing (4.9–5.6 s). Contact depth stays ≤ 0.5 mm, so a depth-based check misses it.
  - It is a contact-model limitation (flex radius 1 mm, 14.3 mm mesh): halving the timestep to 1 ms changes nothing.
  - In C3 5300164 the anchor comes back to the top at 8.0 s, and the final grasp is a normal clamp.
  - In C4 5300019 it stays through, but the gripper still clamps the sheet.

**Consequences.**
- Stage 1 numbers can be re-scored offline by replaying the stored seeds.
- Stage 2 PPO used the same flawed checks in its reward, and there is no time to retrain it. Its evaluations can still be re-scored with the audited checks.
- Policy E is the most exposed because of its DAgger gate.

## 4. Audit design (`trossen_arm_mujoco/scripts/stage1_v2_audit.py`)

The audit replays every test episode (5 controllers × 400 seeds, 5,300,000–5,300,399). It asserts that each replay reproduces the stored checks, then re-scores the episode with geometric checks computed from the sheet mesh.

**Scooped.** The tip geom must be geometrically under the sheet (by more than a depth threshold) for at least the time threshold. It must not have got there by passing through the sheet.

**Clamped.** For the fraction of the hold, the fingers are on opposite sides of the sheet:
- per contact, side = sign((geom centre − triangle centroid) · top-face normal);
- the left side's median is ≥ +0.6 and the right side's median is ≤ −0.6.

**Lifted.** All of the following must hold during the hold:
- the sheet rises above the table;
- the sheet has no table contact;
- the sheet stays with the end-effector;
- the sheet is held by the fingers, not the housing.

**Also flagged:**
- skewering;
- finger–table, sheet–table and finger–sheet penetration maxima;
- housing–sheet force.

**Pass-through detector.**
- Tracks the signed height of each fingertip geom (anchor 39, tip 31–34) above the nearest triangle.
- A crossing is a sign change between steps that meets four conditions:
  - both heights are < 2 mm;
  - the projection falls inside the triangle;
  - the point is more than 3 mm from the sheet edge in the rest shape;
  - the geom ends up away from its first-contact ("home") side.
- The geom must then reach a depth ≥ 1 mm on the new side.

**Scoring rule.** This was decided with the user *before* the audit ran, and is recorded in the script docstring.
- **Headline success.** An anchor pass-through counts as a success when everything else succeeds and the right finger is on the underside. The user's argument: with real paper, the anchor would have stayed on top and kept pinning the sheet, so the grasp would most likely still form. Caveats:
  - Under position control, the force would rise rather than equal the finger's weight.
  - C3's force estimate, and so its trajectory, would differ.
  - So success is the likely real outcome, not a certain one.
- **Strict success.** Any anchor pass-through fails.
- **Tip pass-through never counts as a scoop.** So the C0–C2 failures do not depend on this rule: their realistic counterfactual is "no scoop".

**Report** (`report` command):
- **Per controller:**
  - stored vs audited success rate, with Wilson intervals;
  - the range over 243 threshold combinations;
  - the strict count and its range;
  - per-check confusion counts.
- **Comparisons:**
  - exact McNemar on the pairs C3–C4, C3–C1, C4–C1, C1–C0 and C2–C0, for both headline and strict;
  - a flag for whether the headline and strict rankings agree.
- **Extra breakdowns:**
  - disagreement rate by perturbation tercile;
  - violation maxima.

**Blind clips** (`clips --n 8`). About 40 shuffled, neutrally named clips with three close views, for the user to label by hand. They include stratified disagreements, ambiguous cases and agreements. The answer key is in `clips_key.json`.

**Pilot on 6 episodes.** Every replay reproduced its stored checks.

| Episode | Stored | Audit headline | Audit strict | Note |
|---|---|---|---|---|
| C0 5300312 | fail | fail | fail | false scoop removed |
| C0 5300012 | success | success | success | |
| C3 5300000 | success | success | success | |
| C4 5300300 | fail | success | success | tip under the sheet, < 5 mN |
| C4 5300019 | fail | success | fail | anchor through at 5.56 s, 2.6 mm |
| C3 5300164 | fail | success | fail | anchor through at 5.28 s, returns at 8.0 s |

## 5. Run plan and status

**User's instruction:**
- After all A–D seeds of Stage 2 finish training, pause Stage 2.
- Run the audit and present the results.
- Email moke@umass.edu and ctsien@umass.edu when the audit starts and when it finishes.
- If the audit finished before 8 am, automatically rerun the Stage 1 evaluations and then the Stage 2 A–D evaluations.
  - It did not finish before 8 am, so reruns wait for the user.

**Status:**
- Stage 2 A–D training finished at 10:46 on 5 Dec. All 12 runs (A1–D3) are done, with best validation success 0.86–0.92.
- E training and all evaluations are paused. The chain wrappers that would have started them automatically were killed.
- The "audit started" email was sent at about 10:50.
- The full audit (`stage1_v2_audit.py run --workers 24`) ran in 50 min and finished at 11:38. All 2,000 replays reproduced their stored checks.
- `report` and `clips --n 8` (40 blind clips) are done. The "audit finished" email was sent at 11:47; its body says 12:40, which is a typo.

### Audit results

| | Stored | Audited (headline) | Strict (any pass-through fails) | Range over 243 threshold settings |
|---|---|---|---|---|
| C0 | 59.2 % | 64.2 % | 47.0 % | 58.2–64.8 % |
| C1 | 62.8 % | 61.0 % | 44.0 % | 53.0–64.8 % |
| C2 | 61.0 % | 62.0 % | 42.2 % | 53.2–64.2 % |
| C3 | 92.0 % | 96.2 % | 75.2 % | 79.0–98.0 % |
| C4 | 90.2 % | 99.5 % | 84.0 % | 87.2–99.5 % |

**C4 now beats C3.** The stored labels had C3 ahead. Under the audit, C4 is ahead and the difference is significant under both counts (exact McNemar):
- headline: 13 episodes only C4 passes vs 0 only C3 passes, p = 0.0002;
- strict: 51 vs 16, p = 2e-5.

The stored labels marked 37 good C4 grasps as failures:
- 20 where the tip was under the sheet but the force stayed below 5 mN;
- 17 anchor pass-through grasps.

**C3 and C4 are far ahead of C0–C2** under every variant (p < 1e-26).

**C0–C2 false scoops are real.** 84–94 episodes per controller had a stored scoop that the audit did not confirm. Nearly all of those episodes also fail the clamp or lift check, so the success rates barely move.

**The order among C0–C2 is not stable.** Headline: C0 > C2 > C1. Strict: C0 > C1 > C2. The report flags this as "DIFFERENT"; it is the only ranking change.

**Anchor pass-through is common:** it happens in 62–85 episodes per controller (16–21 %). This is why the strict counts are lower.

**Post-run correction.** `via_through` (underside contact beginning within 0.2 s of a deep tip contact) was dropped from the scoop check. In 8 of 8 visually reviewed episodes it was the sheet's edge riding up over the tip wedge, not a pass-through. It is still reported in the report's "Edge entry" column. Before the fix, C0–C2 read 52–54 %, with the same ordering of C4/C3 over C0–C2. `load()` now recomputes `geo` from the stored audit data, and `clips_key.json` was updated to match.

**Remaining audit bias.** Two checks may make the audit undercount C0–C3:
- the 1.5 mm skewer threshold flags firm clamps, since depth is 0 at 2 mm;
- the 0.05 s minimum underside time rejects short scoops.

Hold frames of 3 such C1 episodes show the sheet held in the grasp. Using a 2 mm skewer threshold and no minimum underside time gives C0 260, C1 263, C2 261, C3 392 and C4 398 out of 400. The ranking of C3/C4 over C0–C2 is unchanged.

### Stage 2 A–D evaluations, with the audit attached (done 5 Dec, 14:12)

`stage2_v2.py` now attaches the Stage 1 audit to every evaluation episode (`_episode_audited`, `run_eval`). Results go to `results/stage2_v2/<run>/eval_best_combined_realistic.audited.jsonl`.

Checks before launch:
- with the audit attached, policy episodes were identical;
- with zero residual, B and C gave the same audit labels as Stage 1's C4 and C3 (12/12).

Summary: `results/stage2_v2/eval_audited_summary.md`, made by a scratchpad script (`s2_summary.py`).

Pooled success, best-validation checkpoint, 3 seeds × 400 episodes:

| Combination (base) | Stored (bar C3 92.0 %) | Audited (bar C4 99.5 %) | Strict (bar C4 84.0 %) |
|---|---|---|---|
| A (C0) | 90.7 % | 98.7 % | 77.8 % |
| B (C4) | 90.2 % | 99.6 % | 83.2 % |
| C (C3) | 91.2 % | 97.2 % | 74.3 % |
| D (C1) | 84.7 % | 90.2 % | 64.4 % |

- **No combination beats the bar under any scoring.** The controller is the solution.
- **PPO greatly improves the weak bases**, C0 and C1, but adds nothing over C4.
- One D3 episode (5300389) went numerically unstable and is a failure under all three scorings.
- The "evaluations finished" email was sent at about 14:15.

## 6. Open follow-ups (need the user's go-ahead)

- Write the Stage 1 audit and Stage 2 results into `docs/stage1_v2.md` and `docs/stage2_v2.md`.
- Re-score Policy E's DAgger gate episodes, and audit the Stage 2 evaluations.
- The user labels the blind clips (`results/stage1_v2/audit/clips/labels.csv`) to measure how accurate the audit itself is.
- Commit the new scripts (`stage1_v2_audit.py`, `stage1_v2_videos.py`) and the results.

## Key files

- `trossen_arm_mujoco/scoop_env.py`: the stored success checks (`_substep_metrics` and `_final`).
- `trossen_arm_mujoco/src/ppo_env.py` `_reward`: the PPO reward, which uses the same checks.
- `trossen_arm_mujoco/src/scoop_planner.py` `contact_detail`: geom groups.
- `trossen_arm_mujoco/scripts/stage1_v2_audit.py`: the audit, with `run`, `report` and `clips` commands.
- `results/stage1_v2/audit/`: `audit.jsonl`, `report.md`, `report.json`, `clips/`, `clips_key.json`.
