# Literature: controllers C0–C4 and the perturbation set

Summary of a literature search (2026-12-04) for the scoop task's controllers (`docs/scoop_task_plan.md`
§4.2) and the Stage 1 perturbations (`docs/stage1.md`). The search was restricted to thin,
deformable object manipulation (sheets, paper, cloth, film) and thin flat objects on a table.

**Verification key:** ✓ = title and venue confirmed by web search; **full text** = evaluation
section read; **(mem)** = from model memory, not yet verified. Papers that could not be read in full
are listed at the end.

## 1. Citations per controller

| ID | Controller | Citation | Fit to the controller | Status |
|---|---|---|---|---|
| C0 | Policy outputs q / Δq | Matas, James, Davison, "Sim-to-Real Reinforcement Learning for Deformable Object Manipulation," CoRL 2018 (PMLR 87), arXiv:1806.07851 | Cloth, sim-to-real with domain randomisation. Action is actually a **Cartesian end-effector velocity** plus gripper velocity (Sec. 5.1), so it is closer to C1 than to C0 | ✓ full text |
| C0 | | Zhao et al., "ALOHA Unleashed: A Simple Recipe for Robot Dexterity," CoRL 2024 (PMLR 270), arXiv:2410.13126 | **Absolute joint positions** on ViperX arms (Trossen family); shirt hanging. Imitation, not RL | ✓ full text |
| C0 | | Jangir, Alenyà, Torras, "Dynamic Cloth Manipulation with Deep Reinforcement Learning," ICRA 2020, pp. 4630–4636, arXiv:1910.14475 | Napkin folding in SOFA. Action is a **Cartesian target velocity** (x, y, z) plus a boolean grip, so also closer to C1. Sim only | ✓ full text |
| C1 | Cartesian DLS diff. IK | Berenson, "Manipulation of Deformable Objects Without Modeling and Simulating Deformation," IROS 2013 | Jacobian approximation for cloth/rope, Cartesian velocities | (mem), PDF blocked |
| C1 | | Navarro-Alarcon et al., "Automatic 3-D Manipulation of Soft Objects by Robotic Arms With an Adaptive Deformation Model," IEEE T-RO 2016 | Jacobian-based Cartesian velocity servoing | (mem) |
| C1 | | Elbrechter, Haschke, Ritter, "Bi-Manual Robotic Paper Manipulation Based on Real-Time Marker Tracking and Physical Modelling," IROS 2011, pp. 1427–1432 | Paper sheets, tracking-driven control | ✓ abstract only |
| C1 | | Namiki, Yokosawa, "Robotic Origami Folding with Dynamic Motion Primitives," IROS 2015, pp. 5623–5628 | Paper folding with task-frame primitives, vision/force | ✓ abstract only |
| C2 | Cartesian admittance | Kruse, Radke, Wen, "Collaborative Human-Robot Manipulation of Highly Deformable Materials," ICRA 2015, pp. 3782–3787 | Force-compliant control of a fabric sheet (Baxter), force + vision hybrid | ✓ full text |
| C2 | | Sirintuna, Giammarino, Ajoudani, "An Object Deformation-Agnostic Framework for Human-Robot Collaborative Transportation," arXiv:2207.13427 (submitted to IEEE T-ASE, venue unconfirmed) | Admittance baseline on deformable objects incl. a sheet | ✓ full text |
| C2 | | Flixeder, Glück, Kugi, "Modeling and Force Control for the Collaborative Manipulation of Deformable Strip-Like Materials," IFAC Mechatronic Systems 2016, doi:10.1016/j.ifacol.2016.10.518 | Impedance/parallel force control of fabric strips with a stability analysis for the gains | ✓ full text |
| C2 | (background) | Martín-Martín et al., "Variable Impedance Control in End-Effector Space: An Action Space for RL in Contact-Rich Tasks," IROS 2019, arXiv:1906.08880 | Impedance as an RL action space; not deformable | ✓ full text |
| C3 | Hybrid force/position | Lin, Huang, Li, Ma, Xiao, Jiao, "PP-Tac: Paper Picking Using Tactile Feedback in Dexterous Robotic Hands," RSS 2025, doi:10.15607/RSS.2025.XXI.056, arXiv:2504.16649 | **Paper off a table**: inward force buckles the sheet into a pinchable edge; online force control and slip detection. Closest match to the scoop | ✓ full text |
| C3 | | Estevez, Victores, Fernandez-Fernandez, Balaguer, "Robotic Ironing with 3D Perception and Force/Torque Feedback in Household Environments," IROS 2017, pp. 6484–6489 | Velocity control with F/T feedback on cloth | ✓ full text |
| C3 | | Sunil, Wang, She, Adelson, Rodriguez, "Visuotactile Affordances for Cloth Manipulation with Local Control," CoRL 2022 (PMLR 205), pp. 1596–1606 | Tactile control while sliding along a cloth edge | ✓ full text |
| C3 | | Tirumala, Weng, Seita, Kroemer, Temel, Held, "Learning to Singulate Layers of Cloth using Tactile Feedback," IROS 2022, pp. 7773–7780 | Getting under exactly one layer of cloth | ✓ full text |
| C3 | | Shibata, Hirai, "A Pinching Strategy for Fabrics Using Wiping Deformation," *Robotics* (MDPI) 5(2):10, 2016 | Wiping a flat fabric on a surface, then pinching | ✓ abstract only |
| C4 | Setpoint-offset force | Li, Hu, Xu, Yue, Grinspun, Allen, "Multi-Sensor Surface Analysis for Robotic Ironing," ICRA 2016, arXiv:1602.04918 | Pure position control into a compliant foam pad instead of force control | ✓ full text |
| C4 | | Odhner, Ma, Dollar, "Open-Loop Precision Grasping With Underactuated Hands Inspired by a Human Manipulation Strategy," IEEE T-ASE 10(3), 2013, pp. 625–633 | Flip-and-pinch of thin objects from a table; position control only, force from passive elasticity | ✓ full text |
| C4 | | Babin, Gosselin, "Picking, Grasping, or Scooping Small Objects Lying on Flat Surfaces: A Design Approach," IJRR 37(12), 2018, pp. 1484–1499 | Scooping flat objects with a passive thumb | ✓ abstract only |
| C4 | | Tong, He, Kim, Ng, Xu, Seo, "Picking Thin Objects by Tilt-and-Pivot Manipulation and Its Application to Bin Picking," ICRA 2020 | Position-controlled thin-object picking off a hard surface | ✓ abstract only |
| C4 | (theory) | Winkler, Suchý, "Implicit Force Control of a Position Controlled Robot – A Comparison with Explicit Algorithms," WASET 2015 (Zenodo 1106937) | Force from a position servo depends on the environment stiffness; weak venue | ✓ full text |

**Gap:** no cloth, paper or film paper uses admittance or impedance as an RL action space, so the C2/C3 + PPO
combination appears new in this area.

## 2. How the literature tunes and evaluates

**Tuning**
- **By hand (most common):** Estevez (force threshold), Sunil (proportional gain, LQR), Tirumala
  ("tuned and fixed ahead of time by a human operator"), Sirintuna (M = 6, D = 30 by heuristic),
  PP-Tac (slip threshold 0.75; target force set manually).
- **From a stability bound:** Flixeder. Damping set 50 % above the stability minimum against the
  stiffest plausible environment; 10 Hz force low-pass; desired mass 0.4 kg. Maps onto C2/C3's D and
  filter τ.
- **From a known environment stiffness:** Winkler. Gain computed from a measured 82 N/mm environment
  stiffness, the same dependence C4 has on kp.
- **Learned:** VICES (impedance gains are policy outputs). Matas and Jangir report RL hyperparameters
  only, with no sweep.
- No paper runs a staged grid search like Stage 1's tuning.

**Evaluation**
- Success rate over small numbers of real trials per condition: 10 (Odhner, Tirumala, Sunil),
  20 (PP-Tac, ALOHA), 30 (Matas). Odhner runs a full 256-combination grid (height × angle × width ×
  thickness) at 10 trials each.
- Force-tracking time series: Kruse (3 N tension, 0.1 Hz sinusoidal leader), Flixeder (0.35 N tension,
  leader on a 0.1 m circle at 45 and 90 °/s).
- Baselines that match ours: open-loop replay ≈ C0 (PP-Tac; Tirumala's Fixed-Open-Loop);
  force-only vs. hybrid (Kruse); explicit vs. implicit force control, with and without an integral
  term (Flixeder), which is the same question as C4's k_i ablation.

## 3. Stage 1 perturbations vs. the literature

| # | Stage 1 key | Verdict |
|---|---|---|
| 1 | `table_dz` | Supported |
| 2 | `aim` | Supported |
| 3 | `hinge_scale` | Not supported, dropped |
| 4a | `mu_tip_table` | Partly supported |
| 4b | `mu_paper_table` | Not supported, **kept by choice** |
| 4c | `mu_tip_paper` | Not supported, dropped |
| 5 | `young` | Supported (strongest) |
| 6 | `kp_scale` | Partly supported |
| 7 | `frictionloss` | Not supported, dropped |
| 8a | `q_noise` | Not supported, dropped (PP-Tac's training "control noise" is actuation, unquantified) |
| 8b | `latency` | Not supported, dropped |
| 9 | `closed_m` | Not supported, dropped (PP-Tac's "stuck fingers" is the nearest, unquantified) |
| 10a | `nudge_mm` | Supported |
| 10b | `push_n` | Not supported, dropped |

**Tested in the literature but missing from Stage 1:** wrist approach angle (Odhner, up to 0.4 rad;
≥80 % success within 20°), surface slope or curvature (PP-Tac: 10° slope, book underneath, random
curvature), material type (PP-Tac: paper, plastic bag, cloth, kraft bag). No paper varies friction on
its own; material type changes friction and stiffness together.

## 4. Trimmed perturbation set (agreed)

| # | Key | Perturbation | Stage 1 agreed range | Range tested in the literature | Support | Citations |
|---|---|---|---|---|---|---|
| 1 | `table_dz` | Table height | ±3 mm | Wrist height error up to 10 mm (Odhner); surface height variation under 3 cm, 10° slope, 2 cm book (PP-Tac); stack height up to 1.5 mm, ±2 mm training jitter (Tirumala) | Supported | Odhner et al. T-ASE 2013 · Lin et al. RSS 2025 · Tirumala et al. IROS 2022 |
| 2 | `aim` | Aiming / placement error | ±2 → ±8 mm | Object placement along the surface, crossed with wrist angle (Odhner); edge near the inner gripper edge vs. centered (Sunil); cloth position randomised (Matas). No range in mm | Supported | Odhner et al. T-ASE 2013 · Sunil et al. CoRL 2022 · Matas et al. CoRL 2018 |
| 4a | `mu_tip_table` | Fingertip–table friction | 0.2–0.6 | Table friction 0.1–1.0 on a non-deformable wiping task (VICES); fingertip friction named as the failure cause below 2 mm thickness, not varied (Odhner) | Partly supported | Martín-Martín et al. IROS 2019 · Odhner et al. T-ASE 2013 |
| 4b | `mu_paper_table` | Paper–table friction | 0.2–0.6 | — | **Not supported, kept by choice** | None. PP-Tac's material set changes sheet–surface friction only together with stiffness |
| 5 | `young` | Sheet stiffness | 2–6 GPa | 1/3/5/7 bonded paper layers, success 90 % → 5 % (PP-Tac); unseen cloths 3–5 mm thick (Tirumala); thickness 1–3 mm (Odhner); stiffness randomised in sim (Sunil); real cloth "much stiffer" than sim (Matas) | Supported | Lin et al. RSS 2025 · Tirumala et al. IROS 2022 · Odhner et al. T-ASE 2013 · Sunil et al. CoRL 2022 · Matas et al. CoRL 2018 |
| 6 | `kp_scale` | Servo kp error | ±30 % | Never tested as a perturbation. Gain needs a known environment stiffness, 82 N/mm (Winkler); damping tuned for the stiffest plausible environment (Flixeder); base-position differences across 12 robots (ALOHA) | Partly supported | Winkler & Suchý WASET 2015 · Flixeder et al. IFAC 2016 · Zhao et al. CoRL 2024 |
| 10a | `nudge_mm` | Disturbance on the sheet | not fixed | Push into the material while holding 0.35 N tension (Flixeder Exp. 2); 0.1 Hz inward/outward and side-to-side motion at 3 N tension (Kruse); shifting load on a sheet (Sirintuna). All taut sheets in the air, not on a table | Supported | Flixeder et al. IFAC 2016 · Kruse et al. ICRA 2015 · Sirintuna et al. arXiv:2207.13427 |

**Dropped:** 3 `hinge_scale`, 4c `mu_tip_paper`, 7 `frictionloss`, 8a `q_noise`, 8b `latency`,
9 `closed_m`, 10b `push_n`.

## 5. Caveats

- `aim` and `kp_scale` ranges are not set by the literature; the Stage 1 ranges stay our own choice.
- 4b has no literature support; it is kept by decision.
- 10a's support comes from taut-sheet co-manipulation in the air, not a sheet lying on a table.
- Sirintuna's venue is unconfirmed; Winkler & Suchý is in a weak venue; VICES is not a deformable-object paper.
- No paper perturbs several factors at once like Stage 1's combined set; Odhner's 4-factor grid is the closest.
- Not read in full (blocked, paywalled or behind a CAPTCHA): Shibata & Hirai, Tong et al., Babin & Gosselin,
  Elbrechter et al., Namiki & Yokosawa, Berenson, Navarro-Alarcon et al. Their evaluation sections are unchecked.
- Some full-text readings of later sections (PP-Tac, Sunil, Tirumala, Sirintuna, VICES) came from a fetch
  tool's summary of truncated pages; numbers quoted there should be rechecked against the PDF before
  citing.

## 6. PPO: seeds and training budgets

**Among the papers above, only VICES uses PPO.** Matas and Jangir use DDPG (Jangir with HER), ALOHA
Unleashed and PP-Tac use diffusion policies, Tirumala uses a kNN classifier, Sunil uses supervised
networks, and the rest are not learning-based. Additional PPO manipulation papers were therefore
read (full text via pdftotext):

| Paper | Task / action space | Seeds per method | Training budget | How seeds are reported |
|---|---|---|---|---|
| Martín-Martín et al., "VICES," IROS 2019, arXiv:1906.08880 | Path following, door, wiping; 9 action spaces compared (joint pos/vel/torque, EE impedance, VICES); 20 Hz policy, 500 Hz torque | **5** per action space per task | Not stated in the text (only in the figure axes) | Mean ± std curves; transfer as range over the 5 seeds |
| Aljalbout et al., "On the Role of the Action Space in Robot Manipulation Learning and Sim-to-Real Transfer," IEEE RA-L 2024, arXiv:2312.03673 | Reaching, pushing; 13 action spaces (joint vs. Cartesian × pos/vel/impedance); Isaac Sim | **5** per action space; best 3 tested on the real robot | Fixed number of epochs for all (≈75 in the plots; steps per epoch not stated). >250 agents for results, >20,000 for tuning | Curves per action space |
| Chen et al., "DaXBench: Benchmarking Deformable Object Manipulation with Differentiable Physics," ICLR 2023, arXiv:2210.13066 | Cloth/rope/liquid; PPO vs. SHAC vs. APG | **20** seeds per table entry | 2000 training iterations on the plots, all methods with the same batched envs | Mean ± standard error |
| Huang et al., "PlasticineLab: A Soft-Body Manipulation Benchmark with Differentiable Physics," ICLR 2021, arXiv:2104.03311 | Plasticine; PPO vs. SAC vs. TD3 | **3** seeds × 5 configurations per task | 10,000 episodes × 50 steps = **0.5 M env steps** per configuration | Mean ± std |
| Tang et al., "IndustReal: Transferring Contact-Rich Assembly Tasks from Simulation to Reality," RSS 2023, arXiv:2305.17110 | Peg/gear insertion; rl-games PPO, Isaac Gym | Evaluation over **5** seeds × 1000 trials each | Not stated as a step count; horizon 128–256, minibatch 2048, 8 epochs, lr 1e-4–1e-3, γ 0.99–0.998, λ 0.95, ε 0.2 | Mean over seeds |
| Kataoka et al. (Google), "Bi-Manual Block Assembly via Sim-to-Real Reinforcement Learning," arXiv:2303.14870 | Two UR5e arms; **joint velocity** actions at 4 Hz (≈ C0); distributed PPO | **At most 2**, the better one kept (cost) | **2–3 B env steps**, ~24 h on 4000 CPUs; ≥95 % success at 3 B; 200-step episodes | Best seed only |
| OpenAI, "Learning Dexterous In-Hand Manipulation," IJRR 2020, arXiv:1808.00177 | Shadow hand; PPO + LSTM, heavy domain randomisation | **1** seed per experiment ("almost no instability") | ~3 years of simulated experience without randomisation, **~100 years** with it; ~2 years of experience per hour of wall clock | Single seed with moving-average 90 % CI |

**Seed-count guidance:** Agarwal et al., "Deep Reinforcement Learning at the Edge of the Statistical
Precipice," NeurIPS 2021, arXiv:2108.13264. Their tools target **3–10 runs per task** and recommend
stratified-bootstrap confidence intervals (the `rliable` library) over point estimates; ≤5 runs is the
field norm they criticise when reported as a mean alone.

**Takeaways for Stage 2/3:** the two action-space comparisons closest to our C0–C4 question (VICES,
Aljalbout) both use **5 seeds per action space** with a **fixed, equal training budget** for every
variant. Step budgets span 0.5 M (PlasticineLab, state-based) to billions (vision/dexterous/bimanual), so
no single number transfers; fix one budget for all controllers and report it.

Not verified: the exact sample budgets of VICES, Aljalbout and IndustReal; ManiSkill3
(arXiv:2410.00425) and Isaac Gym (arXiv:2108.10470) PDFs exceeded the fetch size limit and were not read.

## 7. Next step

Done (4 Dec 2026): the trimmed set, with finger–paper friction kept by choice, an aim range of ±8 mm
and the force-estimate error added, defines REALISTIC v2 in [`stage1_v2.md`](stage1_v2.md) and
[`stage2_v2.md`](stage2_v2.md). v1 ([`stage1.md`](stage1.md), [`stage2.md`](stage2.md)) is unchanged.
