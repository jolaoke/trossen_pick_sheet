"""Stage 2: train and evaluate the PPO combinations A-D (docs/stage2.md).

Commands:
    check     determinism and zero-residual checks
    timing    PPO throughput with the full training setup (a few minutes)
    bc        D's warm start: collect C0 episodes with action noise, fit actor and critic, gate
    sanity    a short training run on one combination, reward terms printed per episode
    train     the resumable queue: A1 B1 C1 D1 A2 B2 C2 D2, 3M steps each
    eval      every finished run on Stage 1's combined sets (same seeds and perturbations as C0-C4)
    oat       one-at-a-time sweeps for chosen runs (same seeds and levels as Stage 1)

Every run lives in results/stage2/<run>/: checkpoints every 250k steps (model with optimizer,
VecNormalize statistics, curriculum level, env random states), episodes.jsonl, evals.jsonl, and
a "done" marker. ``train`` skips finished runs and resumes an interrupted one from its last
checkpoint; a lock file stops a second copy. results/stage2/status.json has one line of progress.

    .venv/bin/python trossen_arm_mujoco/scripts/stage2.py train
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import pickle
import sys
import time
from pathlib import Path

import numpy as np

from trossen_arm_mujoco.scoop_env import git_sha
from trossen_arm_mujoco.src.ppo_env import CURRICULUM, GAMMA, REALISTIC, PPOScoopEnv

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/stage2"
STAGE1 = ROOT / "results/stage1"
QUEUE = ["A1", "B1", "C1", "D1", "A2", "B2", "C2", "D2"]
N_ENVS = 30
TOTAL = 3_000_000
CKPT_EVERY = 250_000
EVAL_EVERY = 250_000
EVAL_EPISODES = 50
EARLY_STOP_EVALS = 3  # evaluations without improvement before stopping ...
EARLY_STOP_MIN = 2_500_000  # ... but never before this many steps (keeps the 2.5M checkpoint for Stage 4)
VAL_SEED = 2_000_000  # validation episodes for early stopping and curriculum-free monitoring
VAL_RANGES = REALISTIC  # validation draws every perturbation from these ranges
EVAL_SETS = ("combined_realistic", "combined_moderate")  # Stage 1 sets every finished run is evaluated on
CHECK_COMBOS = "ABCD"
CHECK_PERTURB = dict(table_dz=-2e-3, q_noise=5e-4, latency=2)
CURRIC_WINDOW, CURRIC_SUCCESS = 200, 0.8
PPO_KW = dict(n_steps=1024, batch_size=2048, n_epochs=5, learning_rate=3e-4, gamma=GAMMA, gae_lambda=0.95,
              clip_range=0.2, ent_coef=0.0, target_kl=0.02, device="cpu")
POLICY_KW = dict(log_std_init=-1.6, net_arch=dict(pi=[128, 128], vf=[256, 256]))
FORCE_SIGNAL = "effort"


def run_seed(run):
    """A1 -> 0, A2 -> 1 (sanity and timing runs use 0)."""
    return max(0, int(run[1:]) - 1)


# ---------------------------------------------------------------------------------- policy in numpy

def actor_params(model):
    """Actor weights as numpy arrays: [(W, b), ...] for the tanh layers, then the output layer."""
    p = model.policy
    layers = [(m.weight.detach().numpy().copy(), m.bias.detach().numpy().copy())
              for m in p.mlp_extractor.policy_net if hasattr(m, "weight")]
    layers.append((p.action_net.weight.detach().numpy().copy(), p.action_net.bias.detach().numpy().copy()))
    return layers


def obs_stats(vecnorm):
    rms = vecnorm.obs_rms["actor"]
    return dict(mean=rms.mean.copy(), var=rms.var.copy(), clip=vecnorm.clip_obs, eps=vecnorm.epsilon)


def act_np(params, stats, actor_obs):
    x = np.clip((actor_obs - stats["mean"]) / np.sqrt(stats["var"] + stats["eps"]), -stats["clip"], stats["clip"])
    for W, b in params[:-1]:
        x = np.tanh(W @ x + b)
    W, b = params[-1]
    return np.clip(W @ x + b, -1.0, 1.0)


# ---------------------------------------------------------------------------------- episode workers

_W = {}


def _episode(job):
    """One deterministic episode: job = dict(combo, hide, seed, perturb, params, stats)."""
    key = (job["combo"], tuple(job.get("hide", ())))
    if key not in _W:
        _W[key] = PPOScoopEnv(job["combo"], hide=job.get("hide", ()), force_signal=FORCE_SIGNAL)
    env = _W[key]
    try:
        obs, _ = env.reset(seed=job["seed"], options=dict(perturb=job["perturb"]))
    except RuntimeError as e:
        return dict(seed=job["seed"], success=False, error=repr(e))
    ret, n = 0.0, 0
    while True:
        obs, r, term, trunc, info = env.step(act_np(job["params"], job["stats"], obs["actor"]))
        ret += r
        n += 1
        if term or trunc:
            break
    row = dict(seed=job["seed"], perturb=job["perturb"], success=bool(info["success"]), ret=ret, steps=n,
               terminated=bool(term), terms=info["episode_terms"], flags=info["episode_flags"])
    if "metrics" in info:
        m = info["metrics"]
        row["checks"] = info["checks"]
        row["metrics"] = {k: m[k] for k in ["hold_min_grip_n", "under_s", "along", "nonfinger_table_s",
                                            "self_collision_s", "peak_tip_table_n", "min_sigma_m",
                                            "near_joint_limit_s", "saturated_s", "peak_action_rate_rad_s"]}
    return row


def validation_jobs(n=EVAL_EPISODES):
    """Fixed validation episodes on the REALISTIC ranges (seeds separate from Stage 1's test seeds)."""
    rng = np.random.default_rng(VAL_SEED)
    jobs = []
    for i in range(n):
        p = {k: (int(rng.integers(lo, hi + 1)) if k == "latency" else float(rng.uniform(lo, hi)))
             for k, (lo, hi) in VAL_RANGES.items()}
        jobs.append(dict(seed=VAL_SEED + i, perturb=p))
    return jobs


def stage1_jobs(name):
    """Stage 1's episodes for C0 (seed, perturbation), so every policy sees exactly the same ones."""
    rows = [json.loads(line) for line in (STAGE1 / f"{name}.jsonl").read_text().splitlines()]
    seen, jobs = set(), []
    for r in rows:
        if r["ctrl"] == "C0" and job_key(r) not in seen:
            seen.add(job_key(r))
            jobs.append(dict(seed=r["seed"], perturb=r["perturb"], tag=r.get("tag")))
    return jobs


def job_key(j):
    return json.dumps([j.get("tag"), j["seed"], j["perturb"]], sort_keys=True)


# ---------------------------------------------------------------------------------- training

def make_vec(combo, n, hide=(), seed_offset=0):
    from stable_baselines3.common.vec_env import SubprocVecEnv

    def factory(rank):
        return lambda: PPOScoopEnv(combo, rank=rank + seed_offset, hide=hide, force_signal=FORCE_SIGNAL)
    return SubprocVecEnv([factory(i) for i in range(n)], start_method="forkserver")


def atomic(path: Path, write):
    tmp = path.with_name(path.name + ".tmp" + path.suffix)
    write(tmp)
    os.replace(tmp, path)


class Trainer:
    def __init__(self, run, total=TOTAL, n_envs=N_ENVS, hide=(), out=OUT, early_stop=True, pool=None,
                 init_from=None):
        self.run, self.combo, self.hide = run, run[0], tuple(hide)
        self.dir = out / run
        self.dir.mkdir(parents=True, exist_ok=True)
        self.total, self.n_envs, self.early_stop = total, n_envs, early_stop
        self.pool = pool
        self.init_from = init_from

    def latest_ckpt(self):
        ck = sorted(self.dir.glob("ckpt_*.zip"), key=lambda p: int(p.stem.split("_")[1]))
        return ck[-1] if ck else None

    def train(self):
        import torch
        from stable_baselines3 import PPO
        from stable_baselines3.common.callbacks import BaseCallback
        from stable_baselines3.common.vec_env import VecNormalize

        from trossen_arm_mujoco.src.ppo_policy import AsymPolicy

        torch.set_num_threads(4)
        ck = self.latest_ckpt()
        state = json.loads((self.dir / "state.json").read_text()) if ck else dict(level=0, best=-1.0, since_best=0)
        # Different env seed streams per run seed and per resume, so a resumed run doesn't replay episodes.
        venv = make_vec(self.combo, self.n_envs, self.hide, seed_offset=1000 * run_seed(self.run) + 100_000 * len(
            list(self.dir.glob("ckpt_*.zip"))))
        if ck:
            vn = VecNormalize.load(str(ck.with_suffix(".vecnorm.pkl")), venv)
            model = PPO.load(str(ck), env=vn, device="cpu")
            print(f"{self.run}: resumed from {ck.name} at {model.num_timesteps} steps", flush=True)
        elif self.init_from:  # D: the behaviour-cloning warm start
            vn = VecNormalize.load(str(self.init_from.with_suffix(".vecnorm.pkl")), venv)
            model = PPO.load(str(self.init_from), env=vn, **PPO_KW)
            model.num_timesteps = 0
        else:
            vn = VecNormalize(venv, norm_obs=True, norm_reward=True, gamma=GAMMA, clip_obs=10.0)
            model = PPO(AsymPolicy, vn, policy_kwargs=POLICY_KW, seed=run_seed(self.run), verbose=0, **PPO_KW)
        vn.env_method("set_scale", CURRICULUM[state["level"]])
        trainer = self
        val = validation_jobs()

        class CB(BaseCallback):
            def _on_training_start(self):
                self.recent = []
                self.f = (trainer.dir / "episodes.jsonl").open("a")
                self.next_ckpt = (model.num_timesteps // CKPT_EVERY + 1) * CKPT_EVERY
                self.next_eval = (model.num_timesteps // EVAL_EVERY + 1) * EVAL_EVERY
                self.t0, self.n0 = time.time(), model.num_timesteps

            def _on_step(self):
                for info, done in zip(self.locals["infos"], self.locals["dones"]):
                    if done and "episode_terms" in info:
                        s = bool(info["is_success"])
                        self.recent = (self.recent + [s])[-CURRIC_WINDOW:]
                        self.f.write(json.dumps(dict(step=model.num_timesteps, success=s, level=state["level"],
                                                     terms=info["episode_terms"], flags=info["episode_flags"],
                                                     perturb=info["perturb"]), default=float) + "\n")
                if (len(self.recent) == CURRIC_WINDOW and np.mean(self.recent) >= CURRIC_SUCCESS
                        and state["level"] < len(CURRICULUM) - 1):
                    state["level"] += 1
                    self.recent = []
                    vn.env_method("set_scale", CURRICULUM[state["level"]])
                    print(f"{trainer.run}: curriculum level {state['level']} at {model.num_timesteps}", flush=True)
                n = model.num_timesteps
                if n >= self.next_eval:
                    self.next_eval += EVAL_EVERY
                    sr = trainer.evaluate(model, vn, val)
                    if sr > state["best"]:
                        state["best"], state["since_best"] = sr, 0
                        trainer.save(model, vn, state, "best")
                    else:
                        state["since_best"] += 1
                    with (trainer.dir / "evals.jsonl").open("a") as g:
                        g.write(json.dumps(dict(step=n, success=sr, level=state["level"], time=time.time())) + "\n")
                    trainer.status(n, sr, state, (n - self.n0) / (time.time() - self.t0))
                    if trainer.early_stop and n >= EARLY_STOP_MIN and state["since_best"] >= EARLY_STOP_EVALS:
                        print(f"{trainer.run}: early stop at {n} (best {state['best']:.2f})", flush=True)
                        trainer.save(model, vn, state, f"ckpt_{n}")
                        return False
                if n >= self.next_ckpt:
                    self.next_ckpt += CKPT_EVERY
                    trainer.save(model, vn, state, f"ckpt_{n}")
                return True

            def _on_rollout_start(self):
                now = time.time()
                if getattr(self, "t_roll_end", None):  # time spent in the PPO update just before
                    self.times[-1]["update_s"] = now - self.t_roll_end
                    logged = model.logger.name_to_value
                    for k in ("approx_kl", "clip_fraction", "std", "value_loss", "explained_variance", "n_updates"):
                        if f"train/{k}" in logged:
                            self.times[-1][k] = float(logged[f"train/{k}"])
                self.t_roll = now

            def _on_rollout_end(self):
                self.t_roll_end = time.time()
                if not hasattr(self, "times"):
                    self.times = []
                self.times.append(dict(step=model.num_timesteps, rollout_s=self.t_roll_end - self.t_roll))
                if len(self.times) % 10 == 0:
                    with (trainer.dir / "timing.jsonl").open("a") as g:
                        for row in self.times[-10:]:
                            g.write(json.dumps(row) + "\n")

            def _on_training_end(self):
                self.f.close()

        model.learn(total_timesteps=self.total - model.num_timesteps, callback=CB(), reset_num_timesteps=False)
        self.save(model, vn, state, "final")
        (self.dir / "done").write_text(json.dumps(dict(steps=model.num_timesteps, git=git_sha(), time=time.time())))
        venv.close()

    def save(self, model, vn, state, name):
        st = dict(state, steps=model.num_timesteps, git=git_sha(), time=time.time())
        atomic(self.dir / f"{name}.zip", lambda p: model.save(str(p)))
        atomic(self.dir / f"{name}.vecnorm.pkl", lambda p: vn.save(str(p)))
        atomic(self.dir / f"{name}.actor.pkl",
               lambda p: p.write_bytes(pickle.dumps(dict(params=actor_params(model), stats=obs_stats(vn)))))
        if name.startswith("ckpt_"):
            atomic(self.dir / "state.json", lambda p: p.write_text(json.dumps(st)))

    def evaluate(self, model, vn, jobs):
        params, stats = actor_params(model), obs_stats(vn)
        full = [dict(j, combo=self.combo, hide=self.hide, params=params, stats=stats) for j in jobs]
        rows = list(self.pool.imap_unordered(_episode, full))
        return float(np.mean([r["success"] for r in rows]))

    def status(self, n, sr, state, sps):
        atomic(OUT / "status.json", lambda p: p.write_text(json.dumps(dict(
            run=self.run, steps=n, of=self.total, val_success=sr, best=state["best"], level=state["level"],
            steps_per_s=round(sps), time=time.strftime("%Y-%m-%d %H:%M:%S")))))


def cmd_train(args):
    OUT.mkdir(parents=True, exist_ok=True)
    lock = OUT / "train.lock"
    if lock.exists():
        pid = int(lock.read_text() or 0)
        try:
            os.kill(pid, 0)
            sys.exit(f"another train is running (pid {pid})")
        except (ProcessLookupError, ValueError):
            pass
    lock.write_text(str(os.getpid()))
    try:
        with mp.get_context("forkserver").Pool(args.eval_workers) as pool:
            for run in args.runs or QUEUE:
                if (OUT / run / "done").exists():
                    print(f"{run}: done, skipping", flush=True)
                    continue
                init = OUT / "bc" / f"{BC_COMBO}_bc.zip" if run[0] == BC_COMBO else None
                if init is not None and not init.exists():
                    sys.exit(f"{BC_COMBO} needs the warm start first: the bc command")
                t0 = time.time()
                Trainer(run, total=args.steps, out=OUT, pool=pool, init_from=init).train()
                print(f"{run}: finished in {(time.time() - t0) / 3600:.2f} h", flush=True)
    finally:
        lock.unlink(missing_ok=True)


# ---------------------------------------------------------------------------------- checks

def cmd_check(args):
    """Determinism: the same seed and zero action give identical episodes, for every combination."""
    for combo in CHECK_COMBOS:
        outs = []
        for _ in range(2):
            env = PPOScoopEnv(combo, force_signal=FORCE_SIGNAL)
            obs, _ = env.reset(seed=300000, options=dict(perturb=CHECK_PERTURB))
            obs_trace = [obs["actor"].copy()]
            for _ in range(200):
                obs, *_ = env.step(np.full(7, 0.3) * np.sin(len(obs_trace)))
                obs_trace.append(obs["actor"].copy())
            outs.append(np.array(obs_trace))
        print(combo, "actor", outs[0].shape[1], "critic", obs["critic"].shape[0],
              "identical" if np.array_equal(outs[0], outs[1]) else "DIFFERENT", flush=True)


def cmd_timing(args):
    """Steps/s of real PPO training (rollouts and updates) on one combination."""
    pool = mp.get_context("forkserver").Pool(2)
    t = Trainer("T1", total=args.steps, n_envs=args.envs, out=OUT / "timing", early_stop=False, pool=pool)
    import shutil
    shutil.rmtree(t.dir, ignore_errors=True)
    t.dir.mkdir(parents=True)
    t.combo = args.combo
    t0 = time.time()
    global EVAL_EVERY, CKPT_EVERY
    EVAL_EVERY = CKPT_EVERY = 10**12
    t.train()
    pool.close()
    dt = time.time() - t0
    print(f"{args.steps} steps in {dt:.0f} s = {args.steps / dt:.0f} steps/s (incl. start-up)", flush=True)
    eps = [json.loads(line) for line in (t.dir / "episodes.jsonl").read_text().splitlines()]
    print(f"{len(eps)} episodes, success {np.mean([e['success'] for e in eps]):.2f}", flush=True)


def cmd_sanity(args):
    pool = mp.get_context("forkserver").Pool(args.eval_workers)
    t = Trainer(f"{args.combo}0", total=args.steps, out=OUT / "sanity", early_stop=False, pool=pool)
    import shutil
    shutil.rmtree(t.dir, ignore_errors=True)
    t.dir.mkdir(parents=True)
    global EVAL_EVERY
    EVAL_EVERY = args.steps // 2
    t.train()
    pool.close()
    eps = [json.loads(line) for line in (t.dir / "episodes.jsonl").read_text().splitlines()]
    k = max(1, len(eps) // 4)
    for name, chunk in [("first quarter", eps[:k]), ("last quarter", eps[-k:])]:
        terms = {key: np.mean([e["terms"][key] for e in chunk]) for key in chunk[0]["terms"]}
        print(f"{name}: {len(chunk)} episodes, success {np.mean([e['success'] for e in chunk]):.2f}, "
              f"return {sum(terms.values()):.2f}", {key: round(v, 3) for key, v in terms.items()}, flush=True)
    for e in (t.dir / "evals.jsonl").read_text().splitlines():
        print(e)


# ---------------------------------------------------------------------------------- behaviour cloning (D)

BC_EPISODES = 200
BC_NOISE_ARM, BC_NOISE_GRIP = 0.01, 0.0005
BC_SEED = 1_500_000
BC_COMBO = "D"  # the combination warm-started by cloning C0


def gate_perturb(i):
    """Perturbation of gate episode i (v1: nominal; the sheet placement is still randomized)."""
    return {}


def _bc_episode(job):
    """job = (episode index, combination, seed block, curriculum scale); everything a worker needs."""
    from trossen_arm_mujoco.src.ppo_env import FULL_ARM, FULL_GRIP
    i, combo, seed, scale = job
    env = PPOScoopEnv(combo, rank=seed + i, force_signal=FORCE_SIGNAL, scale=scale)
    obs, _ = env.reset()
    rng = np.random.default_rng([seed, i])
    bound = np.r_[[FULL_ARM] * 6, FULL_GRIP]
    A, C, Y, R, clipped = [], [], [], [], 0
    while True:
        e = env.env
        q, _, _ = e.sense()
        here = np.r_[q, e.data.qpos[e.model.jnt_qposadr[e.left_jnt]]]
        ref = e.reference_action()
        y = (ref - here) / bound
        clipped += int(np.any(np.abs(y) > 1))
        noisy = ref + rng.normal(0, 1, 7) * np.r_[[BC_NOISE_ARM] * 6, BC_NOISE_GRIP]
        A.append(obs["actor"])
        C.append(obs["critic"])
        Y.append(np.clip(y, -1, 1))
        obs, r, term, trunc, info = env.step(np.clip((noisy - here) / bound, -1, 1))
        R.append(r)
        if term or trunc:
            break
    return np.array(A), np.array(C), np.array(Y), np.array(R), clipped, bool(info["success"])


def cmd_bc(args):
    import torch
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

    from trossen_arm_mujoco.src.ppo_policy import AsymPolicy

    out = OUT / "bc"
    out.mkdir(parents=True, exist_ok=True)
    data = out / "data.npz"
    if not data.exists():
        t0 = time.time()
        with mp.get_context("forkserver").Pool(args.workers) as pool:
            eps = pool.map(_bc_episode, [(i, BC_COMBO, BC_SEED, 1.0 if i % 2 else 0.0) for i in range(args.episodes)])
        print(f"collected {args.episodes} episodes in {time.time() - t0:.0f} s; "
              f"reference success {np.mean([e[5] for e in eps]):.2f}; "
              f"steps with a clipped label {sum(e[4] for e in eps)} of {sum(len(e[0]) for e in eps)}", flush=True)
        G, RET = [], []
        for e in eps:  # discounted return-to-go (critic target) and VecNormalize's running return
            g, run, gs, runs = 0.0, 0.0, [], []
            for r in e[3][::-1]:
                g = r + GAMMA * g
                gs.append(g)
            for r in e[3]:
                run = run * GAMMA + r
                runs.append(run)
            G.append(np.array(gs[::-1]))
            RET.append(np.array(runs))
        np.savez(data, A=np.concatenate([e[0] for e in eps]), C=np.concatenate([e[1] for e in eps]),
                 Y=np.concatenate([e[2] for e in eps]), G=np.concatenate(G), RET=np.concatenate(RET))
    d = np.load(data)
    A, C, Y, G, RET = d["A"], d["C"], d["Y"], d["G"], d["RET"]
    print(f"{len(A)} samples", flush=True)

    venv = DummyVecEnv([lambda: PPOScoopEnv(BC_COMBO, force_signal=FORCE_SIGNAL)])
    vn = VecNormalize(venv, norm_obs=True, norm_reward=True, gamma=GAMMA, clip_obs=10.0)
    for key, X in (("actor", A), ("critic", C)):
        vn.obs_rms[key].mean, vn.obs_rms[key].var, vn.obs_rms[key].count = X.mean(0), X.var(0), len(X)
    vn.ret_rms.mean, vn.ret_rms.var, vn.ret_rms.count = 0.0, float(RET.var()), len(RET)
    model = PPO(AsymPolicy, vn, policy_kwargs=POLICY_KW, seed=0, verbose=0, **PPO_KW)
    pol = model.policy
    norm = lambda X, key: np.clip((X - vn.obs_rms[key].mean) / np.sqrt(vn.obs_rms[key].var + vn.epsilon),  # noqa: E731
                                  -10, 10).astype(np.float32)
    An, Cn = torch.tensor(norm(A, "actor")), torch.tensor(norm(C, "critic"))
    Yt = torch.tensor(Y, dtype=torch.float32)
    Gt = torch.tensor(G / np.sqrt(vn.ret_rms.var + vn.epsilon), dtype=torch.float32)[:, None]
    params = (list(pol.mlp_extractor.policy_net.parameters()) + list(pol.action_net.parameters())
              + list(pol.mlp_extractor.value_net.parameters()) + list(pol.value_net.parameters()))
    opt = torch.optim.Adam(params, lr=1e-3)
    torch.manual_seed(0)
    n = len(An)
    for epoch in range(args.epochs):
        perm = torch.randperm(n)
        la = lv = 0.0
        for k in range(0, n, 4096):
            idx = perm[k:k + 4096]
            mu = pol.action_net(pol.mlp_extractor.forward_actor(An[idx]))
            v = pol.value_net(pol.mlp_extractor.forward_critic(Cn[idx]))
            loss_a = ((mu - Yt[idx]) ** 2).mean()
            loss_v = ((v - Gt[idx]) ** 2).mean()
            opt.zero_grad()
            (loss_a + loss_v).backward()
            opt.step()
            la += loss_a.item() * len(idx)
            lv += loss_v.item() * len(idx)
        if epoch % 10 == 0 or epoch == args.epochs - 1:
            print(f"epoch {epoch}: actor mse {la / n:.5f}  value mse {lv / n:.4f}", flush=True)
    model.save(str(out / f"{BC_COMBO}_bc.zip"))
    vn.save(str(out / f"{BC_COMBO}_bc.vecnorm.pkl"))

    # Gate: the clone alone, deterministic, on the gate episodes (v1: nominal, placement randomized)
    params_np, stats = actor_params(model), obs_stats(vn)
    jobs = [dict(combo=BC_COMBO, seed=BC_SEED + 10_000 + i, perturb=gate_perturb(i), params=params_np, stats=stats)
            for i in range(args.gate)]
    with mp.get_context("forkserver").Pool(args.workers) as pool:
        rows = pool.map(_episode, jobs)
    sr = np.mean([r["success"] for r in rows])
    (out / "gate.json").write_text(json.dumps(dict(success=sr, episodes=len(rows), git=git_sha())))
    print(f"gate: cloned policy succeeds {sr:.2f} on {len(rows)} gate episodes "
          f"({'PASS' if sr >= 0.9 else 'FAIL'}, need 0.90)", flush=True)


# ---------------------------------------------------------------------------------- evaluation

def policy_of(run, which):
    blob = pickle.loads((OUT / run / f"{which}.actor.pkl").read_bytes())
    return blob["params"], blob["stats"]


def run_eval(run, which, jobs, path, workers):
    params, stats = policy_of(run, which)
    done = {}
    if path.exists():
        for line in path.read_text().splitlines():
            r = json.loads(line)
            done[job_key(r)] = r
    todo = [j for j in jobs if job_key(j) not in done]
    full = [dict(j, combo=run[0], params=params, stats=stats) for j in todo]
    with mp.get_context("forkserver").Pool(workers) as pool, path.open("a") as f:
        for j, r in zip(todo, pool.imap(_episode, full)):
            r["tag"] = j.get("tag")
            f.write(json.dumps(r, default=float) + "\n")
            f.flush()
            done[job_key(r)] = r
    rows = [done[job_key(j)] for j in jobs]
    return float(np.mean([r["success"] for r in rows])), len(rows)


def cmd_eval(args):
    for run in args.runs or QUEUE:
        if not (OUT / run / "done").exists():
            print(f"{run}: not finished, skipping", flush=True)
            continue
        for name in EVAL_SETS:
            sr, n = run_eval(run, args.which, stage1_jobs(name), OUT / run / f"eval_{args.which}_{name}.jsonl",
                             args.workers)
            print(f"{run} {args.which} {name}: {sr:.3f} of {n}", flush=True)


def cmd_oat(args):
    jobs = stage1_jobs("oat")
    for run in args.runs:
        sr, n = run_eval(run, args.which, jobs, OUT / run / f"eval_{args.which}_oat.jsonl", args.workers)
        print(f"{run} {args.which} oat: {sr:.3f} of {n}", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("check")
    s = sub.add_parser("timing")
    s.add_argument("--combo", default="A")
    s.add_argument("--steps", type=int, default=300_000)
    s.add_argument("--envs", type=int, default=N_ENVS)
    s = sub.add_parser("bc")
    s.add_argument("--episodes", type=int, default=BC_EPISODES)
    s.add_argument("--epochs", type=int, default=40)
    s.add_argument("--gate", type=int, default=50)
    s.add_argument("--workers", type=int, default=N_ENVS)
    s = sub.add_parser("sanity")
    s.add_argument("--combo", default="A")
    s.add_argument("--steps", type=int, default=200_000)
    s.add_argument("--eval-workers", type=int, default=N_ENVS)
    s = sub.add_parser("train")
    s.add_argument("--runs", nargs="+")
    s.add_argument("--steps", type=int, default=TOTAL)
    s.add_argument("--eval-workers", type=int, default=N_ENVS)
    for name in ("eval", "oat"):
        s = sub.add_parser(name)
        s.add_argument("--runs", nargs="+", required=name == "oat")
        s.add_argument("--which", default="best", help="checkpoint: best (validation), final, or ckpt_<steps>")
        s.add_argument("--workers", type=int, default=N_ENVS)
    a = p.parse_args()
    {"check": cmd_check, "timing": cmd_timing, "bc": cmd_bc, "sanity": cmd_sanity, "train": cmd_train,
     "eval": cmd_eval, "oat": cmd_oat}[a.cmd](a)


if __name__ == "__main__":
    main()
