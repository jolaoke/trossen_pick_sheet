"""Blind review of Stage 2 v3 test episodes where the audited and stored success disagree (docs/stage2_v3.md).

Per combination: a random sample of up to 4 audited-only and 4 stored-only episodes, plus 8 agreed
successes and 8 agreed failures over all combinations as controls, shuffled. Each is re-simulated with
its run's best checkpoint (must reproduce the stored result) and drawn as a sheet of stills with no text but a number:
top row wide, bottom row close-up, at the mid close, end of the close, early lift, start and end of the
hold. key.json holds what each number is; look at it only after labelling.

    .venv/bin/python trossen_arm_mujoco/scripts/stage2_v3_review.py
"""
import os

os.environ.setdefault("MUJOCO_GL", "egl")
from trossen_arm_mujoco.scripts import stage2_v3  # noqa: E402,F401  (sets the v3 protocol before the env imports)

import json  # noqa: E402
import multiprocessing as mp  # noqa: E402

import cv2  # noqa: E402
import mujoco  # noqa: E402
import numpy as np  # noqa: E402

from trossen_arm_mujoco.scripts import stage2 as s2  # noqa: E402
from trossen_arm_mujoco.src.ppo_env import PPOScoopEnv  # noqa: E402

OUT = s2.OUT / "review"
W, H = 400, 320


def sample():
    rng = np.random.default_rng(20261208)
    rows = []
    for c in "ABCDE":
        for s in "123":
            p = s2.OUT / f"{c}{s}" / "eval_best_combined_realistic.jsonl"
            rows += [dict(json.loads(x), run=c + s) for x in p.read_text().splitlines()]
    rows = [r for r in rows if "audit" in r]
    take = lambda x, n: [x[i] for i in rng.permutation(len(x))[:n]]  # noqa: E731
    kind = lambda r: (r["success"], r["stored"]["success"])  # noqa: E731
    out = []
    for c in "ABCDE":
        for k in ((True, False), (False, True)):
            out += take([r for r in rows if r["run"][0] == c and kind(r) == k], 4)
    for k in ((True, True), (False, False)):
        out += take([r for r in rows if kind(r) == k], 8)
    return take(out, len(out))


def render(job):
    i, row = job
    params, stats = s2.policy_of(row["run"], "best")
    penv = PPOScoopEnv(row["run"][0], force_signal=s2.FORCE_SIGNAL)
    env, m = penv.env, penv.env.model
    m.vis.global_.offwidth, m.vis.global_.offheight = max(W, m.vis.global_.offwidth), max(H, m.vis.global_.offheight)
    rend = mujoco.Renderer(m, H, W)
    wide, close = mujoco.MjvCamera(), mujoco.MjvCamera()
    obs, _ = penv.reset(seed=row["seed"], options=dict(perturb=row["perturb"]))
    wide.lookat[:] = env.sheet_keypoints().mean(axis=0) + [0, 0, 0.06]
    wide.distance, wide.azimuth, wide.elevation = 0.5, 215, -18
    close.distance, close.azimuth, close.elevation = 0.11, 0, -4
    t = {p: env.phase_start(p) for p in ("close", "lift", "hold")}
    marks = [(t["close"] + t["lift"]) / 2, t["lift"] - 0.03, t["lift"] + 0.3, t["hold"] + 0.05, env.ref["t"][-1] - 0.05]
    shots = []
    while True:
        obs, _, term, trunc, info = penv.step(s2.act_np(params, stats, obs["actor"]))
        if len(shots) < len(marks) and env.data.time >= marks[len(shots)]:
            ee = env.data.site_xpos[env.site]
            close.lookat[:] = [ee[0], ee[1], max(ee[2], 0.008)]
            col = []
            for cam in (wide, close):
                rend.update_scene(env.data, cam)
                rend.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = False
                col.append(rend.render()[:, :, ::-1].copy())
            shots.append(np.vstack(col))
        if term or trunc:
            break
    rend.close()
    img = np.hstack(shots)
    cv2.putText(img, str(i), (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (255, 255, 255), 3, cv2.LINE_AA)
    cv2.imwrite(str(OUT / f"{i:02d}.png"), img)
    return i, info["success"] == row["success"] and info["stored"] == row["stored"]


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    rows = sample()
    (OUT / "key.json").write_text(json.dumps([dict(i=i, run=r["run"], seed=r["seed"], audited=r["success"], stored=r["stored"],
                                                   checks=r["checks"]) for i, r in enumerate(rows)], indent=0))
    with mp.get_context("forkserver").Pool(8) as pool:
        ok = dict(pool.map(render, list(enumerate(rows)), chunksize=1))
    print(len(rows), "episodes, reproduced:", sum(ok.values()))
