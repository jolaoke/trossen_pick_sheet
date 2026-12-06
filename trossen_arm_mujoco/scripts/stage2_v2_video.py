"""Stage 2 v2: a video of a successful test-set episode of the best PPO combination (P1 = B, residual on C4).

The episode is one the run succeeds on under every scoring (stored, audited and strict), with the
perturbations closest (range-normalised) to the median of the 400 test episodes, so it shows typical
conditions rather than an easy draw. It is re-simulated from its stored seed and perturbation with the
run's best checkpoint and must reproduce the stored checks and the audit's labels. Same layout as
stage1_v2_videos.py (wide view and fingertip close-up, half speed); output in docs/figures/stage2_v2/videos/.

    .venv/bin/python trossen_arm_mujoco/scripts/stage2_v2_video.py [--run B1]
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess

os.environ.setdefault("MUJOCO_GL", "egl")

from trossen_arm_mujoco.scripts import stage2_v2  # noqa: E402  (sets the v2 protocol before the env imports)
from trossen_arm_mujoco.scripts import stage1_v2_audit as audit  # noqa: E402
from trossen_arm_mujoco.scripts import stage1_v2_videos as v1  # noqa: E402

import cv2  # noqa: E402
import mujoco  # noqa: E402
import numpy as np  # noqa: E402

from trossen_arm_mujoco.scripts import stage2 as s2  # noqa: E402
from trossen_arm_mujoco.src.ppo_env import REALISTIC_V2, PPOScoopEnv  # noqa: E402
from trossen_arm_mujoco.src.scoop_planner import PHASES  # noqa: E402

OUT = v1.s1.FIG.parent / "stage2_v2" / "videos"
NAME = {"A": "P0 joint residual on C0", "B": "P1 joint residual on C4", "C": "P2 joint residual on C3",
        "D": "P3 Cartesian residual on C1", "E": "P4 direct joint setpoints"}


def pick(run):
    rows = [json.loads(x) for x in (s2.OUT / run / "eval_best_combined_realistic.audited.jsonl").read_text().splitlines()]
    keys = [k for k in REALISTIC_V2 if k in rows[0]["perturb"]]

    def norm(r):
        return np.array([(r["perturb"][k] - REALISTIC_V2[k][0]) / (REALISTIC_V2[k][1] - REALISTIC_V2[k][0]) for k in keys])

    centre = np.median([norm(r) for r in rows], axis=0)
    ok = [r for r in rows if r["success"] and r["geo"]["success"] and r["geo"]["success_strict"]]
    return min(ok, key=lambda r: np.linalg.norm(norm(r) - centre)), len(ok)


def render(run, row, n_ok, path):
    params, stats = s2.policy_of(run, "best")
    penv = PPOScoopEnv(run[0], force_signal=s2.FORCE_SIGNAL)
    env = penv.env
    env.auditor = audit.Auditor(env)
    m = env.model
    m.vis.global_.offwidth, m.vis.global_.offheight = max(v1.W, m.vis.global_.offwidth), max(v1.H, m.vis.global_.offheight)
    rend = mujoco.Renderer(m, v1.H, v1.W)
    wide, close = mujoco.MjvCamera(), mujoco.MjvCamera()
    obs, _ = penv.reset(seed=row["seed"], options=dict(perturb=row["perturb"]))
    env.auditor.reset()
    wide.lookat[:] = env.sheet_keypoints().mean(axis=0) + [0, 0, 0.06]
    wide.distance, wide.azimuth, wide.elevation = 0.5, 215, -18
    close.distance, close.azimuth, close.elevation = 0.2, 0, -8
    p = row["perturb"]
    title = f"{NAME[run[0]]} (PPO, training seed {run[1]})"
    note = (f"table {p['table_dz'] * 1e3:+.1f} mm, aim {p['aim'] * 1e3:+.1f} mm, finger-paper mu {p['mu_tip_paper']:.2f}, "
            f"sheet {p['young'] / 1e9:.1f} GPa   |   test seed {row['seed']}, typical conditions")
    frames = []

    def frame():
        ee = env.data.site_xpos[env.site]
        close.lookat[:] = [ee[0], ee[1], max(ee[2] - 0.01, 0.012)]
        views = []
        for cam in (wide, close):
            rend.update_scene(env.data, cam)
            rend.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = False
            views.append(rend.render()[:, :, ::-1].copy())
        ph = PHASES[env.phase_at(env.data.time)]
        img = np.vstack([v1.bar(title, f"t = {env.data.time:4.2f} s   {ph}", 2 * v1.W), np.hstack(views),
                         v1.bar(note, "", 2 * v1.W)])
        cv2.putText(img, "close-up", (v1.W + 12, v1.BAR + 28), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
        frames.append(img)

    frame()
    while True:
        obs, _, term, trunc, info = penv.step(s2.act_np(params, stats, obs["actor"]))
        frame()
        if term or trunc:
            break
    rend.close()
    assert info["checks"] == row["checks"], (info["checks"], row["checks"])
    assert audit.labels(env.auditor.result()) == row["geo"], (audit.labels(env.auditor.result()), row["geo"])
    verdict = "  ".join(f"{k}: {'yes' if v else 'NO'}" for k, v in info["checks"].items())
    last = frames[-1].copy()
    last[-v1.BAR:] = v1.bar(f"Result: {verdict}", "SUCCESS", 2 * v1.W)
    frames += [last] * 50  # hold 2 s at 25 fps

    raw = path.with_suffix(".raw.mp4")
    h, w = frames[0].shape[:2]
    vw = cv2.VideoWriter(str(raw), cv2.VideoWriter_fourcc(*"mp4v"), 25, (w, h))  # 50 Hz control -> half speed
    for f in frames:
        vw.write(f)
    vw.release()
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(raw), "-c:v", "libx264", "-pix_fmt", "yuv420p",
                    "-crf", "20", "-movflags", "+faststart", str(path)], check=True)
    raw.unlink()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="B1")
    run = ap.parse_args().run
    OUT.mkdir(parents=True, exist_ok=True)
    row, n_ok = pick(run)
    path = OUT / f"{NAME[run[0]].split()[0]}_{run}_success_seed{row['seed']}.mp4"
    render(run, row, n_ok, path)
    print(f"{run}: test seed {row['seed']} ({n_ok}/400 succeed under every scoring) -> {path}", flush=True)


if __name__ == "__main__":
    main()
