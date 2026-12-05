"""Stage 1 v2: a video of each controller's representative failure on the test set (docs/stage1_v2.md).

For each controller, the failure mode is its most common combination of failed checks on the
400-episode test set, and the episode is the one whose perturbations are closest (range-normalised)
to the median of that mode's failures. C0-C2 share one episode where all three fail the same way and
C3 succeeds. Each episode is re-simulated from its stored seed and perturbation and must reproduce the
stored checks. Videos (wide view and fingertip close-up side by side, half speed) go to
docs/figures/stage1_v2/videos/.

    .venv/bin/python trossen_arm_mujoco/scripts/stage1_v2_videos.py
"""

from __future__ import annotations

import collections
import json
import os
import subprocess

os.environ.setdefault("MUJOCO_GL", "egl")

import cv2  # noqa: E402
import mujoco  # noqa: E402
import numpy as np  # noqa: E402

from trossen_arm_mujoco.scripts import stage1_v2  # noqa: E402,F401  (v2 settings, effort force signal)
from trossen_arm_mujoco.scripts import stage1 as s1  # noqa: E402
from trossen_arm_mujoco.scoop_env import ScoopEnv  # noqa: E402
from trossen_arm_mujoco.src.ppo_env import REALISTIC_V2  # noqa: E402
from trossen_arm_mujoco.src.scoop_controllers import make_controller  # noqa: E402
from trossen_arm_mujoco.src.scoop_planner import PHASES  # noqa: E402

OUT = s1.FIG / "videos"
W, H, BAR = 640, 480, 56
NAMES = dict(C0="C0 scripted reference", C1="C1 differential IK", C2="C2 admittance",
             C3="C3 hybrid force/position", C4="C4 setpoint-offset force")
FAILED = dict(lifted="not lifted", scooped="not scooped", clamped="not clamped")


def failed(r):
    return tuple(k for k, v in r["checks"].items() if not v)


def norm(r):
    return np.array([(r["perturb"][k] - lo) / (hi - lo) for k, (lo, hi) in REALISTIC_V2.items()])


def pick():
    """{ctrl: (row, mode)}: the representative failure episode of each controller."""
    rows = [json.loads(line) for line in (s1.OUT / "combined_realistic.jsonl").read_text().splitlines()]
    by = {(r["ctrl"], r["seed"]): r for r in rows}
    seeds = sorted({r["seed"] for r in rows})
    modes = {}  # every mode tied for most common (C4's clamp and scoop failures tie)
    for c in s1.CTRLS:
        counts = collections.Counter(failed(by[c, s]) for s in seeds if not by[c, s]["success"]).most_common()
        modes[c] = [k for k, n in counts if n == counts[0][1]]
    mode = {c: modes[c][0] for c in s1.CTRLS}
    shared = [s for s in seeds if by["C3", s]["success"] and all(failed(by[x, s]) == mode[x] for x in ("C0", "C1", "C2"))]
    out = []
    for c in ("C0", "C3", "C4"):
        for md in modes[c]:
            fails = [by[c, s] for s in seeds if failed(by[c, s]) == md]
            centre = np.median([norm(r) for r in fails], axis=0)
            cands = [by[c, s] for s in shared] if c == "C0" else fails
            out.append((min(cands, key=lambda r: np.linalg.norm(norm(r) - centre)), md, len(fails)))
            if c == "C0":  # C0's episode, where C1 and C2 fail the same way
                out += [(by[x, out[0][0]["seed"]], mode[x], sum(failed(by[x, s]) == mode[x] for s in seeds))
                        for x in ("C1", "C2")]
    return sorted(out, key=lambda o: o[0]["ctrl"])


def bar(text_l, text_r, w):
    img = np.full((BAR, w, 3), 245, np.uint8)
    cv2.putText(img, text_l, (12, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (30, 30, 30), 2, cv2.LINE_AA)
    (tw, _), _ = cv2.getTextSize(text_r, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
    cv2.putText(img, text_r, (w - tw - 12, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (30, 30, 30), 2, cv2.LINE_AA)
    return img


def render(env, row, mode, n_mode, path):
    m = env.model
    m.vis.global_.offwidth, m.vis.global_.offheight = max(W, m.vis.global_.offwidth), max(H, m.vis.global_.offheight)
    rend = mujoco.Renderer(m, H, W)
    wide, close = mujoco.MjvCamera(), mujoco.MjvCamera()
    env.reset(seed=row["seed"], options=dict(perturb=row["perturb"]))
    ctrl = make_controller(row["ctrl"], **row["gains"])
    ctrl.reset(env)
    sheet0 = env.sheet_keypoints().mean(axis=0)
    wide.lookat[:] = sheet0 + [0, 0, 0.06]
    wide.distance, wide.azimuth, wide.elevation = 0.5, 215, -18
    close.distance, close.azimuth, close.elevation = 0.2, 0, -8  # side-on to the fingers
    p = row["perturb"]
    title = f"{NAMES[row['ctrl']]}: {' + '.join(FAILED[k] for k in mode)}"
    note = (f"table {p['table_dz'] * 1e3:+.1f} mm, aim {p['aim'] * 1e3:+.1f} mm, finger-paper mu {p['mu_tip_paper']:.2f}, "
            f"sheet {p['young'] / 1e9:.1f} GPa   |   test seed {row['seed']}, mode in {n_mode}/400")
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
        img = np.vstack([bar(title, f"t = {env.data.time:4.2f} s   {ph}", 2 * W), np.hstack(views),
                         bar(note, "", 2 * W)])
        cv2.putText(img, "close-up", (W + 12, BAR + 28), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
        frames.append(img)

    frame()
    while True:
        _, _, term, trunc, info = env.step(ctrl.act(env))
        frame()
        if term or trunc:
            break
    rend.close()
    assert info["checks"] == row["checks"], (row["ctrl"], row["seed"], info["checks"], row["checks"])
    verdict = "  ".join(f"{k}: {'yes' if v else 'NO'}" for k, v in info["checks"].items())
    last = frames[-1].copy()
    last[-BAR:] = bar(f"Result: {verdict}", "FAILED", 2 * W)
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
    OUT.mkdir(parents=True, exist_ok=True)
    env = ScoopEnv()
    for row, mode, n in pick():
        c = row["ctrl"]
        path = OUT / f"{c}_failure_{'_'.join(mode)}.mp4"
        if path.exists():
            continue
        render(env, row, mode, n, path)
        print(f"{c}: seed {row['seed']}, failed {mode} ({n}/400 test episodes) -> {path}", flush=True)


if __name__ == "__main__":
    main()
