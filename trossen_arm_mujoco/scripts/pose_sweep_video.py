"""Video of the pose sweep's recommended grasp (docs/pose_sweep.md): 34 mm per carriage, 80° approach,
50° fingertip bend, tip 12 mm outside the edge. Same episode as the pose_sweep_recommended.png figure
(paper at the nominal placement, the v2 calibration's press depth), wide view and fingertip close-up
side by side, half speed. Output: docs/figures/pose_sweep/pose_sweep.mp4.

    MUJOCO_GL=egl .venv/bin/python trossen_arm_mujoco/scripts/pose_sweep_video.py
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import cv2  # noqa: E402
import mujoco  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pose_sweep_figures as psf  # noqa: E402
from pose_sweep_figures import REC, V2, ts  # noqa: E402
from scoop_trajectories import DT  # noqa: E402

W, H, BAR = 640, 480, 56
FPS, FRAME_DT = 25, 0.02  # 0.02 s of sim per frame at 25 fps: half speed


def bar(text_l, text_r, w):
    img = np.full((BAR, w, 3), 245, np.uint8)
    cv2.putText(img, text_l, (12, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (30, 30, 30), 2, cv2.LINE_AA)
    (tw, _), _ = cv2.getTextSize(text_r, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
    cv2.putText(img, text_r, (w - tw - 12, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (30, 30, 30), 2, cv2.LINE_AA)
    return img


def main():
    ts._init_worker(ts.V2_TIP_TABLE_MU)
    sim = ts.SIM
    m, d = sim.m, sim.d
    press = json.loads((V2 / "calibration.json").read_text())[f"{REC[0]},{REC[1]},{REC[2]}"]["press_mm"]
    mujoco.mj_resetData(m, d)
    edge = sim.place_paper(0.0, 0.0)
    (q_ref, g_ref, phase), _ = ts.plan(sim, REC[0], REC[1], press, edge, 0.0, tip_out_mm=REC[3])
    m.actuator_ctrlrange[6, 1] = max(sim.ctrl_max0, REC[0] / 1e3)
    d.qpos[:6] = q_ref[0]; d.qpos[6] = d.qpos[8] = g_ref[0]; d.ctrl[:6] = q_ref[0]; d.ctrl[6] = g_ref[0]
    mujoco.mj_forward(m, d)
    t_ref = np.arange(len(q_ref)) * DT

    m.vis.global_.offwidth, m.vis.global_.offheight = max(W, m.vis.global_.offwidth), max(H, m.vis.global_.offheight)
    rend = mujoco.Renderer(m, H, W)
    wide, close = mujoco.MjvCamera(), mujoco.MjvCamera()
    wide.lookat[:] = edge + [0, 0, 0.09]
    wide.distance, wide.azimuth, wide.elevation = 0.6, 215, -18
    close.distance, close.azimuth, close.elevation = 0.16, 180, -6  # the figure's close-up, following the gripper
    title = f"Recommended grasp: {REC[0]} mm per carriage, {REC[1]} deg approach, {REC[2]} deg bend, tip {REC[3]} mm out"
    note = f"pose sweep (docs/pose_sweep.md), fingertip pressed {press:.1f} mm below the table, scripted trajectory"
    frames, next_t = [], 0.0
    while d.time < t_ref[-1]:
        if d.time >= next_t - 1e-9:
            next_t += FRAME_DT
            ee = d.site_xpos[sim.arm.site]
            close.lookat[:] = [edge[0], edge[1] - 0.005, max(ee[2] - 0.03, 0.012)]
            views = []
            for cam in (wide, close):
                rend.update_scene(d, cam)
                rend.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = False
                views.append(rend.render()[:, :, ::-1].copy())
            ph = ts.PHASES[int(phase[min(int(d.time / DT), len(phase) - 1)])]
            img = np.vstack([bar(title, f"t = {d.time:4.2f} s   {ph}", 2 * W), np.hstack(views), bar(note, "", 2 * W)])
            cv2.putText(img, "close-up", (W + 12, BAR + 28), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
            frames.append(img)
        d.ctrl[:6] = [np.interp(d.time, t_ref, q_ref[:, j]) for j in range(6)]
        d.ctrl[6] = np.interp(d.time, t_ref, g_ref)
        mujoco.mj_step(m, d)
    rend.close()

    parts, _ = sim.contact_detail()
    grip = min(parts["L"][0], parts["tip"][0] + parts["prox"][0])
    lifted = grip >= ts.GRIP_MIN_N
    last = frames[-1].copy()
    last[-BAR:] = bar(f"Result: sheet held at the end, {grip:.2f} N on the weaker finger "
                      f"(success needs >= {ts.GRIP_MIN_N} N)", "SUCCESS" if lifted else "FAILED", 2 * W)
    frames += [last] * (2 * FPS)  # hold 2 s

    out = psf.FIG / "pose_sweep.mp4"
    raw = out.with_suffix(".raw.mp4")
    h, w = frames[0].shape[:2]
    vw = cv2.VideoWriter(str(raw), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (w, h))
    for f in frames:
        vw.write(f)
    vw.release()
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(raw), "-c:v", "libx264", "-pix_fmt", "yuv420p",
                    "-crf", "20", "-movflags", "+faststart", str(out)], check=True)
    raw.unlink()
    print(f"grip {grip:.3f} N, {'success' if lifted else 'FAILED'} -> {out}")


if __name__ == "__main__":
    main()
