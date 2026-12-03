"""Trajectory segments for joint position setpoints: min-jerk timing, joint-space interpolation and
Cartesian straight lines tracked with damped-least-squares IK.

Moved here from scripts/scoop_trajectories.py.
"""

from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

DT = 0.02  # s between reference samples (50 Hz); the sim interpolates to its 2 ms step


def min_jerk(n):
    t = np.linspace(0.0, 1.0, n)
    return 10 * t**3 - 15 * t**4 + 6 * t**5


def joint_segment(qa, qb, T):
    s = min_jerk(max(int(round(T / DT)), 2))[:, None]
    return qa + s * (qb - qa)


def cartesian_segment(arm, q0, pa, Ra, pb, Rb, T):
    """Straight line from (pa, Ra) to (pb, Rb), min-jerk timed, each sample's IK warm-started
    from the previous one. Returns None if IK loses the target."""
    n = max(int(round(T / DT)), 2)
    s = min_jerk(n)
    slerp = Slerp([0, 1], Rotation.from_matrix([Ra, Rb]))
    q, out = q0.copy(), []
    for si in s:
        q, ok = arm.ik(pa + si * (pb - pa), slerp([si]).as_matrix()[0], q, iters=60)
        if not ok:
            return None
        out.append(q.copy())
    return np.array(out)
