"""The scoop-and-lift task definition used by the controller tests.

The values live in ``trossen_arm_mujoco/config/scoop_task.json`` (chosen by the pose sweep,
docs/pose_sweep.md). Physical parameters that belong to the world, such as the fingertip-table
friction of 0.3, are in the scene XML instead. Units are SI (m, s, N) except angles (deg).

Usage:
    from trossen_arm_mujoco.src.scoop_task import load_task
    task = load_task()
    task.grasp.approach_deg  # 80
"""

from __future__ import annotations

import json
from dataclasses import dataclass, fields
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PATH = ROOT / "trossen_arm_mujoco" / "config" / "scoop_task.json"


@dataclass(frozen=True)
class Grasp:
    opening_per_carriage_m: float  # per-carriage gripper command; gap between the faces ~ 2x - 1.3 mm
    approach_deg: float  # gripper angle to the table, 90 = fingers straight down
    fingertip_bend_deg: float  # compliant fingertip hinge rotation when the close starts
    fingertip_press_m: float  # compliant fingertip's lowest point commanded below the table (gives the bend)
    tip_outside_edge_m: float  # where the unbent compliant fingertip lands, outside the sheet edge
    grasp_point: str


@dataclass(frozen=True)
class Gripper:
    closed_m: float  # closed command per carriage (negative closed offset, as on the real robot)
    close_s: float
    squeeze_s: float


@dataclass(frozen=True)
class Arm:
    start: str
    lower_while_closing_fraction: float  # of the compliant tip's rise along the tilted closing axis
    extra_push_while_closing_m: float


@dataclass(frozen=True)
class Phases:
    approach_s: float
    descend_s: float
    peel_m: float
    peel_s: float
    lift_speed_m_s: float
    hold_s: float


@dataclass(frozen=True)
class Lift:
    ee_height_m: float  # ee_site above the table at the top
    pitch_level_at_m: float  # pitch turns toward level in proportion to height, reaching it here


@dataclass(frozen=True)
class Randomization:
    shift_along_edge_m: float  # uniform +-
    yaw_deg: float  # uniform +-, sheet turned about its centre
    aim_error_m: float  # uniform +-, perpendicular to the edge


@dataclass(frozen=True)
class Success:
    grip_min_n: float  # lifted: both fingers touch the paper with at least this throughout the hold
    scoop_normal_z: float  # scooped: paper force on the tip points at least this far downward...
    scoop_min_s: float  # ...for at least this long during the close
    clamp_along: float  # clamped: force-weighted share along the closing axis, both fingers, opposite


@dataclass(frozen=True)
class ScoopTask:
    name: str
    description: str
    scene: Path
    grasp: Grasp
    gripper: Gripper
    arm: Arm
    phases: Phases
    lift: Lift
    randomization: Randomization
    success: Success


def _build(cls, data: dict):
    names = {f.name for f in fields(cls)}
    unknown = set(data) - names
    if unknown:
        raise ValueError(f"{cls.__name__}: unknown keys {sorted(unknown)}")
    return cls(**data)


def load_task(path: str | Path = DEFAULT_PATH) -> ScoopTask:
    """Read and validate the task file."""
    raw = json.loads(Path(path).read_text())
    parts = {"grasp": Grasp, "gripper": Gripper, "arm": Arm, "phases": Phases, "lift": Lift,
             "randomization": Randomization, "success": Success}
    return ScoopTask(name=raw["name"], description=raw["description"], scene=ROOT / raw["scene"],
                     **{k: _build(cls, raw[k]) for k, cls in parts.items()})
