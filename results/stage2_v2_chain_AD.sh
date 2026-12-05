#!/bin/bash
# Stage 2 v2: combinations A-D (3 seeds each) while E's warm start is being decided; E1-E3 follow later.
cd "$(dirname "$0")/.."
PY=.venv/bin/python
S=trossen_arm_mujoco/scripts/stage2_v2.py
$PY $S train --runs A1 B1 C1 D1 A2 B2 C2 D2 A3 B3 C3 D3 && $PY $S eval
