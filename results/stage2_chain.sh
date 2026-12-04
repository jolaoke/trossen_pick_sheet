#!/bin/bash
# Stage 2: training queue, then evaluation of every run on Stage 1's combined sets.
# Re-running this script resumes where it stopped.
cd "$(dirname "$0")/.."
PY=.venv/bin/python
S=trossen_arm_mujoco/scripts/stage2.py
$PY $S train && $PY $S eval
