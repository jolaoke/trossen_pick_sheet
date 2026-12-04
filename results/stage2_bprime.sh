#!/bin/bash
# Stage 2 B' (combination E: joint residual on the effort-retuned C3), two seeds matched to B1/B2.
# Waits for the main chain (training A1-D2, then its evaluation) to exit, then trains and evaluates E1 E2.
# Re-running this script resumes where it stopped.
cd "$(dirname "$0")/.."
PY=.venv/bin/python
S=trossen_arm_mujoco/scripts/stage2.py
while pgrep -f stage2_chain.sh > /dev/null; do sleep 60; done
$PY $S train --runs E1 E2 && $PY $S eval --runs E1 E2
