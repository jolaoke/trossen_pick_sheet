#!/bin/bash
# Stage 2 v2 relaunch after the A-D and E chain shells died with D3's training finished: evaluate A-D,
# then train E1-E3 from the DAgger warm start (gate already passed) and evaluate every finished run.
cd "$(dirname "$0")/.."
PY=.venv/bin/python
S=trossen_arm_mujoco/scripts/stage2_v2.py
$PY $S eval >> results/stage2_v2/train.log 2>&1 && echo "A-D eval: done" >> results/stage2_v2/train.log || exit 1
$PY $S train --runs E1 E2 E3 >> results/stage2_v2/train_E.log 2>&1 && $PY $S eval >> results/stage2_v2/train_E.log 2>&1 \
  && echo "E eval: done" >> results/stage2_v2/train_E.log
