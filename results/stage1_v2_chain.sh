#!/bin/bash
# Stage 1 v2 (docs/stage1_v2.md): tuning, test set, the v2 PPO environment checks that need the
# tuned gains, one-at-a-time sweeps, nominal check and report. Re-running resumes from the jsonl files.
cd "$(dirname "$0")/.."
PY=.venv/bin/python
S=trossen_arm_mujoco/scripts/stage1_v2.py
S2=trossen_arm_mujoco/scripts/stage2_v2.py
$PY $S tune --ctrl C1 && $PY $S tune --ctrl C2 C3 C4 && $PY $S combined \
  && $PY $S2 check && $PY $S2 check_zero \
  && $PY $S oat && $PY $S check && $PY $S report
