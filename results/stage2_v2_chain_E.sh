#!/bin/bash
# Stage 2 v2, combination E: train E1-E3 from the DAgger warm start (only if its teacher-relative gate
# passed), then evaluate them on the test set with the Stage 1 v2 audit attached. Re-running resumes.
cd "$(dirname "$0")/.."
PY=.venv/bin/python
S=trossen_arm_mujoco/scripts/stage2_v2.py
G=results/stage2_v2/bc/gate.json
$PY -c "import json,sys; g=json.load(open('$G')); print('gate', g); sys.exit(0 if g['success'] >= g['need'] else 1)" \
  || { echo "E's gate has not passed"; exit 1; }
$PY $S train --runs E1 E2 E3 && echo "E train: done" \
  && $PY $S eval --runs E1 E2 E3 --workers 32 && echo "E eval: done"
