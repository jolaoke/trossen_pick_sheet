#!/bin/bash
# Stage 2 v2, combination E: after the A-D chain exits, train E1-E3 from the DAgger warm start (only if
# its teacher-relative gate passed), then evaluate every finished run. Re-running resumes.
cd "$(dirname "$0")/.."
PY=.venv/bin/python
S=trossen_arm_mujoco/scripts/stage2_v2.py
G=results/stage2_v2/bc/gate.json
$PY -c "import json,sys; g=json.load(open('$G')); print('gate', g); sys.exit(0 if g['success'] >= g['need'] else 1)" \
  || { echo "E's gate has not passed"; exit 1; }
while pgrep -f stage2_v2_chain_AD.sh > /dev/null; do sleep 60; done
$PY $S train --runs E1 E2 E3 && $PY $S eval
