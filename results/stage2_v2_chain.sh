#!/bin/bash
# Stage 2 v2 (docs/stage2_v2.md): E's warm start and gate, then the queue A1..E3 (with continuation),
# then evaluation on Stage 1 v2's test set. Stops if E's gate fails. Re-running resumes.
cd "$(dirname "$0")/.."
PY=.venv/bin/python
S=trossen_arm_mujoco/scripts/stage2_v2.py
G=results/stage2_v2/bc/gate.json
[ -f "$G" ] || $PY $S bc || exit 1
$PY -c "import json,sys; g=json.load(open('$G')); print('gate', g); sys.exit(0 if g['success'] >= 0.9 else 1)" \
  || { echo "E's gate failed: the warm start needs more data or a larger network (docs/stage2_v2.md)"; exit 1; }
$PY $S train && $PY $S eval
