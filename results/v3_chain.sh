#!/bin/bash
# Protocol v3 (docs/stage1_v3.md, docs/stage2_v3.md): Stage 1 v3, the Stage 2 v3 checks with the v3 gains,
# E's warm start, the 15 training runs and the evaluation. Stops at the first failed step or check.
# Re-running resumes (every step skips work already done). Log: results/v3.log.
cd "$(dirname "$0")/.."
PY=.venv/bin/python
S1=trossen_arm_mujoco/scripts/stage1_v3.py
S2=trossen_arm_mujoco/scripts/stage2_v3.py
set -o pipefail
step() { echo "=== $(date '+%d %b %H:%M') $*"; }

step "Stage 1 v3"
$PY $S1 check && $PY $S1 tune --ctrl C1 && $PY $S1 tune --ctrl C2 C3 C4 && $PY $S1 combined && $PY $S1 oat \
  && $PY $S1 report || { echo "Stage 1 v3 FAILED"; exit 1; }
step "Stage 1 v3: done"

step "Stage 2 v3 checks"
$PY $S2 check 2>&1 | tee /dev/stderr | grep -q DIFFERENT && { echo "determinism check FAILED"; exit 1; }
$PY $S2 check_zero --n 20 2>&1 | tee /dev/stderr | grep -q "ALL IDENTICAL" || { echo "zero-residual check FAILED"; exit 1; }

step "E's warm start"
G=results/stage2_v3/bc/gate.json
[ -f results/stage2_v3/bc/E_bc.zip ] || $PY $S2 bc || { echo "bc FAILED"; exit 1; }
$PY $S2 dagger || { echo "dagger FAILED"; exit 1; }
if $PY -c "import json,sys; g=json.load(open('$G')); print('gate', g); sys.exit(0 if g['success'] >= g['need'] else 1)"; then
  RUNS=""  # the whole queue
else
  echo "E's gate did not pass: training A-D only, E on hold"
  RUNS="--runs A1 B1 C1 D1 A2 B2 C2 D2 A3 B3 C3 D3"
fi

step "Stage 2 v3 training"
$PY $S2 train $RUNS || { echo "training FAILED"; exit 1; }
step "Stage 2 v3 evaluation"
$PY $S2 eval --workers 32 || { echo "evaluation FAILED"; exit 1; }
step "v3: done"
