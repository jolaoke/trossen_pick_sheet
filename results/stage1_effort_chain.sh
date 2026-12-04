#!/bin/bash
# Stage 1 rerun with actuator_force as the force signal; starts once the tracking-error chain ends
set -e
cd /home/charlotte/trossen_pick_sheet
while pgrep -f "stage1_chain.sh" >/dev/null; do sleep 10; done
export SCOOP_FORCE_SIGNAL=effort
S=trossen_arm_mujoco/scripts/stage1.py
.venv/bin/python $S check
.venv/bin/python $S trace
.venv/bin/python $S combined
.venv/bin/python $S oat
.venv/bin/python $S report
echo CHAIN DONE
