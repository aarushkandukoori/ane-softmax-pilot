#!/bin/bash
# Control runs: what does handing the 24 MiB score tensor out of Core ML cost, and who pays for it?
# (a) export the control model blk_stageA_noS (S reduced to its row maximum inside the model) and read its compute plan;
# (b) Neural Engine stage only, one predict per tile, 17 tiles per pass, back to back (5 warm-up, 30 passes), two
#     rounds: default outputs with and without S, IOSurface-backed outputs, outputs written into plain Metal buffers.
#     The CPU time of the system's Neural Engine daemon (aned) is read with ps before and after each run.
# Usage: bash code/run_control.sh   (needs the models from export_block.py and a built ./handoff)
cd "$(dirname "$0")/.." || exit 1
PY=${PY:-.venv/bin/python}
mkdir -p results/control logs
"$PY" -W ignore code/export_block.py --only-noS > logs/export_noS.log 2>&1; echo "export noS exit $?"
"$PY" -W ignore code/compute_plan.py blk_stageA_noS --units CPU_AND_NE > logs/compute_plan_noS.log 2>&1; echo "plan exit $? $(tail -1 logs/compute_plan_noS.log)"
./handoff compile --pilot "$PWD" > logs/compile.log 2>&1; echo "compile exit $?"
aned() { ps -o time= -p "$(pgrep -x aned | head -1)" | tr -d ' '; }
for round in 1 2; do
  for m in stageA noS surfaceA plainA; do
    a0=$(aned)
    ./handoff run --pilot "$PWD" --mode $m --single --chunk 17 --tiles 17 --warmup 5 --iters 30 \
      --out results/control/r${round}__${m}.json >> logs/run_control.log 2>&1
    rc=$?
    a1=$(aned)
    echo "{\"round\": $round, \"mode\": \"$m\", \"aned_cpu_before\": \"$a0\", \"aned_cpu_after\": \"$a1\", \"predicts\": $((35*17))}" >> results/control/aned_cpu.jsonl
    echo "$(date '+%H:%M:%S') r$round $m exit $rc aned $a0 -> $a1 | $(tail -1 logs/run_control.log)"
  done
done
touch logs/run_control.done
