#!/bin/bash
# Experiment A: hand-off cost for one chunk of b tiles, every way of handing S over, plus the Core ML references.
# Back to back (no gaps), 5 warm-up passes and 30 measured passes per setting, one fresh process per setting.
# Usage (from anywhere): bash code/run_handoff.sh
cd "$(dirname "$0")/.." || exit 1
mkdir -p results/handoff logs
for b in 1 2 4 8 17; do
  for m in surface plain copy16 copy32 full cmsplit stageA; do
    ./handoff run --pilot "$PWD" --mode $m --chunk $b --tiles $b --warmup 5 --iters 30 \
      --out results/handoff/${m}__b${b}.json >> logs/run_handoff.log 2>&1
    echo "$(date '+%H:%M:%S') $m b$b exit $? | $(tail -1 logs/run_handoff.log)"
  done
done
touch logs/run_handoff.done
