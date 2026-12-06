#!/bin/bash
# Experiment B: a stream of 4 images (68 tiles) in chunks of c tiles, Neural Engine then GPU one after the other
# (seq) or double-buffered so the Neural Engine works on chunk i+1 while the GPU works on chunk i (pipe).
# Two rounds, the second in reverse order. 3 warm-up and 15 measured passes per setting, back to back.
# Usage: bash code/run_pipeline.sh
cd "$(dirname "$0")/.." || exit 1
mkdir -p results/pipeline logs
configs=()
for c in 1 2 4 8 17; do
  configs+=("surface seq $c" "surface pipe $c" "copy16 seq $c" "copy16 pipe $c" "full seq $c" "cmsplit seq $c")
done
run() {  # round mode schedule chunk
  ./handoff run --pilot "$PWD" --mode $2 --schedule $3 --chunk $4 --tiles 68 --warmup 3 --iters 15 \
    --out results/pipeline/r$1__$2__$3__c$4.json >> logs/run_pipeline.log 2>&1
  echo "$(date '+%H:%M:%S') r$1 $2 $3 c$4 exit $? | $(tail -1 logs/run_pipeline.log)"
}
for cfg in "${configs[@]}"; do run 1 $cfg; done
for (( i=${#configs[@]}-1; i>=0; i-- )); do run 2 ${configs[$i]}; done
touch logs/run_pipeline.done
