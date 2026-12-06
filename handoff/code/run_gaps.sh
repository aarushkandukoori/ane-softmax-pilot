#!/bin/bash
# Experiment A with 2 s idle gaps between passes (the Section 3.3 protocol of Yang et al. used in the earlier pilots),
# for one tile and one full image (17 tiles): shows what an idle GPU and Neural Engine cost on each call.
# 3 warm-up and 10 measured passes. Usage: bash code/run_gaps.sh
cd "$(dirname "$0")/.." || exit 1
mkdir -p results/gaps logs
for b in 1 17; do
  for m in surface copy16 full cmsplit; do
    ./handoff run --pilot "$PWD" --mode $m --chunk $b --tiles $b --warmup 3 --iters 10 --gap 2 \
      --out results/gaps/${m}__b${b}.json >> logs/run_gaps.log 2>&1
    echo "$(date '+%H:%M:%S') $m b$b gap2 exit $? | $(tail -1 logs/run_gaps.log)"
  done
done
touch logs/run_gaps.done
