#!/bin/bash
# Extra checks after run_bench.sh:
#  (1) the int32 / int16 table variants gave a wrong output when their lookup ran on the CPU next to the Neural
#      Engine, so run those models (and the baseline, for reference) with every op on the CPU;
#  (2) one tile with no gaps between runs (3 warm-up, 30 runs), to see the hand-off cost of the GPU variants
#      without the 2 s idle gaps of the main protocol.
# Usage: PY=<python> bash code/run_checks.sh
cd "$(dirname "$0")/.." || exit 1
PY=${PY:-python}
M=smolvlm2_vision_512
mkdir -p logs
run() {  # model-suffix units batch tag extra...
  local v=$1 u=$2 b=$3 t=$4; shift 4
  "$PY" -W ignore code/bench_one.py --model "${M}_$v" --units "$u" --batch "$b" --tag "$t" "$@" > "logs/bench_${v}__${u}__b${b}_${t}.log" 2>&1
  local rc=$?
  echo "$(date '+%H:%M:%S') $v $u b$b $t exit $rc | $(tail -1 "logs/bench_${v}__${u}__b${b}_${t}.log")"
}
run softmax CPU_ONLY 1 cpucheck --warmup 1 --runs 3 --gap 0
run lut-int32 CPU_ONLY 1 cpucheck --warmup 1 --runs 3 --gap 0
run lut CPU_ONLY 1 cpucheck --warmup 1 --runs 3 --gap 0
run softmax CPU_AND_NE 1 steady --runs 30 --gap 0
run scale CPU_AND_NE 1 steady --runs 30 --gap 0
run exp2 CPU_AND_NE 1 steady --runs 30 --gap 0
run softmax-fp32softmax ALL 1 steady --runs 30 --gap 0
run softmax-fp32attention ALL 1 steady --runs 30 --gap 0
run softmax CPU_AND_GPU 1 steady --runs 30 --gap 0
