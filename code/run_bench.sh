#!/bin/bash
# All timing runs, one fresh process per (variant, compute units, batch), back to back, so every variant is
# measured under the same conditions. Usage (from anywhere): PY=<python> bash code/run_bench.sh
cd "$(dirname "$0")/.." || exit 1
PY=${PY:-python}
M=smolvlm2_vision_512
mkdir -p logs
run() {  # model-suffix units batch
  "$PY" -W ignore code/bench_one.py --model "${M}_$1" --units "$2" --batch "$3" > "logs/bench_$1__$2__b$3.log" 2>&1
  local rc=$?
  echo "$(date '+%H:%M:%S') $1 $2 b$3 exit $rc | $(tail -1 "logs/bench_$1__$2__b$3.log")"
}
# one full image (17 tiles, one batch call), Section 3.3 protocol
run softmax CPU_AND_NE 17
run scale CPU_AND_NE 17
run exp2 CPU_AND_NE 17
run lut CPU_AND_NE 17
run lut-int16 CPU_AND_NE 17
run softmax-fp32softmax CPU_AND_NE 17
run softmax-fp32softmax ALL 17
run softmax-fp32attention ALL 17
run softmax CPU_AND_GPU 17
# one tile, same protocol (adds the two slowest configurations, which are tile-only)
run softmax CPU_AND_NE 1
run scale CPU_AND_NE 1
run exp2 CPU_AND_NE 1
run lut CPU_AND_NE 1
run lut-int16 CPU_AND_NE 1
run lut-int32 CPU_AND_NE 1
run softmax-fp32softmax CPU_AND_NE 1
run softmax-fp32softmax ALL 1
run softmax-fp32attention ALL 1
run softmax-fp32attention CPU_AND_NE 1
run softmax CPU_AND_GPU 1
touch logs/bench.done
