#!/bin/bash
# Export every variant, one process each.
# Usage: PY=<python with coremltools 9.0 and torch 2.7.0> bash code/run_exports.sh
cd "$(dirname "$0")/.." || exit 1
PY=${PY:-python}
mkdir -p logs
ex() {  # name args...
  local n=$1; shift
  "$PY" -W ignore code/export_variant.py --size 512 "$@" > "logs/export_$n.log" 2>&1
  echo "$(date '+%H:%M:%S') export $n exit $?"
}
ex softmax --mode softmax
ex scale --mode scale
ex exp2 --mode exp2
ex lut --mode lut
ex softmax-fp32softmax --mode softmax --fp32 softmax
ex softmax-fp32attention --mode softmax --fp32 attention
ex lut-int32 --mode lut --lut-index-dtype int32
ex lut-int16 --mode lut --lut-index-dtype int16
