# Softmax on the Apple Neural Engine - a pilot of two ideas

Softmax is a large part of attention time on mobile NPUs. This pilot tries two ideas for making it cheaper on the
Apple Neural Engine (ANE), using only Apple's public tools (Core ML and coremltools 9.0):

1. **A lookup-table exponential**, the approach Hao et al. use on Qualcomm Hexagon NPUs
   ([EuroSys 2026, arXiv 2509.23324](https://arxiv.org/abs/2509.23324)).
2. **Running softmax on the CPU or GPU** instead of the Neural Engine. On Apple chips the CPU, GPU and ANE share
   one memory pool.

Model - the SmolVLM2-500M vision encoder (vision tower and connector, 98.2 M parameters, real weights, fp16).
Machine - Apple M4 MacBook Pro, macOS 26.5.2. Timing follows Section 3.3 of Yang et al.
([arXiv 2610.40039](https://arxiv.org/abs/2610.40039)): a fresh process per setting, 3 warm-up runs, then 10
runs 2 s apart. One SmolVLM2 image is 17 tiles of 512x512, sent as one Core ML batch call.

This is a pilot with one model, one laptop and one run of 10 timings per setting.

**Part 2 - handing the engine's output to the GPU ([handoff/](handoff/README.md)).** A follow-up pilot on one attention
block tests whether the engine's output can reach the GPU with no copy (it can, through IOSurface-backed Core ML output
backings) and whether a two-stage pipeline hides the rest (with zero copy, a pipelined engine-then-GPU split took 14 to
31% less time per image than running the stages one after the other). Apple's public APIs only.

![Encoder time for each way of computing softmax](figures/fig_softmax_options.png)

## Results

| How softmax is computed | Where Core ML runs it | One image (ms) | One tile (ms) | Output error |
|---|---|---|---|---|
| Core ML softmax op (baseline) | Neural Engine | 891 | 59 | 0.89% |
| No softmax (ablation, not a model) | Neural Engine | 544 | 40 | - |
| Softmax written out with exp2 | Neural Engine | 969 | 65 | 0.90% |
| Explicit lookup table, uint16 index | gather on the engine, index cast on the CPU | timed out | 3715 | 0.91% |
| Explicit lookup table, int32 index (converter default; int16 the same) | CPU | not run | 1412 | 61% (wrong) |
| Softmax kept in fp32, CPU and engine allowed | CPU | 3179 | 437 | 0.88% |
| Softmax kept in fp32, all units allowed | GPU | 795 | 166 | 0.89% |
| Attention core kept in fp32, all units allowed | GPU | 646 | 121 | 0.88% |
| Whole encoder, CPU and GPU allowed | GPU | 1164 | 81 | 0.15% |

Output error = relative L2 difference from the fp32 PyTorch output of the same encoder on the same input.
Times are means of 10 runs (standard deviations are in `results/summary.csv`).

## What the numbers say

- **The ANE already has a lookup table for the exponential.** Bryngelson's reverse-engineering guide
  ([arXiv 2606.22283](https://arxiv.org/abs/2606.22283), Sec. 3.5) finds that exp, exp2 and softmax run through the
  engine's own 33-knot piecewise-linear table. Writing softmax out with exp2 kept everything on the engine but was
  8.7% slower per image. An explicit table (a gather from 4096 fp16 entries of 2^(-i/256)) is accurate on its own
  (in fp32 PyTorch it moves the output by 0.16%), but Core ML cannot build the integer table index on the engine.
- **Moving work to the GPU pays only with a batch.** Core ML has no way to choose the unit of one op. Keeping an op
  in fp32 (coremltools `FP16ComputePrecision` with an `op_selector`) moves it off the fp16-only engine, and
  `MLComputePlan` shows where it went. On the GPU, softmax saved 10.8% per image and the whole attention core saved
  27.5%, about 70% of the 348 ms softmax cost. For a single tile both were slower than the baseline.
- **Softmax on the ANE looks memory-bound.** Each softmax reads and writes a 24 MiB score tensor per tile. Moving
  those once per softmax for 17 tiles is 10.3 GB, about 30 GB/s over the measured 348 ms, close to the 24 GB/s the
  guide measures for a standalone activation op on the M5 (Table 9.1). This is an estimate, not a measurement.

## Checks

- **Where the wrong output comes from.** With every op on the CPU, both table versions gave the same wrong output
  (cosine 0.78; the baseline on the CPU gives 0.992), while the uint16 version with its gathers on the engine was
  right. That points to the gather when Core ML runs it on the CPU. Not traced further.
- **One tile without the 2 s gaps** (back to back, 30 runs): baseline 52.6 ms, softmax on the GPU 66.3 ms, attention
  core on the GPU 59.8 ms. The GPU versions are still slower for a single tile.

## Layout

- `code/smolvlm_vision.py` the encoder in plain PyTorch, with each way of computing softmax
- `code/export_variant.py` Core ML export (fp16; `--fp32 softmax|attention`; `--lut-index-dtype`)
- `code/compute_plan.py` where Core ML places each op, from `MLComputePlan`
- `code/bench_one.py`, `code/run_bench.sh`, `code/run_checks.sh` timing and output checks
- `code/summarize.py`, `code/make_figure.py` the table and the figure
- `results/` every run (`runs/`), placements (`compute_plan/`), exports (`exports/`) and the summary

## Run it

Needs an Apple silicon Mac with macOS 15 or newer and Python 3.12.

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
HF_HOME=hf-cache .venv/bin/python code/fetch_vision_weights.py   # vision tower + connector only, 393 MB
.venv/bin/python code/make_ref.py --size 512                     # fixed input, fp32 reference, table check
PY=.venv/bin/python bash code/run_exports.sh                     # Core ML exports, about 200 MB each
.venv/bin/python code/compute_plan.py smolvlm2_vision_512_softmax smolvlm2_vision_512_exp2 \
  smolvlm2_vision_512_lut smolvlm2_vision_512_lut-int32 smolvlm2_vision_512_softmax-fp32softmax \
  smolvlm2_vision_512_softmax-fp32attention --units CPU_AND_NE ALL
PY=.venv/bin/python bash code/run_bench.sh
PY=.venv/bin/python bash code/run_checks.sh                         # CPU-only and no-gap checks
.venv/bin/python code/summarize.py && .venv/bin/python code/make_figure.py
```

The peak process footprint (phys_footprint) in the 17-tile runs was 0.27 GiB for the baseline, 0.75 GiB with
softmax on the GPU, 4.7 GiB with the attention core on the GPU and 5.7 GiB with softmax on the CPU.

## Limits

- One model, one laptop, one run of 10 timings per setting; the machine was shared.
- Softmax time on the engine comes from an ablation (softmax swapped for one multiply), not a profile. The
  engine's per-op hardware counters are not readable from a normal app (guide, Ch. 33).
- No private interface was used, so the engine's programmable table and its fused attention layer were not tried.
- Whether Core ML overlaps the engine and the GPU across the 17 tiles was not traced.
- No energy measurement and no iPhone run.

## References

- Z. Hao et al. Scaling LLM Test-Time Compute with Mobile NPU on Smartphones. EuroSys 2026. arXiv 2509.23324.
- H. Yang et al. How Far Are We From On-Device VLM Inference? A Measurement Study on Edge NPUs. arXiv 2610.40039.
- S. H. Bryngelson. Apple Neural Engine: Architecture, Programming, and Performance. arXiv 2606.22283.
- ANEForge, https://github.com/sbryngelson/ANEForge
- A. Benazir, F. X. Lin. Benchmarking and Characterization of Large Language Model Inference on Apple Silicon.
  POMACS 2025, doi 10.1145/3771563.

Model weights - [HuggingFaceTB/SmolVLM2-500M-Video-Instruct](https://huggingface.co/HuggingFaceTB/SmolVLM2-500M-Video-Instruct)
(Apache 2.0), commit 4cde9d2.

Made by Aarush Kandukoori
