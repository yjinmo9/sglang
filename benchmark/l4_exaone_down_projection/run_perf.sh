#!/usr/bin/env bash
set -euo pipefail
cd /workspace/down-results
export PATH=/opt/sglang/bin:$PATH PYTHONPATH=/workspace/sglang-down-goal/python
export AB_OUTPUT=/workspace/down-results/model AB_PROMPTS=/workspace/down-results/input-256.jsonl
model=/root/.cache/huggingface/hub/models--LGAI-EXAONE--EXAONE-4.0-1.2B/snapshots/3abf2810673c7c0778df64a73c2d52eab32d91c4
mkdir -p model
# Five adjacent pairs, reversing order each pair; first four runs form ABBA.
order=(baseline candidate candidate baseline baseline candidate candidate baseline baseline candidate)
index=0
for variant in "${order[@]}"; do
  index=$((index+1))
  export AB_RUN=perf-${index}-${variant}
  backend=torch
  if [[ $variant == candidate ]]; then backend=gemv; fi
  nvidia-smi --query-gpu=timestamp,power.limit,power.draw,temperature.gpu,clocks.sm,clocks.mem,utilization.gpu --format=csv -l 1 >model/${AB_RUN}-gpu.csv &
  telemetry=$!
  trap 'kill "$telemetry" 2>/dev/null || true' EXIT
  timeout --kill-after=15 240 python -u model_ab.py --model-path "$model" --dtype bfloat16 --kv-cache-dtype fp8_e4m3 --attention-backend triton --disable-prefill-cuda-graph --context-length 1024 --mem-fraction-static .70 --batch-size 1 --input-len 256 --output-len 48 --bf16-gemm-backend "$backend" --result-filename '' >model/${AB_RUN}.log 2>&1
  kill "$telemetry" 2>/dev/null || true
  wait "$telemetry" 2>/dev/null || true
  trap - EXIT
  test -s model/${AB_RUN}.json
  echo "$AB_RUN complete"
done
