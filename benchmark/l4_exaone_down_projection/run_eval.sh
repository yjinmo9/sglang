#!/usr/bin/env bash
set -euo pipefail
cd /workspace/down-results
export PATH=/opt/sglang/bin:$PATH
export PYTHONPATH=/workspace/sglang-down-goal/python
variant=${1:?baseline or candidate}
count=${2:-16}
backend=torch
if [[ "$variant" == candidate ]]; then backend=gemv; fi
mkdir -p "eval-$variant-$count"
server_pid=''
cleanup() {
  if [[ -n "$server_pid" ]]; then
    kill -TERM -- "-$server_pid" 2>/dev/null || true
    wait "$server_pid" 2>/dev/null || true
  fi
}
trap cleanup EXIT INT TERM
setsid timeout --kill-after=20 3600 python -u -m sglang.launch_server \
  --model-path /root/.cache/huggingface/hub/models--LGAI-EXAONE--EXAONE-4.0-1.2B/snapshots/3abf2810673c7c0778df64a73c2d52eab32d91c4 \
  --host 127.0.0.1 --port 30000 --random-seed 0 --dtype bfloat16 --kv-cache-dtype fp8_e4m3 \
  --attention-backend triton --disable-prefill-cuda-graph --context-length 4096 \
  --mem-fraction-static 0.70 --max-running-requests 1 --cuda-graph-max-bs-decode 1 \
  --disable-overlap-schedule --disable-radix-cache --bf16-gemm-backend "$backend" \
  > "eval-$variant-$count/server.log" 2>&1 &
server_pid=$!
ready=0
for ((i=0;i<120;i++)); do
  if curl --silent --fail http://127.0.0.1:30000/health > /dev/null; then ready=1; break; fi
  if ! kill -0 "$server_pid" 2>/dev/null; then tail -40 "eval-$variant-$count/server.log"; exit 1; fi
  sleep 2
done
if [[ "$ready" != 1 ]]; then tail -40 "eval-$variant-$count/server.log"; exit 1; fi
timeout --kill-after=10 3000 sgl-eval run gsm8k \
  --base-url http://127.0.0.1:30000/v1 --from-dataset gsm8k-combined.jsonl \
  --num-examples "$count" --num-threads 1 --max-tokens 1024 --temperature 0 \
  --seed 0 --chat-template-kwarg enable_thinking=false \
  --out-dir "eval-$variant-$count" > "eval-$variant-$count/evaluator.log" 2>&1
