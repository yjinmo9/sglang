#!/usr/bin/env bash
set -euo pipefail
cd /workspace/down-results
export PATH=/opt/sglang/bin:$PATH PYTHONPATH=/workspace/sglang-down-goal/python
export AB_OUTPUT=/workspace/down-results/model AB_PROMPTS=/workspace/down-results/input-256.jsonl
model=/root/.cache/huggingface/hub/models--LGAI-EXAONE--EXAONE-4.0-1.2B/snapshots/3abf2810673c7c0778df64a73c2d52eab32d91c4
python numerical_audit.py > numerical-audit.json
python - <<'PY'
import json
assert json.load(open('numerical-audit.json'))['all_pass']
PY
for variant in baseline candidate; do
 export AB_RUN=${variant}-1
 backend=torch
 if [[ $variant == candidate ]]; then backend=gemv; fi
 timeout --kill-after=15 240 python -u model_ab.py --model-path "$model" --dtype bfloat16 --kv-cache-dtype fp8_e4m3 --attention-backend triton --disable-prefill-cuda-graph --context-length 1024 --mem-fraction-static .70 --batch-size 1 --input-len 256 --output-len 48 --bf16-gemm-backend "$backend" --result-filename '' >model/${AB_RUN}.log 2>&1
 if [[ $variant == baseline ]]; then
  python - <<'PY'
import json
r=json.load(open('model/real-tensors.json'))
assert len(r)==240 and all(x['numerical_gate'] and x['candidate_finite'] for x in r)
PY
 fi
done
python - <<'PY'
import json,statistics
from pathlib import Path
r=[json.load(open('model/'+n+'-1.json')) for n in ['baseline','candidate']]
assert r[0]['candidate_kernels_one_decode']==0
assert r[1]['candidate_kernels_one_decode']==30
assert all(x['graph_launches_one_decode']==1 for x in r)
a,b=[statistics.mean(v for row in x['rows'] for v in row['decode_ms']) for x in r]
s={'baseline_ms':a,'candidate_ms':b,'reduction_pct':100*(a-b)/a,'candidate_kernels':30,'note':'Single initial pair; repeated confirmation and model quality still required.'}
Path('initial-model-summary.json').write_text(json.dumps(s,indent=2)+'\n')
print(json.dumps(s))
PY
