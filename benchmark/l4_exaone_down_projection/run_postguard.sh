#!/usr/bin/env bash
set -euo pipefail
cd /workspace/down-results
export PATH=/opt/sglang/bin:$PATH PYTHONPATH=/workspace/sglang-down-goal/python
test_file=/workspace/sglang-down-goal/test/registered/kernels/ops/gemm/test_l4_bf16_gemv.py
python "$test_file" > guard-tests.log 2>&1
set +e
compute-sanitizer --error-exitcode 86 --tool memcheck python "$test_file" > guard-memcheck-raw.log 2>&1
status=$?
set -e
printf '%s\n' "$status" > guard-memcheck-raw.exit
python - <<'CHECK'
import re
from pathlib import Path
s=Path('guard-memcheck-raw.log').read_text()
errors=[x for x in s.splitlines() if x.startswith('========= Program hit')]
known='========= Program hit CUDA_ERROR_INVALID_VALUE (error 1) due to "invalid argument" on CUDA API call to cuGetProcAddress_v2.'
count=int(re.findall(r'ERROR SUMMARY: (\d+) errors',s)[-1])
assert '\nOK\n' in s and count in (0,22)
assert count==len(errors) and all(x==known for x in errors)
print('Post-guard full sanitizer classified:',count,'known API lookup errors',flush=True)
CHECK
export AB_OUTPUT=/workspace/down-results/postguard-model AB_PROMPTS=/workspace/down-results/input-256.jsonl
mkdir -p "$AB_OUTPUT"
model=/root/.cache/huggingface/hub/models--LGAI-EXAONE--EXAONE-4.0-1.2B/snapshots/3abf2810673c7c0778df64a73c2d52eab32d91c4
for tag in baseline-1 candidate-1 baseline-2; do
 export AB_RUN="$tag"
 backend=torch
 if [[ $tag == candidate-1 ]]; then backend=gemv; fi
 timeout --kill-after=15 240 python -u model_ab.py --model-path "$model" --dtype bfloat16 --kv-cache-dtype fp8_e4m3 --attention-backend triton --disable-prefill-cuda-graph --context-length 1024 --mem-fraction-static .70 --batch-size 1 --input-len 256 --output-len 48 --bf16-gemm-backend "$backend" --result-filename '' >"$AB_OUTPUT/$tag.log" 2>&1
 echo "Post-guard $tag complete"
done
python - <<'CHECK'
import json
from pathlib import Path
for variant,count in [('baseline',0),('candidate',30)]:
 name=variant+'-1.json';old=json.load(open('model/'+name));new=json.load(open('postguard-model/'+name))
 assert new['candidate_kernels_one_decode']==count and new['graph_launches_one_decode']==1
 assert [r['tokens'] for r in old['rows']]==[r['tokens'] for r in new['rows']]
x=json.load(open('postguard-model/real-tensors-expanded.json'))
assert len(x)==240 and all(r['numerical_gate'] and r['candidate_finite'] for r in x)
Path('guard-model-validation.json').write_text(json.dumps({'same_tokens_as_evaluated_source':True,'prompts_per_arm':8,'baseline_kernels':0,'candidate_kernels':30,'real_cases':240,'all_numerical_pass':True})+'\n')
CHECK
bash run_perf.sh
python compare_perf.py model > performance-comparison.json
