#!/usr/bin/env bash
set -euo pipefail
cd /workspace/down-results
export PATH=/opt/sglang/bin:$PATH PYTHONPATH=/workspace/sglang-down-goal/python
python - <<'PY'
import json
r=json.load(open('initial-model-summary.json'))
assert r['reduction_pct']>=3 and r['candidate_kernels']==30
assert json.load(open('numerical-audit.json'))['all_pass']
x=json.load(open('model/real-tensors.json'))
assert len(x)==240 and all(v['numerical_gate'] and v['candidate_finite'] for v in x)
PY
test_file=/workspace/sglang-down-goal/test/registered/kernels/ops/gemm/test_l4_bf16_gemv.py
set +e
compute-sanitizer --error-exitcode 86 --tool memcheck python "$test_file" > memcheck-raw.log 2>&1
raw_status=$?
set -e
printf '%s\n' "$raw_status" > memcheck-raw.exit
python - <<'PY'
import re
from pathlib import Path
s=Path('memcheck-raw.log').read_text()
errors=[x for x in s.splitlines() if x.startswith('========= Program hit')]
known='========= Program hit CUDA_ERROR_INVALID_VALUE (error 1) due to "invalid argument" on CUDA API call to cuGetProcAddress_v2.'
count=int(re.findall(r'ERROR SUMMARY: (\d+) errors',s)[-1])
assert '\nOK\n' in s and count in (0,22)
assert count==len(errors) and all(x==known for x in errors)
print('Full sanitizer classified:',count,'known API lookup errors; import-only control preserved in candidate1 evidence')
PY
compute-sanitizer --error-exitcode 86 --tool memcheck python "$test_file" TestL4Numerics.test_reference_and_graph > memcheck-kernel.log 2>&1
for variant in baseline candidate; do
 test ! -e eval-${variant}-256
 bash run_eval.sh "$variant" 256
 VARIANT="$variant" python - <<'PY'
import os,glob,json
root='eval-'+os.environ['VARIANT']+'-256'
p=glob.glob(root+'/sgl_eval*/output-rs0.jsonl'); assert len(p)==1
rows=[json.loads(x) for x in open(p[0])]
expected={json.loads(x)['id'] for x in open('gsm8k-combined.jsonl')}
assert len(rows)==256 and {r['id'] for r in rows}==expected
assert all(isinstance(r.get('symbolic_correct'),bool) and r.get('finish_reason') in ('stop','length') for r in rows)
m=json.load(open(glob.glob(root+'/sgl_eval*/metrics.json')[0]))
assert m['aggregate']['error_rate']==0
print(os.environ['VARIANT'],'completed 256 examples',flush=True)
PY
done
