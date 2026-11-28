# Candidate 2: L4 down-projection GEMV

Status: paired quality evaluation, final guard validation and repeated performance confirmation completed. See README.md for results and PLAN.md for predeclared gates.

## Fixed environment

Use SGLang commit `8355306d9a120ae15842dbde811a0226c54fe3e0` and apply candidate.patch to a fresh checkout at `/workspace/sglang-down-goal`. The CUDA kernel is unchanged. This candidate selects only input `[1,4096]`, weight `[2048,4096]` on NVIDIA L4 through explicit `--bf16-gemm-backend gemv`. Gate/up remains on the baseline route. Both arms use this checkout; `torch` selects the baseline. The archived 256-example quality run used evaluated-candidate.patch. The final candidate.patch additionally excludes gradient requests on L4 and adds a forward/backward fallback test. The inference arithmetic is unchanged; run_postguard.sh verifies identical generation on the eight saved probes and actual kernel dispatch after this change. For exact historical source reproduction, use the evaluated- prefixed patch and manifests.

Container: `lmsysorg/sglang:nightly-dev-cu13-20261122-e96e9675`. Actual packages are in evaluation-packages.txt. Model: `LGAI-EXAONE/EXAONE-4.0-1.2B` revision `3abf2810673c7c0778df64a73c2d52eab32d91c4`; download the official chat_template.jinja as well as model and tokenizer files. Scripts use the corresponding Hugging Face snapshot under `/root/.cache/huggingface/hub/` and Python under `/opt/sglang/bin/`.

Place this directory's scripts and datasets at `/workspace/down-results`. Adapt filesystem paths consistently if reproducing elsewhere. Preserve all revisions, prompts, data and evaluation arguments.

## Numerical and memory checks

```bash
export PATH=/opt/sglang/bin:$PATH
export PYTHONPATH=/workspace/sglang-down-goal/python
python /workspace/sglang-down-goal/test/registered/kernels/ops/gemm/test_l4_bf16_gemv.py
cd /workspace/down-results
python numerical_audit.py > numerical-audit.json
bash run_initial_pair.sh
```

Initial model execution captures 240 actual projection inputs for reference checks and confirms 30 candidate invocations per decode step. Random-scale, zero and cancellation cases are supplementary checks. The experimental numerical gate is max absolute error no larger than `max(2 * baseline error, 0.01)` against FP32 and FP64, with finite outputs. It does not imply model-quality equivalence.

`run_quality_pair.sh` performs the memory checks and both quality arms. The raw full-suite sanitizer reports 22 cuGetProcAddress_v2 API lookup errors, also reproduced by an import-only control preserved in candidate 1. A standalone numerical/CUDA Graph sanitizer run must exit cleanly. Preserve both logs; do not describe the raw full suite as error-free.

## Quality evaluation

```bash
bash run_quality_pair.sh
python compare_eval.py path/to/baseline/output-rs0.jsonl path/to/candidate/output-rs0.jsonl > accuracy-comparison.json
```

The wrapper requires the initial model/numerical results and refuses pre-existing evaluation directories. Do not run it twice against an existing run. Its individual evaluation commands are `bash run_eval.sh baseline 256` then `bash run_eval.sh candidate 256`.

Both arms use official sgl-eval 0.1.3, one request at a time, greedy decoding, seed 0, maximum 1024 generated tokens, official chat template with thinking disabled, context 4096, BF16 weights, FP8 E4M3 KV, Triton attention and decode graph batch 1. Overlap scheduling and radix cache are disabled. All flags are recorded in run_eval.sh.

The regression subset has 128 previously used examples. The fresh 128-example subset excludes all 256 examples examined for candidate 1; selection-manifest.json records its selection and hashes. Do not replace examples based on outcomes. Report each subset separately, paired wins/losses, missing answers, cutoffs and uncertainty. The historical 112/128 used a different evaluation protocol and is not this baseline. A lower score in either subset remains unresolved under PLAN.md; an interval containing zero is not proof of equivalence.

## Performance confirmation

After reviewing quality, run `bash run_postguard.sh` with no concurrent evaluator. This checks the five-test suite and sanitizer, then verifies the final guard change with two model arms and an expanded reference/actual-weight timing run before invoking run_perf.sh. Preserve the original model/ baseline-1 and candidate-1 files, because it compares generation tokens against those archived pre-guard probes. The post-guard probes go to postguard-model/. `bash run_perf.sh` alone runs only the repeated timing portion. It runs five process pairs in ABBAABBAAB order, using eight saved 256-token prompts and 47 decode steps per prompt. Compile, capture and numerical checks are outside timed regions. These are model-runner step latencies, not HTTP latency. The initial pair is excluded from repeated confirmation. Keep GPU telemetry and report observed power/clock conditions; the reported 40 W limit is not proof of constant 40 W draw.

The screen-down.json random-weight rotating primitive benchmark is preliminary and is not model decode speed. postguard-model/real-down-timing.json measures the 30 actual model down-projection matrices in rotation. Keep primitive and model-runner measurements separate.

## Scope and cleanup

Default dispatch and other device families remain unchanged. Deterministic mode is rejected for the L4 opt-in path. Wrong shape, multiple rows, dtype, bias, layout and alignment use existing fallback routes. No per-question or per-layer selection is used.

Preserve and hash all output before destroying the rental. Verify instance and paid storage removal; process termination alone does not end billing. No public PR or comment is authorized by this experiment.

## Archive layout

Extract `down-final-results.tar.gz` with `mkdir -p raw && tar -xzf down-final-results.tar.gz -C raw`. Raw data are under `raw/down-results/`. The historical model/ probes required by run_postguard.sh are included there. The final PR uses CustomTestCase for CI; test bodies and both production files are unchanged from the final GPU-validated source in candidate.patch. The archive contains the exact historical test and scripts.
