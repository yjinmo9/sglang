"""Run one side of the EXAONE model A/B using SGLang's one-batch model runner."""
import inspect
import json
import os
import time
from pathlib import Path
from unittest.mock import patch

import torch
import torch.nn.functional as F
from sglang.benchmark import one_batch as bench
from sglang.kernels.ops.gemm.hopper_bf16_gemv import hopper_bf16_gemv


tag = os.environ["AB_RUN"]
out = Path(os.environ["AB_OUTPUT"])
prompts = [json.loads(s) for s in Path(os.environ["AB_PROMPTS"]).read_text().splitlines()]
original_run = bench.latency_test_run_once

def prefill(runner, prompt):
    runner.clear()
    reqs = bench.prepare_synthetic_inputs_for_latency_test(1, 256, [prompt["prompt"]], output_len=48)
    ids, _, batch = runner.extend(reqs)
    runner.synchronize()
    return ids, batch


def measure(runner, prompt):
    ids, batch = prefill(runner, prompt)
    tokens, ms = [ids.item()], []
    for _ in range(47):
        start = time.perf_counter_ns()
        ids, _ = runner.decode(ids, batch)
        runner.synchronize()
        ms.append((time.perf_counter_ns() - start) / 1e6)
        tokens.append(ids.item())
    return {"prompt": prompt["id"], "tokens": tokens, "decode_ms": ms}


def real_tensor_checks(runner):
    """Check both operations on the same real decode inputs outside timed runs."""
    torch.set_float32_matmul_precision("highest")
    stats = []
    layer_names = {
        id(layer.mlp.down_proj): f"model.layers.{index}.mlp.down_proj"
        for index, layer in enumerate(runner.torch_runner.model.model.layers)
    }
    def check(layer, args, result):
        x, = args
        if x.shape != (1, 4096):
            return
        ref = F.linear(x.double(), layer.weight.double())
        baseline, candidate = result[0], hopper_bf16_gemv(x, layer.weight)
        record = {"layer": layer_names[id(layer)], "elements": ref.numel(),
                  "bitwise_equal": int((baseline == candidate).sum().item())}
        for label, y in (("baseline", baseline), ("candidate", candidate)):
            y = y.double()
            record[label + "_out_of_tol"] = int((~torch.isclose(y, ref, atol=0.0002, rtol=0.008)).sum().item())
            record[label + "_max_abs"] = (y - ref).abs().max().item()
            delta = y - ref
            far = ref.abs() >= 1e-4
            near = ~far
            record[label + "_rms"] = delta.square().mean().sqrt().item()
            record[label + "_max_relative_ref_ge_1e_minus4"] = (
                (delta[far].abs() / ref[far].abs()).max().item() if far.any() else None
            )
            record[label + "_near_zero_max_abs"] = (
                delta[near].abs().max().item() if near.any() else None
            )
            record[label + "_max_abs_vs_bf16_rounded_ref"] = (
                y - ref.bfloat16().double()
            ).abs().max().item()
        record["candidate_finite"] = bool(torch.isfinite(candidate).all().item())
        record["numerical_gate"] = record["candidate_max_abs"] <= max(2 * record["baseline_max_abs"], 1e-2)
        stats.append(record)

    hooks = [layer.mlp.down_proj.register_forward_hook(check)
             for layer in runner.torch_runner.model.model.layers]
    try:
        with patch.object(runner.torch_runner.decode_cuda_graph_runner, "can_run_graph", return_value=False):
            for prompt in prompts:
                ids, batch = prefill(runner, prompt)
                runner.decode(ids, batch)
                runner.synchronize()
    finally:
        for hook in hooks:
            hook.remove()
    assert len(stats) == 30 * len(prompts)
    return stats


@torch.inference_mode()
def time_real_gate(runner):
    # Capture one real decode activation from each layer, outside the timing loop.
    layers = []
    def save_input(layer, inputs):
        x, = inputs
        if x.shape == (1, 4096):
            layers.append((x.detach().clone(), layer.weight.detach()))
    hooks = [layer.mlp.down_proj.register_forward_pre_hook(save_input)
             for layer in runner.torch_runner.model.model.layers]
    try:
        with patch.object(runner.torch_runner.decode_cuda_graph_runner, "can_run_graph", return_value=False):
            ids, batch = prefill(runner, prompts[0])
            runner.decode(ids, batch)
            runner.synchronize()
    finally:
        for hook in hooks:
            hook.remove()
    assert len(layers) == len({w.data_ptr() for x, w in layers}) == 30
    graphs = {}
    for name, op in (("baseline", F.linear), ("candidate", hopper_bf16_gemv)):
        for x, w in layers:
            op(x, w)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            outputs = [op(x, w) for x, w in layers]
        graphs[name] = graph, outputs
    samples = []
    for pair in range(36):
        times = {}
        for name in (("baseline", "candidate") if pair % 2 == 0 else ("candidate", "baseline")):
            begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            begin.record()
            for _ in range(10):
                graphs[name][0].replay()
            end.record()
            end.synchronize()
            times[name] = begin.elapsed_time(end) / 10
        if pair >= 20:
            samples.append(times)
    return {"unit": "ms per 30 real EXAONE down projections", "paired_ms": samples}


def decision_scores(runner):
    """Revisit disagreements on the identical baseline prefixes and inspect logits."""
    a = json.loads((out / "baseline-1.json").read_text())["rows"]
    b = json.loads((out / "candidate-1.json").read_text())["tokens_on_baseline_prefix"]
    records = []
    for prompt, row, other in zip(prompts, a, b):
        ids, batch = prefill(runner, prompt)
        for position in range(1, 48):
            ids, logits = runner.decode(torch.full_like(ids, row["tokens"][position - 1]), batch)
            choice_a, choice_b = row["tokens"][position], other[position]
            if choice_a != choice_b:
                scores = logits.reshape(-1).float()
                top = scores.topk(2)
                records.append({"prompt": prompt["id"], "position": position + 1,
                                "choice_a": choice_a, "choice_b": choice_b,
                                "observed": ids.item(), "logit_a": scores[choice_a].item(),
                                "logit_b": scores[choice_b].item(), "top_scores": top.values.tolist(),
                                "top_ids": top.indices.tolist()})
    return records


def experiment(*args, **kwargs):
    bound = inspect.signature(original_run).bind(*args, **kwargs)
    runner = bound.arguments["model_runner"]
    if bound.arguments["output_len"] == 32:
        return original_run(*args, **kwargs)
    if tag.endswith("-margin"):
        (out / (tag + ".json")).write_text(json.dumps(decision_scores(runner)) + "\n")
        return None
    measure(runner, prompts[0])
    measurement_start = time.time()
    result = {"run": tag, "rows": [measure(runner, p) for p in prompts],
              "measurement_start_unix": measurement_start,
              "measurement_end_unix": time.time()}
    target = out / (tag + ".json")
    target.write_text(json.dumps(result) + "\n")
    if tag.endswith("-1") or tag == "baseline-2":
        ids, batch = prefill(runner, prompts[0])
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                                torch.profiler.ProfilerActivity.CUDA]) as prof:
            runner.decode(ids, batch)
            runner.synchronize()
        result["candidate_kernels_one_decode"] = sum("hopper_bf16_gemv_kernel<" in e.name
                                                     for e in prof.events()
                                                     if e.device_type == torch.autograd.DeviceType.CUDA)
        result["graph_launches_one_decode"] = sum(e.name == "cudaGraphLaunch" for e in prof.events())
        if tag == "baseline-2":
            prof.export_chrome_trace(str(out / "baseline-decode-trace.json"))
        target.write_text(json.dumps(result) + "\n")
    if tag == "baseline-1":
        (out / "real-tensors.json").write_text(json.dumps(real_tensor_checks(runner)) + "\n")
    if tag == "baseline-2":
        (out / "real-tensors-expanded.json").write_text(json.dumps(real_tensor_checks(runner)) + "\n")
        (out / "real-down-timing.json").write_text(json.dumps(time_real_gate(runner)) + "\n")
    if tag == "candidate-1":
        reference = json.loads((out / "baseline-1.json").read_text())["rows"]
        # Compare next-token choices on identical prefixes even if greedy paths diverge.
        forced = []
        for p, ref in zip(prompts, reference):
            ids, batch = prefill(runner, p)
            chosen = [ids.item()]
            for token in ref["tokens"][:-1]:
                ids, _ = runner.decode(torch.full_like(ids, token), batch)
                chosen.append(ids.item())
            forced.append(chosen)
        result["tokens_on_baseline_prefix"] = forced
        target.write_text(json.dumps(result) + "\n")
    return None


if __name__ == "__main__":
    bench.latency_test_run_once = experiment
    bench.cli_main()
