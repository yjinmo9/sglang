"""Supplementary FP64/FP32 audit including cancellation and BF16 rounding."""
import json
import torch
import torch.nn.functional as F
from sglang.kernels.ops.gemm.hopper_bf16_gemv import hopper_bf16_gemv

torch.backends.cuda.matmul.allow_tf32 = False
torch.set_float32_matmul_precision('highest')
records = []
with torch.inference_mode():
    for seed in range(4):
        torch.manual_seed(seed)
        for case in ('random', 'zero', 'small', 'large', 'cancellation'):
            x = torch.randn(1, 4096, device='cuda', dtype=torch.bfloat16)
            w = torch.randn(2048, 4096, device='cuda', dtype=torch.bfloat16) * .05
            if case == 'zero': x.zero_()
            if case == 'small': x.mul_(.01)
            if case == 'large': x.mul_(10)
            if case == 'cancellation':
                x[:, 1::2] = x[:, ::2]
                w[:, 1::2] = -w[:, ::2]
                # Leave a small nonzero residual in some rows.
                w[::2, 1] += .0009765625
            outputs = {'baseline': F.linear(x, w), 'candidate': hopper_bf16_gemv(x, w)}
            record = {'seed': seed, 'case': case, 'references': {}}
            for dtype in (torch.float32, torch.float64):
                ref = F.linear(x.to(dtype), w.to(dtype))
                stats = {}
                for name, y in outputs.items():
                    error = y.to(dtype) - ref
                    far = ref.abs() >= 1e-4
                    near = ~far
                    stats[name] = {'finite': bool(y.isfinite().all()),
                        'max_abs': error.abs().max().item(),
                        'rms': error.square().mean().sqrt().item(),
                        'max_relative_ref_ge_1e_minus4': (error[far].abs()/ref[far].abs()).max().item() if far.any() else None,
                        'near_zero_count': int(near.sum()),
                        'near_zero_max_abs': error[near].abs().max().item() if near.any() else None,
                        'max_abs_vs_rounded_bf16_ref': (y.double()-ref.bfloat16().double()).abs().max().item()}
                stats['gate'] = stats['candidate']['finite'] and stats['candidate']['max_abs'] <= max(2*stats['baseline']['max_abs'], .01)
                record['references'][str(dtype)] = stats
            records.append(record)
print(json.dumps({'tf32': False, 'records': records, 'all_pass': all(v['gate'] for r in records for v in r['references'].values())}, indent=2))
