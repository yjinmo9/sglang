# Candidate 2: L4 down projection

Selected after candidate 1's full 256-example result and before running this candidate. Candidate 1 reduced decode latency by 9.53%, but its preselected held-out score fell from 115/128 to 111/128 while the combined score remained 215/256. It is not a verified quality-preserving result.

The fixed-main baseline's eight steady decode steps, after 32 warmup steps, assign 3.394945 ms per step to the 30 down projections (17.2493% of summed GPU kernel time). This is the next substantial linear bottleneck after gate/up. Source: `../autonomous-run/profile-steady-summary.json`; ordering, grid and CUDA Graph node consistency were checked against all eight steps. This profiling fraction is not an end-to-end speedup forecast.

Hypothesis: SGLang's existing BF16 GEMV can reduce time for input `[1,4096]`, weight `[2048,4096]` on L4. All matching projections in all 30 layers are included; the gate/up candidate is disabled in candidate 2. No layer or question-specific routing is allowed.

First screen: 30 distinct random weight matrices, FP64 comparison with the same max-error gate as candidate 1, and alternating-order CUDA Graph kernel timing. Only a numerically passing, faster primitive proceeds to model integration. A primitive speedup alone does not satisfy the goal. The existing overall decode criterion remains at least 3% lower latency with a positive paired improvement interval.

If integrated, keep explicit `gemv` opt-in, exact L4/shape/BF16/layout/bias/inference conditions and deterministic-mode rejection. Preserve default, SM90/SM12x behavior and fallback tests. Use a separate source checkout and results directory so candidate 1 remains reproducible.

Quality validation retains the original 128 regression cases and preselects another 128 questions excluding all 256 examined for candidate 1. Candidate 1's held-out set is now development evidence, not independent validation for candidate 2. Select and hash the fresh IDs before candidate 2's model-quality results; do not replace samples or change answer-extraction limits after seeing outcomes. Compare identical baseline/candidate evaluation settings and report paired counts, missing answers, truncation and uncertainty. A drop in either subset remains unresolved quality evidence.

Duplicate check before this screen: open SGLang searches `L4 GEMV` and `SM89 GEMV` returned the existing issue #53694 only; `gemv down_proj` returned no results. This is a search result, not proof that no related implementation exists anywhere.

