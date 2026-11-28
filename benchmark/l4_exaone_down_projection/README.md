# L4 EXAONE down-projection evidence

Supporting evidence for an opt-in SGLang BF16 GEMV extension, measured at SGLang `8355306d9a120ae15842dbde811a0226c54fe3e0` and EXAONE revision `3abf2810673c7c0778df64a73c2d52eab32d91c4`. This evidence branch is separate from the three-file upstream PR.

Five alternating process pairs: 23.1632 to 21.6889 ms/decode step, mean paired reduction 6.3645%, descriptive paired bootstrap interval [6.3218%,6.4160%]. One L4, TP1, batch 1, BF16 weights, FP8 E4M3 KV, Triton attention. Reported power limit 40 W; observed draw 46.81–49.12 W and SM clocks 210–255 MHz. Do not generalize to a 72 W configuration or HTTP request latency.

Fixed GSM8K subsets: regression 100→104/128, fresh 97→98/128; total 197→202/256. There are 6 baseline-only and 11 candidate-only correct answers. The descriptive paired accuracy interval [-1.17, 5.08] percentage points does not prove equivalence/non-inferiority. Candidate had 2 length-limited responses, including 1 missing extracted answer; baseline had 1 length-limited response. All use the unchanged official evaluator.

Five GPU tests and 240 real-input reference checks passed. Kernel-only sanitizer reported 0 errors. Full-suite sanitizer reported 22 cuGetProcAddress_v2 API lookup errors also seen in an import-only control, not a clean raw full-suite result. The relevant raw full-suite and kernel logs are in the archive; the import-only control is supplied separately.

The original quality patch and final gradient-guard patch are both preserved. Final guard checks reproduced probe generation on 8 inputs per arm and 0/30 baseline/candidate GEMV calls. The published PR only adapts the test base class to the required CustomTestCase; inference code and test bodies remain GPU-validated. Measurements were not rerun on the newer PR base.

See [REPRODUCE.md](REPRODUCE.md) for commands, [accuracy-comparison.json](accuracy-comparison.json), [performance-comparison.json](performance-comparison.json), [telemetry-summary.json](telemetry-summary.json), and the scripts/data here. Extract the raw archive using `mkdir -p raw && tar -xzf down-final-results.tar.gz -C raw`.

Raw archive SHA256: `c299fdf16549ddfae6ab45990fccd5bc93a931bebdf1aa4c4e827993d4a4549b`.

GSM8K source: https://github.com/openai/grade-school-math/tree/3101c7d5072418e28b9008a6636bde82a006892c . Original test-file SHA256: `3730d312f6e3440559ace48831e51066acaca737f6eabec99bccb9e4b3c39d14`. IDs refer to zero-based source-file order. Included examples are distributed under [GSM8K-LICENSE](GSM8K-LICENSE). The original 128 regression cases were development data; the fresh 128 exclude all 256 cases examined for the earlier gate/up hypothesis.
