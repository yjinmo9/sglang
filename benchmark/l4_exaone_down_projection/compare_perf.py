"""Summarize five independent process pairs, not 376 correlated token samples."""
import argparse
import json
import random
import statistics
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument('directory', type=Path)
args = parser.parse_args()
root = args.directory
order = ['baseline', 'candidate', 'candidate', 'baseline', 'baseline', 'candidate', 'candidate', 'baseline', 'baseline', 'candidate']
runs = []
for i, variant in enumerate(order, 1):
    path = root / f'perf-{i}-{variant}.json'
    record = json.loads(path.read_text())
    rows = record['rows']
    assert len(rows) == 8 and all(len(r['decode_ms']) == 47 for r in rows)
    values = [t for r in rows for t in r['decode_ms']]
    runs.append({'run': record['run'], 'variant': variant, 'mean_ms': statistics.mean(values),
                 'median_ms': statistics.median(values), 'n_steps': len(values)})
pairs = []
for i in range(0, 10, 2):
    arms = {r['variant']: r for r in runs[i:i+2]}
    a,b = arms['baseline']['mean_ms'], arms['candidate']['mean_ms']
    pairs.append({'baseline_ms': a, 'candidate_ms': b, 'reduction_pct': (a-b)/a*100})
reductions = [r['reduction_pct'] for r in pairs]
rng = random.Random(0)
boot = sorted(statistics.mean(rng.choices(reductions, k=5)) for _ in range(10000))
lo,hi = boot[250], boot[9749]
print(json.dumps({'runs': runs, 'pairs': pairs, 'mean_reduction_pct': statistics.mean(reductions),
    'paired_bootstrap_95ci_pct': [lo, hi],
    'internal_speed_gate': statistics.mean(reductions) >= 3 and lo > 0,
    'note': 'Exploratory CI from only five process pairs on one L4 reporting a 40 W power limit (not constant measured draw); not independent devices or an upstream acceptance criterion.'}, indent=2))
