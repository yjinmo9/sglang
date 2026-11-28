"""Summarize recorded measurement-window telemetry; no new GPU execution."""
import csv
import datetime
import json
import statistics
from pathlib import Path

root = Path(__file__).resolve().parent
raw = root / "raw/down-results"
runs = []
keys = ["power_limit_w", "power_draw_w", "temperature_c", "sm_clock_mhz", "memory_clock_mhz", "utilization_pct"]
for path in sorted((raw / "model").glob("perf-*-gpu.csv")):
    tag = path.name.removesuffix("-gpu.csv")
    timing = json.loads((raw / "model" / (tag + ".json")).read_text())
    samples = []
    with path.open() as handle:
        rows = csv.reader(handle)
        next(rows)
        for row in rows:
            stamp = datetime.datetime.strptime(row[0].strip(), "%Y/%m/%d %H:%M:%S.%f").replace(tzinfo=datetime.timezone.utc).timestamp()
            if timing["measurement_start_unix"] <= stamp <= timing["measurement_end_unix"]:
                samples.append([float(value.strip().split()[0]) for value in row[1:]])
    assert samples, tag
    runs.append({"run": tag, "samples": len(samples), "metrics": {
        name: {"min": min(s[i] for s in samples), "max": max(s[i] for s in samples), "mean": statistics.mean(s[i] for s in samples)}
        for i, name in enumerate(keys)}})
assert len(runs) == 10
summary = {"note": "UTC timestamp samples inside measured model windows, including prefills; reported power limit is not actual power draw.", "runs": runs,
           "overall_range": {name: [min(r["metrics"][name]["min"] for r in runs), max(r["metrics"][name]["max"] for r in runs)] for name in keys}}
print(json.dumps(summary, indent=2))
