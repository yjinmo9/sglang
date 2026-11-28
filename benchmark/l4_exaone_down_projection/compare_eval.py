"""Paired GSM8K comparison; no non-inferiority claim from a small sample."""
import argparse
import json
import random
import statistics
from pathlib import Path


def read(path):
    rows = [json.loads(line) for line in Path(path).read_text().splitlines()]
    by_id = {str(r["id"]): r for r in rows}
    if len(by_id) != len(rows):
        raise ValueError("Duplicate prediction IDs")
    return by_id


def compare(a, b, ids):
    expected_ids = set(ids)
    missing_a, missing_b = sorted(expected_ids - a.keys()), sorted(expected_ids - b.keys())
    ids = sorted(expected_ids & a.keys() & b.keys())
    diffs = []
    only_a, only_b, truncated_a, truncated_b = [], [], [], []
    for i in ids:
        if a[i]["expected_answer"] != b[i]["expected_answer"]:
            raise ValueError("Reference answers differ")
        if a[i]["problem"] != b[i]["problem"]:
            raise ValueError("Problem text differs")
        if not all(isinstance(r[i].get("symbolic_correct"), bool) for r in (a, b)):
            raise ValueError("Missing or invalid correctness annotation")
        ca, cb = bool(a[i]["symbolic_correct"]), bool(b[i]["symbolic_correct"])
        diffs.append(int(cb) - int(ca))
        if ca and not cb:
            only_a.append(i)
        if cb and not ca:
            only_b.append(i)
        if a[i].get("finish_reason") == "length":
            truncated_a.append(i)
        if b[i].get("finish_reason") == "length":
            truncated_b.append(i)
    if not ids:
        return {"n": 0}
    rng = random.Random(0)
    boot = sorted(sum(rng.choices(diffs, k=len(ids))) / len(ids) * 100 for _ in range(10000))
    return dict(n=len(ids), expected_n=len(expected_ids), complete=not (missing_a or missing_b),
                missing_baseline=missing_a, missing_candidate=missing_b,
                baseline_correct=sum(bool(a[i]["symbolic_correct"]) for i in ids),
                candidate_correct=sum(bool(b[i]["symbolic_correct"]) for i in ids),
                candidate_minus_baseline_pp=sum(diffs) / len(ids) * 100,
                descriptive_paired_bootstrap_95ci_pp=[boot[250], boot[9749]],
                baseline_only=only_a, candidate_only=only_b,
                baseline_truncated=truncated_a, candidate_truncated=truncated_b,
                baseline_mean_output_tokens=statistics.mean(a[i]["num_generated_tokens"] for i in ids),
                candidate_mean_output_tokens=statistics.mean(b[i]["num_generated_tokens"] for i in ids),
                baseline_missing_extracted_answer=[i for i in ids if a[i].get("predicted_answer") in (None, "")],
                candidate_missing_extracted_answer=[i for i in ids if b[i].get("predicted_answer") in (None, "")],
                note="Exploratory paired interval; not a non-inferiority test or proof of equivalence.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("baseline")
    parser.add_argument("candidate")
    args = parser.parse_args()
    a, b = read(args.baseline), read(args.candidate)
    root = Path(__file__).resolve().parent
    result = {"missing_candidate_ids": sorted(a.keys() - b.keys()),
              "missing_baseline_ids": sorted(b.keys() - a.keys())}
    for group in ("regression", "heldout", "combined"):
        ids = read(root / f"gsm8k-{group}.jsonl")
        result[group] = compare(a, b, ids)
    print(json.dumps(result, indent=2))
