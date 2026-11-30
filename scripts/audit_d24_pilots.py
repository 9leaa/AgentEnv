"""Check stable paired assignments and successful injection in the D24 pilots."""

from collections import Counter
import json
import math
from pathlib import Path
import re
from statistics import median
import sys


def audit(run_dir):
    marker, exit_code, run_id, *_ = (run_dir / "status").read_text().split()
    if (marker, exit_code) != ("EXIT", "0"):
        raise ValueError(f"Pilot has not passed: {run_dir}")

    assignments = {}
    counts = Counter()
    sampled_rows = set()
    validation_rows = Counter()
    with (run_dir / "tq_probe.jsonl").open() as stream:
        for line in stream:
            row = json.loads(line)
            if row.get("partition") == "val":
                if "fault_assignment" in row or any(call.get("injected") for call in row["calls"]):
                    raise ValueError(f"Fault assignment leaked into validation: {row['key']}")
                validation_rows[row["step"]] += 1
                continue
            sampled_rows.add((row["step"], row["key"]))
            assignment = row["fault_assignment"]
            key = assignment["key"]
            if key in assignments:
                raise ValueError(f"Duplicate assignment key in {run_dir}: {key}")
            assignments[key] = assignment["targeted"]
            for field in ("targeted", "eligible", "injected"):
                counts[field] += assignment[field]

            injected = [call for call in row["calls"] if "create_fail" in call.get("injected", ())]
            if len(injected) != int(assignment["injected"]) or any(
                call["status"] != "infra_error" or call["create_failed_attempts"] != 2 for call in injected
            ):
                raise ValueError(f"Injection record disagrees with assignment: {row['key']}")
    if not assignments:
        raise ValueError(f"No assignments in {run_dir}")
    print(run_dir.name, f"sessions={len(assignments)}", dict(counts))

    trace_path = run_dir / "advantages.jsonl"
    if trace_path.is_file():
        with trace_path.open() as stream:
            traced = [json.loads(line) for line in stream]
        traced_rows = {(row["step"], row["key"]) for row in traced}
        if traced_rows != sampled_rows or any(not math.isfinite(row["reward"]) for row in traced):
            raise ValueError(f"Advantage trace disagrees with sampled rows: {run_dir}")
        train_log = (run_dir / f"gpu-train-{run_id}.log").read_text()
        timings = [float(value) for value in re.findall(r"timing_s/step:([0-9.]+)", train_log)]
        if len(timings) != len({step for step, _ in sampled_rows}):
            raise ValueError(f"Unexpected number of train step metrics: {run_dir}")
        print(f"trace_rows={len(traced)} steps={len(timings)} median_step_s={median(timings):.2f}")
    if validation_rows:
        expected_validation = {0: 128, 20: 128, 40: 128, 60: 128}
        if validation_rows != expected_validation:
            raise ValueError(f"Unexpected validation coverage: {dict(validation_rows)}")
        for step in expected_validation:
            with (run_dir / "validation" / f"{step}.jsonl").open() as stream:
                scores = [json.loads(line) for line in stream]
            if len(scores) != 128:
                raise ValueError(f"Expected 128 validation examples at step {step}")
            print(f"eval step={step} score={sum(row['score'] for row in scores)/128:.6f} "
                  f"strict={sum(row['strict_correct'] for row in scores)/128:.6f} "
                  f"lenient={sum(row['lenient_correct'] for row in scores)/128:.6f}")
    return assignments


if __name__ == "__main__":
    if len(sys.argv) == 2:
        audit(Path(sys.argv[1]))
    else:
        first, second = (audit(Path(path)) for path in sys.argv[1:])
        if first != second:
            raise ValueError("The two pilots did not receive identical assignments")
        print(f"Matched {len(first)} preassigned sessions")
