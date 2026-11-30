"""Reconcile D20 trainer metrics with sampled TransferQueue tool records."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import re


def audit(run_dir, mode):
    marker, exit_code, run_id, *_ = (run_dir / "status").read_text().split()
    if (marker, exit_code) != ("EXIT", "0"):
        raise ValueError(f"Training did not finish successfully in {run_dir}")
    sessions_by_step = defaultdict(dict)
    injected_by_step = defaultdict(set)
    with (run_dir / "tq_probe.jsonl").open() as stream:
        for line in stream:
            row = json.loads(line)
            step = row["step"]
            session = row["key"].rsplit("_", 1)[0]
            invalid = any(call["status"] in {"infra_error", "backpressure"} for call in row["calls"])
            sessions = sessions_by_step[step]
            sessions[session] = sessions.get(session, True) and not invalid
            for call in row["calls"]:
                if "create_fail" in call.get("injected", ()):
                    if call["status"] != "infra_error" or call["create_failed_attempts"] != 2:
                        raise ValueError(f"Unexpected injected fault record in step {step}: {session}")
                    injected_by_step[step].add(session)

    log = (run_dir / f"gpu-train-{run_id}.log").read_text()
    for step in (1, 2):
        sessions = sessions_by_step[step]
        good = sum(sessions.values())
        bad = len(sessions) - good
        group_sizes = Counter(session.rsplit("_", 1)[0] for session, valid in sessions.items() if valid)
        groups = {session.rsplit("_", 1)[0] for session in sessions}
        undersized = sum(group_sizes[group] < 2 for group in groups) if mode == "fault" else 0
        expected = {"valid_sessions": good, "invalid_sessions": bad, "groups_below_min_k": undersized}
        if mode == "baseline":
            if bad:
                raise ValueError(f"Baseline contains {bad} failed sessions in step {step}")
            expected["reference_exact_match"] = 1
        (metrics_line,) = re.findall(rf"step:{step}(?![0-9])[^\n]*grpo/valid_sessions:[^\n]+", log)
        for key, value in expected.items():
            (metric,) = re.findall(rf"grpo/{key}:\s*([0-9.]+)", metrics_line)
            if float(metric) != value:
                raise ValueError(f"Step {step}: grpo/{key} logged {metric}, expected {value}")
        print(f"{mode} step={step} valid={good} invalid={bad} below_k={undersized} "
              f"injected={len(injected_by_step[step])}")
    if mode == "fault" and not any(injected_by_step.values()):
        raise ValueError("The fault run did not exercise an injected failure")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("baseline", "fault"))
    parser.add_argument("run_dir", type=Path)
    args = parser.parse_args()
    audit(args.run_dir, args.mode)
