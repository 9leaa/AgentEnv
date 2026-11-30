"""Audit per-create fault exposure in a D24 high-coverage run."""

from collections import Counter, defaultdict
import json
from pathlib import Path
import re
from statistics import mean, stdev
import sys


def records(path):
    with path.open() as stream:
        return [json.loads(line) for line in stream]


def step_metric_lines(log):
    """Join adjacent pieces of a trainer metric record split by Ray."""
    prefix_pattern = re.compile(r"^(?P<prefix>\x1b\[36m\(TaskRunnerV1 pid=\d+\)\x1b\[0m )?(?P<body>step:\d+ - .*)$")
    lines = iter(log.splitlines())
    line = next(lines, None)
    while line is not None:
        match = prefix_pattern.match(line)
        line = next(lines, None)
        if not match:
            continue
        prefix = match["prefix"]
        body = match["body"]
        if prefix:
            while line is not None and line.startswith(prefix):
                continuation = line[len(prefix):]
                if prefix_pattern.match(continuation) or not re.search(r" - [\w/]+:", continuation):
                    break
                body += continuation
                line = next(lines, None)
        yield body


def audit(run, expected_steps, rate, policy="exclude_min_k", *, legacy_validation=True):
    marker, exit_code, run_id, *_ = (run / "status").read_text().split()
    if (marker, exit_code) != ("EXIT", "0"):
        raise ValueError(f"Training did not finish successfully: {run}")
    queue = records(run / "tq_probe.jsonl")
    rows = [row for row in queue if row["partition"] == "train"]
    traces = records(run / "advantages.jsonl")
    trace_by_key = {(row["step"], row["key"]): row for row in traces}
    if len(rows) != expected_steps * 64 or {(r["step"], r["key"]) for r in rows} != {
        (r["step"], r["key"]) for r in traces
    }:
        raise ValueError("Queue rows and advantage trace disagree")

    totals = Counter()
    groups = defaultdict(list)
    seen_creates = set()
    for row in rows:
        eligible = injected = False
        for call in row["calls"]:
            totals["calls"] += 1
            assignment = call.get("create_assignment")
            if assignment is None:
                continue
            key = assignment["key"]
            targeted = int(key[:16], 16) / (1 << 64) < rate
            if key in seen_creates or assignment["targeted"] != targeted:
                raise ValueError(f"Invalid assignment: {assignment}")
            seen_creates.add(key)
            totals["eligible_creates"] += 1
            totals["targeted_creates"] += targeted
            eligible = True
            actual = "create_fail" in call.get("injected", [])
            if actual != targeted or (actual and (call["status"], call["create_failed_attempts"]) != ("infra_error", 2)):
                raise ValueError(f"Unexpected fault record for {key}")
            totals["injected_creates"] += actual
            injected |= actual

        if (eligible, injected) != (row["fault_assignment"]["eligible"], row["fault_assignment"]["injected"]):
            raise ValueError(f"Session flags disagree with tool records: {row['key']}")
        invalid = any(call["status"] in {"infra_error", "backpressure"} for call in row["calls"])
        infra = any(call["status"] == "infra_error" for call in row["calls"])
        totals["eligible_sessions"] += eligible
        totals["injected_sessions"] += injected
        totals["invalid_sessions"] += invalid
        uid = row["key"].rsplit("_", 2)[0]
        groups[row["step"], uid].append((invalid, infra, trace_by_key[row["step"], row["key"]]))

    steps = defaultdict(Counter)
    for (step, _), group in groups.items():
        if len(group) != 4:
            raise ValueError(f"Expected four sessions per group at step {step}")
        all_rewards = {trace["reward"] for _, _, trace in group}
        valid_rewards = {trace["reward"] for invalid, _, trace in group if not invalid}
        steps[step]["groups"] += 1
        steps[step]["infra_groups"] += any(infra for _, infra, _ in group)
        steps[step]["below_k"] += sum(not invalid for invalid, _, _ in group) < 2
        steps[step]["mixed_reward_groups"] += len(all_rewards) > 1
        steps[step]["mixed_valid_reward_groups"] += len(valid_rewards) > 1
        steps[step]["valid_all_full_reward_groups"] += valid_rewards == {1.0}
    if set(steps) != set(range(1, expected_steps + 1)) or any(step["groups"] != 16 for step in steps.values()):
        raise ValueError("Unexpected step or group count")

    trainer_counts = {}
    for line in step_metric_lines((run / f"gpu-train-{run_id}.log").read_text()):
        if "timing_s/step:" in line:
            match = re.search(r"step:(\d+) - .*grpo/groups_below_min_k:([0-9.]+)", line)
            if match:
                trainer_counts[int(match[1])] = float(match[2])
    expected_counts = {step: counts["below_k"] if policy == "exclude_min_k" else 0 for step, counts in steps.items()}
    if trainer_counts != expected_counts:
        raise ValueError(f"Trainer threshold counts disagree with the queue: {trainer_counts}")
    result = {"run": run.name, "sessions": len(rows), "target_rate": rate,
              "counts": dict(totals), "steps": dict(sorted(steps.items()))}
    if expected_steps == 60 and legacy_validation:
        val = [row for row in queue if row["partition"] == "val"]
        if Counter(row["step"] for row in val) != {0: 128, 20: 128, 40: 128, 60: 128} or any(
            "fault_assignment" in row or any(call.get("injected") for call in row["calls"]) for row in val
        ):
            raise ValueError("Incomplete validation or fault injection in validation")
        result["validation"] = {}
        for step in (0, 20, 40, 60):
            scores = records(run / "validation" / f"{step}.jsonl")
            if len(scores) != 128:
                raise ValueError(f"Expected 128 evaluation results at step {step}")
            result["validation"][step] = {metric: mean(row[metric] for row in scores)
                                           for metric in ("score", "strict_correct", "lenient_correct")}
    if traces and all("response_tokens" in row for row in traces):
        result["replay"] = replay(groups, sum(row["response_tokens"] for row in traces))
    return result


def replay(groups, total_tokens):
    details = []
    for (step, uid), group in groups.items():
        if not any(invalid for invalid, _, _ in group):
            continue
        all_scores = [trace["reward"] for _, _, trace in group]
        good_scores = [trace["reward"] for invalid, _, trace in group if not invalid]
        raw_mean = mean(all_scores)
        raw_std = stdev(all_scores) if len(all_scores) >= 2 else 1.0
        kept_mean = mean(good_scores) if good_scores else None
        kept_std = stdev(good_scores) if len(good_scores) >= 2 else None
        changed_tokens = removed_tokens = 0
        for invalid, _, trace in group:
            tokens = trace["response_tokens"]
            if invalid or len(good_scores) < 2:
                removed_tokens += tokens
            if not invalid:
                center = raw_mean if len(all_scores) >= 2 else 0.0
                before = (trace["reward"] - center) / (raw_std + 1e-6)
                after = (trace["reward"] - kept_mean) / (kept_std + 1e-6) if kept_std is not None else 0.0
                if abs(before - after) > 1e-6:
                    changed_tokens += tokens
        details.append({"step": step, "uid": uid, "valid": len(good_scores), "raw_mean": raw_mean,
                        "raw_std": raw_std, "kept_mean": kept_mean, "kept_std": kept_std,
                        "changed_tokens": changed_tokens, "removed_tokens": removed_tokens})
    return {"response_tokens": total_tokens, "changed_tokens": sum(row["changed_tokens"] for row in details),
            "removed_tokens": sum(row["removed_tokens"] for row in details), "groups": details}


def compare(first, second):
    schedules = []
    for run in (first, second):
        sessions, creates = {}, {}
        for row in records(run / "tq_probe.jsonl"):
            if row["partition"] != "train":
                continue
            assignment = row["fault_assignment"]
            sessions[assignment["key"]] = assignment["targeted"]
            for call in row["calls"]:
                if create := call.get("create_assignment"):
                    creates[create["key"]] = create["targeted"]
        schedules.append((sessions, creates))
    (first_sessions, first_creates), (second_sessions, second_creates) = schedules
    shared = first_creates.keys() & second_creates.keys()
    if first_sessions != second_sessions or any(first_creates[key] != second_creates[key] for key in shared):
        raise ValueError("Paired fault assignments disagree")
    return {"shared_sessions": len(first_sessions), "shared_creates": len(shared),
            "first_creates": len(first_creates), "second_creates": len(second_creates)}


if __name__ == "__main__":
    if sys.argv[1] == "--pair":
        result = compare(*map(Path, sys.argv[2:]))
    else:
        result = audit(Path(sys.argv[1]), int(sys.argv[2]), float(sys.argv[3]), *sys.argv[4:])
    print(json.dumps(result, indent=2))
