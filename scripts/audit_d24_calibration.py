"""Summarize base-model calibration and replay nonzero GRPO token support."""

from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean
import sys

import pyarrow.parquet as pq

from audit_d24_coverage import records


def require(condition, message):
    if not condition:
        raise ValueError(message)


def noise_run(run):
    traces = {(row["step"], row["key"]): row for row in records(run / "advantages.jsonl")}
    groups = defaultdict(list)
    for row in records(run / "tq_probe.jsonl"):
        if row["partition"] != "train":
            continue
        trace = traces.pop((row["step"], row["key"]))
        uid, _, output_index = row["key"].rsplit("_", 2)
        require(output_index == "0", f"{run}: replay expects one output per session")
        require(trace["reward"] in {0.0, 0.5, 1.0}, f"{run}: unexpected reward")
        calls = row["calls"]
        valid = all(call["status"] not in {"infra_error", "backpressure"} for call in calls)
        injected = any("create_fail" in call.get("injected", ()) for call in calls)
        groups[row["step"], uid].append((trace["reward"], trace["response_tokens"], valid, injected))
    require(not traces and len(groups) == 960 and all(len(group) == 4 for group in groups.values()),
            f"{run}: incomplete GRPO groups")
    counts = Counter(groups=len(groups), nonzero_tokens=0, fault_only_tokens=0, fault_only_groups=0,
                     single_valid_tokens=0, injected_only_tokens=0, actor_response_tokens=0)
    for group in groups.values():
        reward_sum = sum(reward for reward, *_ in group)
        valid_rows = [(reward, tokens) for reward, tokens, valid, _ in group if valid]
        counts["actor_response_tokens"] += sum(tokens for _, tokens, *_ in group)
        counts["nonzero_tokens"] += sum(tokens for reward, tokens in valid_rows if 4 * reward != reward_sum)
        valid_rewards = {reward for reward, _ in valid_rows}
        if len(valid_rewards) != 1:
            continue
        (common_reward,) = valid_rewards
        if 4 * common_reward == reward_sum:
            continue
        tokens = sum(tokens for _, tokens in valid_rows)
        counts["fault_only_groups"] += 1
        counts["fault_only_tokens"] += tokens
        if len(valid_rows) == 1:
            counts["single_valid_tokens"] += tokens
        if all(injected for reward, _, valid, injected in group if not valid and reward != common_reward):
            counts["injected_only_tokens"] += tokens
    return dict(counts)


def noise_audit(root):
    plan = root / "artifacts/d24/coverage-queue/plan.tsv"
    runs, totals = [], defaultdict(Counter)
    for line in plan.read_text().splitlines():
        tag, policy, rate, seed = line.split()
        if policy != "mask_only":
            continue
        scores = noise_run(root / "artifacts/d3" / tag)
        runs.append({"tag": tag, "rate": int(rate), "seed": int(seed), **scores})
        totals[int(rate)].update(scores)
    require(len(runs) == 9 and set(totals) == {0, 20, 65}, "Unexpected mask_only matrix")
    return {"runs": runs, "pooled_by_rate": {rate: dict(counts) for rate, counts in sorted(totals.items())}}


def calibration_audit(root, tag="d24-difficulty-calibration"):
    dataset = root / "artifacts/d24/difficulty-calibration"
    manifest = json.loads((dataset / "manifest.json").read_text())
    combined = manifest["combined"]
    require(sha256((dataset / combined["path"]).read_bytes()).hexdigest() == combined["sha256"],
            "Combined calibration dataset hash mismatch")
    lookup, all_prompts = {}, set()
    for name, splits in manifest.items():
        if name == "combined":
            continue
        for split, n in (("train", 1024), ("test", 128)):
            entry = splits[split]
            parquet = dataset / entry["path"]
            rows = pq.read_table(parquet).to_pylist()
            require(len(rows) == entry["rows"] == n and sha256(parquet.read_bytes()).hexdigest() == entry["sha256"],
                    f"{parquet}: dataset audit failed")
            for row in rows:
                prompt = row["prompt"][0]["content"]
                require(prompt not in all_prompts, f"Duplicate task in {parquet}")
                all_prompts.add(prompt)
                if split == "test":
                    lookup[prompt] = (name, row["reward_model"]["ground_truth"])
    run = root / "artifacts/d3" / tag
    marker, code, run_id, *_ = (run / "status").read_text().split()
    require((marker, code) == ("EXIT", "0"), "Calibration did not complete")
    log = (run / f"gpu-train-{run_id}.log").read_text()
    require("Training Progress" not in log and "timing_s/step:" not in log, "Training detected during calibration")
    scores = records(run / "validation/0.jsonl")
    traces = {row["key"]: row for row in records(run / "tq_probe.jsonl")}
    require(len(scores) == len(traces) == 2048, "Expected 4 trajectories for each of 512 prompts")
    groups = defaultdict(list)
    for row in scores:
        trace = traces.pop(row["uid"])
        key, sample, output = row["uid"].rsplit("_", 2)
        require(output == "0" and row["step"] == trace["step"] == 0 and trace["partition"] == "val",
                "Unexpected validation trajectory")
        require("fault_assignment" not in trace and not any(c.get("injected") for c in trace["calls"]),
                "Fault injection detected")
        start = row["input"].index("Write and execute a Python program")
        prompt = row["input"][start:].split("\nassistant\n", 1)[0].rstrip()
        name, answer = lookup[prompt]
        require(str(row["gts"]) == answer, "Ground truth mismatch")
        groups[name, key].append((prompt, sample, row, trace["calls"]))
    require(len(groups) == 512 and Counter(group[0][0] for group in groups.values()) == Counter(lookup.keys()),
            "Evaluation prompts do not match manifest")
    by_type = defaultdict(list)
    for (name, _), group in groups.items():
        require({sample for _, sample, _, _ in group} == {"0", "1", "2", "3"}
                and len({prompt for prompt, *_ in group}) == 1 and len(group) == 4,
                "Expected four distinct samples of one prompt")
        by_type[name].append(group)
    result = []
    for name, type_groups in by_type.items():
        samples = [(row, calls) for group in type_groups for _, _, row, calls in group]
        strict = mean(row["strict_correct"] for row, _ in samples)
        tool = mean(bool(calls) for _, calls in samples)
        result.append({
            "type": name, "groups": len(type_groups), "samples": len(samples),
            "strict_correct": strict, "lenient_correct": mean(row["lenient_correct"] for row, _ in samples),
            "reward_mean": mean(row["score"] for row, _ in samples), "tool_call_rate": tool,
            "successful_execution_rate": mean(any(call["status"] == "ok" for call in calls)
                                              for _, calls in samples),
            "strict_format_rate": mean(row["has_strict_format"] for row, _ in samples),
            "call_statuses": dict(Counter(call["status"] for _, calls in samples for call in calls)),
            "mixed_reward_groups": sum(len({row["score"] for _, _, row, _ in group}) > 1 for group in type_groups),
            "mixed_strict_groups": sum(len({row["strict_correct"] for _, _, row, _ in group}) > 1
                                       for group in type_groups),
            "environment_failed": sum(any(call["status"] in {"infra_error", "backpressure"} for call in calls)
                                      for _, calls in samples),
            "passes": 0.30 <= strict <= 0.60 and tool >= 0.90,
        })
    return {"dataset": manifest, "types": sorted(result, key=lambda row: row["type"])}


if __name__ == "__main__":
    root = Path(sys.argv[2])
    audits = {"noise": noise_audit, "calibration": calibration_audit}
    print(json.dumps(audits[sys.argv[1]](root, *sys.argv[3:]), indent=2))
