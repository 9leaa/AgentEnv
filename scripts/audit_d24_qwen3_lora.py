"""Audit Qwen3 LoRA training using the original D24 fault accounting."""

from collections import Counter, defaultdict
import csv
from datetime import datetime
import json
from pathlib import Path
import re
from statistics import mean, median
import sys

import pyarrow.parquet as pq
import torch

from audit_d24_coverage import audit, records, step_metric_lines


def adapter_at(checkpoint_root, step):
    path = checkpoint_root / f"global_step_{step}/actor/model_world_size_1_rank_0.pt"
    adapter = torch.load(path, map_location="cpu", weights_only=True)
    if not adapter or any("lora_" not in key for key in adapter):
        raise ValueError(f"{path}: expected only LoRA parameters")
    return path, adapter


def main(root, tag, steps, prompts, rate, policy):
    run = root / "artifacts/d3" / tag
    summary = audit(run, steps, rate, policy, legacy_validation=False)
    _, _, run_id, day, clock = (run / "status").read_text().split()
    log = (run / f"gpu-train-{run_id}.log").read_text()
    train = {}
    for line in step_metric_lines(log):
        match = re.search(r"step:(\d+) - ", line)
        if match and "timing_s/step:" in line:
            train[int(match[1])] = {
                key: float(value) for key, value in re.findall(r"([\w/]+):([+-]?[\d.]+(?:e[+-]?\d+)?)", line)
            }
    if set(train) != set(range(1, steps + 1)) or any(
            "actor/grad_norm" not in metrics for metrics in train.values()):
        raise ValueError("Missing actor update metrics")

    queue = records(run / "tq_probe.jsonl")
    traces = {(row["step"], row["key"]): row for row in records(run / "advantages.jsonl")}
    valid_rewards = defaultdict(list)
    for row in queue:
        if row["partition"] == "train" and not any(
            call["status"] in {"infra_error", "backpressure"} for call in row["calls"]
        ):
            valid_rewards[row["step"]].append(traces[row["step"], row["key"]]["reward"])
    for step, metrics in train.items():
        summary["steps"][step].update(step_seconds=metrics["timing_s/step"],
                                     eval_seconds=metrics.get("timing_s/testing", 0),
                                     save_seconds=metrics.get("timing_s/save_checkpoint", 0),
                                     grad_norm=metrics["actor/grad_norm"],
                                     pg_clipfrac=metrics["actor/pg_clipfrac"],
                                     entropy=metrics["actor/entropy"],
                                     response_length_mean=metrics["response_length/mean"],
                                     response_length_clip_ratio=metrics["response_length/clip_ratio"],
                                     valid_trajectories=len(valid_rewards[step]),
                                     valid_reward_mean=mean(valid_rewards[step]))
        counts = summary["steps"][step]
        counts["min_k_triggers"] = counts["below_k"] if policy == "exclude_min_k" else 0
        counts["mixed_reward_group_rate"] = counts["mixed_reward_groups"] / counts["groups"]
        counts["mixed_valid_reward_group_rate"] = counts["mixed_valid_reward_groups"] / counts["groups"]

    val = [row for row in queue if row["partition"] == "val"]
    val_steps = (0, *range(20, steps, 20), steps)
    if Counter(row["step"] for row in val) != {step: prompts * 4 for step in val_steps} or any(
            "fault_assignment" in row or any(call.get("injected") for call in row["calls"]) for row in val):
        raise ValueError("Incomplete or fault-injected validation")
    heldout_path = root / "artifacts/d24/difficulty-calibration/divisor_count_test.parquet"
    heldout = {row["prompt"][0]["content"]: row["reward_model"]["ground_truth"]
               for row in pq.read_table(heldout_path).to_pylist()}
    summary["validation"] = {}
    prompt_sets = []
    for step in val_steps:
        rows = records(run / "validation" / f"{step}.jsonl")
        observed = Counter()
        for row in rows:
            prompt = row["input"].split("Write and execute a Python program", 1)[-1].split("\nassistant\n", 1)[0]
            prompt = "Write and execute a Python program" + prompt.rstrip()
            if heldout.get(prompt) != row["gts"] or not row["input"].endswith("<think>\n\n</think>\n\n"):
                raise ValueError(f"Step {step}: prompt or non-thinking template mismatch")
            observed[prompt] += 1
        if len(observed) != prompts or set(observed.values()) != {4} or (
            {row["uid"] for row in rows} != {row["key"] for row in val if row["step"] == step}
        ):
            raise ValueError(f"Step {step}: expected {prompts} prompts with four rollouts each")
        prompt_sets.append(set(observed))
        summary["validation"][step] = {metric: mean(row[metric] for row in rows)
                                       for metric in ("score", "strict_correct", "lenient_correct", "has_strict_format")}
    if any(prompts_at_step != prompt_sets[0] for prompts_at_step in prompt_sets[1:]):
        raise ValueError("Evaluation prompts differ across checkpoints")

    ckpt = root / "checkpoints" / f"grpo_d3_{tag}"
    start, initial = adapter_at(ckpt, 0)
    adapter_sizes = {0: start.stat().st_size}
    for step in val_steps[1:]:
        checkpoint, updated = adapter_at(ckpt, step)
        if initial.keys() != updated.keys() or not any(
            not torch.equal(initial[key], updated[key]) for key in initial
        ):
            raise ValueError(f"Adapter did not update by step {step}")
        adapter_sizes[step] = checkpoint.stat().st_size
    summary["adapter"] = {"parameters": sum(t.numel() for t in initial.values()),
                          "initial_bytes": adapter_sizes[0], "final_bytes": adapter_sizes[steps],
                          "bytes_by_step": adapter_sizes}
    with (run / f"nvsmi-{run_id}.csv").open() as stream:
        rows = list(csv.reader(stream))[1:]
    memory = [int(row[2].split()[0]) for row in rows]
    started = datetime.strptime(rows[0][0].strip(), "%Y/%m/%d %H:%M:%S.%f")
    finished = datetime.fromisoformat(f"{day} {clock}")
    summary["wall_seconds"] = (finished - started).total_seconds()
    summary["gpu_peak_mib"] = max(memory)
    summary["median_train_seconds"] = median(row["step_seconds"] - row["save_seconds"]
                                            for row in summary["steps"].values())
    return summary


if __name__ == "__main__":
    root, tag, steps, prompts, rate, policy = sys.argv[1:]
    print(json.dumps(main(Path(root), tag, int(steps), int(prompts), float(rate), policy), indent=2))
