"""Preflight, pair-audit and summarize the 13 Qwen3 LoRA runs."""

from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean, stdev
import sys

import pyarrow.parquet as pq
import torch

from audit_d24_calibration import noise_run, require
from audit_d24_coverage import compare
from audit_d24_qwen3_lora import adapter_at
from compare_d24_qwen3_lr import resolved_config


MILESTONES = ("0", "20", "40", "60")
METRICS = ("strict_correct", "lenient_correct", "has_strict_format")


def read_json(path):
    return json.loads(path.read_text())


def output_dir(root):
    return root / "artifacts/d24/qwen3-formal"


def plan_rows(root):
    return [tuple(line.split("\t")) for line in (output_dir(root) / "plan.tsv").read_text().splitlines()]


def preflight(root):
    plan = plan_rows(root)
    expected = {(policy, "20", str(seed)) for seed in range(42, 47)
                for policy in ("mask_only", "exclude_min_k")}
    expected.update(("mask_only", "0", str(seed)) for seed in range(42, 45))
    require(len(plan) == 13 and {(policy, rate, seed) for _, policy, rate, seed, _ in plan} == expected,
            "Unexpected matrix")
    seen, anchors = set(), {}
    pilot = "d24-qwen3-lora-cal-r20"
    for tag, policy, rate, seed, anchor in plan:
        require(tag == f"d24-qwen3-formal-{policy}-r{rate}-s{seed}" and tag not in seen, "Invalid run tag")
        require(anchor == anchors.setdefault(seed, anchor) and (anchor in seen or anchor in {pilot, tag}),
                f"{tag}: initialization must use an earlier run, the pilot, or the run itself")
        seen.add(tag)
    data = root / "artifacts/d24/difficulty-calibration"
    manifest = read_json(data / "manifest.json")["divisor_count"]
    prompts = set()
    for split, count in (("train", 1024), ("test", 128)):
        path = data / f"divisor_count_{split}.parquet"
        require(sha256(path.read_bytes()).hexdigest() == manifest[split]["sha256"], f"{path}: SHA-256 mismatch")
        rows = pq.read_table(path, columns=["prompt"])["prompt"].to_pylist()
        current = {row[0]["content"] for row in rows}
        require(len(rows) == len(current) == count and not (current & prompts), f"{path}: invalid split")
        prompts.update(current)
    require("VERIFIED ALL" in (root / "artifacts/d24/qwen3-calibration/download.log").read_text(),
            "Model hash check missing")
    _, initial = adapter_at(root / f"checkpoints/grpo_d3_{pilot}", 0)
    require(len(initial) == 392 and all(tensor.count_nonzero().item() == 0 for key, tensor in initial.items()
                                       if "lora_B" in key), "Unexpected pilot step-0 adapter")
    return {"runs": len(plan), "dataset": manifest, "pilot_tensors": len(initial)}


def accept(root, tag):
    plan = plan_rows(root)
    _, policy, rate, seed, anchor = next(row for row in plan if row[0] == tag)
    run = root / "artifacts/d3" / tag
    config, learning_rate = resolved_config(run)
    actor = config["actor_rollout_ref"]
    model = actor["model"]
    require(learning_rate == 1e-5 and model["lora_rank"] == 16 and model["lora_alpha"] == 32
            and set(model["target_modules"]) == {"q_proj", "k_proj", "v_proj", "o_proj", "gate_proj",
                                                  "up_proj", "down_proj"}
            and config["data"]["apply_chat_template_kwargs"]["enable_thinking"] is False
            and config["trainer"]["total_training_steps"] == 60 and config["data"]["seed"] == int(seed)
            and config["algorithm"]["grpo_failure_policy"] == policy and config["algorithm"]["grpo_min_k"] == 2,
            f"{tag}: resolved training configuration differs")
    _, initial = adapter_at(root / f"checkpoints/grpo_d3_{tag}", 0)
    _, expected = adapter_at(root / f"checkpoints/grpo_d3_{anchor}", 0)
    require(initial.keys() == expected.keys() and all(torch.equal(initial[key], expected[key]) for key in initial),
            f"{tag}: step 0 adapter differs from {anchor}")
    result = {"tag": tag, "seed": int(seed), "rate": int(rate), "policy": policy,
              "initial_source": anchor, "identical_initial_tensors": len(initial)}
    if rate == "20":
        other = next(row[0] for row in plan if row[2:4] == (rate, seed) and row[1] != policy)
        if (output_dir(root) / f"{other}.pair.json").is_file():
            result["fault_schedule"] = {"with": other, **compare(root / "artifacts/d3" / other, run)}
    if policy == "mask_only":
        result["observed_noise"] = noise_run(run)
    return result


def report(root):
    out = output_dir(root)
    audit_by_group = defaultdict(list)
    audit_by_run = {}
    pair_audits, noise = [], defaultdict(Counter)
    for tag, policy, rate, seed, _ in plan_rows(root):
        audit = read_json(out / f"{tag}.audit.json")
        accepted = read_json(out / f"{tag}.pair.json")
        audit_by_run[rate, policy, seed] = audit
        audit_by_group[rate, policy].append(audit)
        pair_audits.append(accepted)
        if "observed_noise" in accepted:
            noise[rate].update(accepted["observed_noise"])
    verified_pairs = {
        frozenset((row["tag"], row["fault_schedule"]["with"]))
        for row in pair_audits if "fault_schedule" in row
    }
    expected_pairs = {
        frozenset(f"d24-qwen3-formal-{policy}-r20-s{seed}" for policy in ("mask_only", "exclude_min_k"))
        for seed in range(42, 47)
    }
    require(verified_pairs == expected_pairs, "Expected five verified fault-schedule pairs")

    groups = []
    for (rate, policy), audits in sorted(audit_by_group.items()):
        val = {step: {metric: {"mean": mean(run["validation"][step][metric] for run in audits),
                              "seed_sd": stdev(run["validation"][step][metric] for run in audits),
                              "seed_min": min(run["validation"][step][metric] for run in audits),
                              "seed_max": max(run["validation"][step][metric] for run in audits),
                              "mean_change": mean(run["validation"][step][metric] - run["validation"]["0"][metric]
                                                  for run in audits)}
                      for metric in METRICS} for step in MILESTONES}
        curves = {step: {key: mean(run["steps"][step][key] for run in audits)
                         for key in ("valid_reward_mean", "mixed_reward_group_rate", "mixed_valid_reward_group_rate",
                                     "valid_all_full_reward_groups", "min_k_triggers")}
                  for step in map(str, range(1, 61))}
        groups.append({"rate": int(rate), "policy": policy, "runs": len(audits), "validation": val, "curves": curves})

    deltas = {}
    for step in MILESTONES[1:]:
        pairs = []
        for seed in map(str, range(42, 47)):
            mask = audit_by_run["20", "mask_only", seed]["validation"]
            exclude = audit_by_run["20", "exclude_min_k", seed]["validation"]
            pairs.append({"seed": int(seed), **{
                metric: {"endpoint": exclude[step][metric] - mask[step][metric],
                         "baseline_adjusted": ((exclude[step][metric] - exclude["0"][metric])
                                               - (mask[step][metric] - mask["0"][metric]))}
                for metric in METRICS}})
        deltas[step] = {"by_seed": pairs, "means": {
            metric: {key: mean(pair[metric][key] for pair in pairs) for key in ("endpoint", "baseline_adjusted")}
            for metric in METRICS}}
    for counts in noise.values():
        counts["noise_fraction"] = counts["fault_only_tokens"] / counts["nonzero_tokens"] if counts["nonzero_tokens"] else None
    return {"groups": groups, "paired_differences": deltas, "pair_audits": pair_audits,
            "mask_only_noise_support": noise}


if __name__ == "__main__":
    mode, workspace, *args = sys.argv[1:]
    action = {"--preflight": preflight, "--accept": accept, "--report": report}[mode]
    print(json.dumps(action(Path(workspace).resolve(), *args), indent=2))
