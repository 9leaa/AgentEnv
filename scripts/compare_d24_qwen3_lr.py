"""Compare the two D24 learning-rate pilots on audited, aligned runs."""
import json
from pathlib import Path
from statistics import mean
import sys

import torch
import yaml

from audit_d24_coverage import compare
from audit_d24_qwen3_lora import adapter_at

BASE_TAG = "d24-qwen3-lora-cal-r20"
HIGH_TAG = "d24-qwen3-lora-cal-lr1e5-aligned"


def resolved_config(run):
    _, _, run_id, *_ = (run / "status").read_text().split()
    text = (run / f"config-{run_id}.yaml").read_text()
    config = yaml.safe_load(text[text.index("model_engine: dp"):].replace(run.name, "<run>"))
    lr = config["actor_rollout_ref"]["actor"]["optim"].pop("lr")
    return config, lr


def metrics(summary):
    rows = list(summary["steps"].values())
    valid_sessions = sum(row["valid_trajectories"] for row in rows)
    return {
        "valid_train_reward": sum(row["valid_trajectories"] * row["valid_reward_mean"] for row in rows) / valid_sessions,
        "entropy_mean": mean(row["entropy"] for row in rows),
        "entropy_min": min(row["entropy"] for row in rows),
        "entropy_max": max(row["entropy"] for row in rows),
        "response_length_mean": mean(row["response_length_mean"] for row in rows),
        "response_length_clip_mean": mean(row["response_length_clip_ratio"] for row in rows),
        "pg_clipfrac_max": max(row["pg_clipfrac"] for row in rows),
    }


def main(root):
    low_run, high_run = (root / "artifacts/d3" / tag for tag in (BASE_TAG, HIGH_TAG))
    low_config, low_lr = resolved_config(low_run)
    high_config, high_lr = resolved_config(high_run)
    initial_path = root / "checkpoints" / f"grpo_d3_{BASE_TAG}" / "global_step_0"
    trainer = high_config["trainer"]
    load_config = high_config["actor_rollout_ref"]["actor"]["checkpoint"]
    if trainer["resume_mode"] != "resume_path" or Path(trainer["resume_from_path"]) != initial_path or (
        trainer["del_local_ckpt_after_load"] or load_config["load_contents"] != ["model"]
    ):
        raise ValueError("Expected model-only restore of the baseline step 0 adapter")
    for key in ("resume_mode", "resume_from_path", "del_local_ckpt_after_load"):
        trainer[key] = low_config["trainer"][key]
    load_config["load_contents"] = low_config["actor_rollout_ref"]["actor"]["checkpoint"]["load_contents"]
    if low_config != high_config or (low_lr, high_lr) != (3e-6, 1e-5):
        raise ValueError("Resolved settings differ beyond run identity and expected learning rate")
    checkpoints = root / "checkpoints"
    _, low_initial = adapter_at(checkpoints / f"grpo_d3_{BASE_TAG}", 0)
    _, high_initial = adapter_at(checkpoints / f"grpo_d3_{HIGH_TAG}", 0)
    if low_initial.keys() != high_initial.keys() or any(
        not torch.equal(low_initial[key], high_initial[key]) for key in low_initial
    ):
        raise ValueError("Step 0 adapter parameters differ")
    files = root / "artifacts/d24/qwen3-lora-lr"
    low = json.loads((files / "baseline.json").read_text())
    high = json.loads((files / "calibration.json").read_text())
    deltas = {}
    for metric in ("strict_correct", "lenient_correct", "has_strict_format"):
        change_low = low["validation"]["10"][metric] - low["validation"]["0"][metric]
        change_high = high["validation"]["10"][metric] - high["validation"]["0"][metric]
        deltas[metric] = {"3e-6": change_low, "1e-5": change_high, "high_minus_low": change_high - change_low}
    return {"matched_fault_schedule": compare(low_run, high_run),
            "deltas": deltas, "aggregates": {"3e-6": metrics(low), "1e-5": metrics(high)}}


if __name__ == "__main__":
    print(json.dumps(main(Path(sys.argv[1]).resolve()), indent=2))
