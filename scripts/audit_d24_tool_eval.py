"""Audit the held-out D24 evaluation against its dataset and original runs."""

from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean, stdev
import sys

import pyarrow.parquet as pq

METRICS = ("score", "strict_correct", "lenient_correct")


def records(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def audit_run(run, step, expected, checkpoint):
    marker, code, run_id, *_ = (run / "status").read_text().split()
    require((marker, code) == ("EXIT", "0"), f"{run}: evaluation did not exit successfully")
    log = (run / f"gpu-train-{run_id}.log").read_text()
    require("Training Progress" not in log and "timing_s/step:" not in log, f"{run}: training detected")
    if step:
        require(f"Resuming from {checkpoint}, setting global step to {step}" in log,
                f"{run}: expected checkpoint missing from log")
        require(f"Loaded model from {checkpoint / 'actor/model_world_size_1_rank_0.pt'}" in log,
                f"{run}: actor weights were not loaded from the checkpoint")
    require({path.name for path in (run / "validation").glob("*.jsonl")} == {f"{step}.jsonl"},
            f"{run}: unexpected validation steps")
    scores = records(run / "validation" / f"{step}.jsonl")
    traces = records(run / "tq_probe.jsonl")
    require(Counter(row["gts"] for row in scores) == Counter(expected.keys()) and all(
        expected[row["gts"]] in row["input"] and row["step"] == step for row in scores
    ), f"{run}: validation examples differ from held-out set")
    require(len(traces) == len(scores) and len({row["uid"] for row in scores}) == len(scores)
            and {row["key"] for row in traces} == {row["uid"] for row in scores},
            f"{run}: traces do not match generations")
    require(all(
        row["partition"] == "val" and row["step"] == step and "fault_assignment" not in row
        and not any(call.get("injected") for call in row["calls"]) for row in traces
    ), f"{run}: unexpected rollout partition, step or injected fault")
    return {
        **{metric: mean(row[metric] for row in scores) for metric in METRICS},
        "tool_used": sum(bool(row["calls"]) for row in traces),
        "tool_status": dict(Counter(call["status"] for row in traces for call in row["calls"])),
        "environment_failed": sum(any(call["status"] in {"infra_error", "backpressure"}
                                      for call in row["calls"]) for row in traces),
    }


def main(root):
    artifacts = root / "artifacts"
    evaluation_file = artifacts / "d24/modular_eval_128.parquet"
    train_file = artifacts / "d24/gsm8k_tool_modular_1024.parquet"
    expected = {row["reward_model"]["ground_truth"]: row["prompt"][0]["content"]
                for row in pq.read_table(evaluation_file).to_pylist()}
    training = {row[0]["content"] for row in pq.read_table(train_file, columns=["prompt"])["prompt"].to_pylist()}
    require(len(expected) == len(set(expected.values())) == 128 and len(training) == 1024
            and not training.intersection(expected.values()), "Training and evaluation split failed inspection")
    plan = artifacts / "d24/modular-eval/plan.tsv"
    coverage = artifacts / "d24/coverage-queue"
    training_plan = [line.split("\t") for line in (coverage / "plan.tsv").read_text().splitlines()]
    expected_plan = [["d24-modular-eval-base" if seed == 42 else f"d24-modular-eval-base-s{seed}",
                      "base", "-", str(seed), "0"] for seed in (42, 43, 44)]
    expected_plan += [[f"d24-modular-eval-{tag}", policy, rate, seed, "60"]
                      for tag, policy, rate, seed in training_plan]
    plan_rows = [line.split("\t") for line in plan.read_text().splitlines()]
    require(plan_rows == expected_plan and len(plan_rows) == 18, "Unexpected evaluation matrix")

    runs = []
    for tag, policy, rate, seed, step in plan_rows:
        original_tag = tag.removeprefix("d24-modular-eval-")
        checkpoint = root / "checkpoints" / f"grpo_d3_{original_tag}" / "global_step_60"
        result = audit_run(artifacts / "d3" / tag, int(step), expected, checkpoint)
        runs.append({"tag": tag, "policy": policy, "rate": rate, "seed": int(seed), "step": int(step), **result})

    index = {(run["rate"], run["policy"], run["seed"]): run for run in runs}
    groups = []
    for rate, policy in dict.fromkeys((run["rate"], run["policy"]) for run in runs):
        cohort = [index[rate, policy, seed] for seed in (42, 43, 44)]
        groups.append({"rate": rate, "policy": policy, **{
            metric: {
                "mean": mean(run[metric] for run in cohort),
                "seed_sd": stdev(run[metric] for run in cohort),
                "mean_change_from_base": mean(run[metric] - index["-", "base", run["seed"]][metric]
                                              for run in cohort),
            } for metric in METRICS
        }})
    pairs = []
    for rate in ("20", "65"):
        for seed in (42, 43, 44):
            mask = index[rate, "mask_only", seed]
            exclude = index[rate, "exclude_min_k", seed]
            base = index["-", "base", seed]
            pairs.append({"rate": rate, "seed": seed,
                          "endpoint_exclude_minus_mask": {metric: exclude[metric] - mask[metric] for metric in METRICS},
                          "change_mask": {metric: mask[metric] - base[metric] for metric in METRICS},
                          "change_exclude": {metric: exclude[metric] - base[metric] for metric in METRICS}})
    gsm8k = []
    for original_tag, policy, rate, seed in training_plan:
        validation = json.loads((coverage / f"{original_tag}.audit.json").read_text())["validation"]
        gsm8k.append({"rate": rate, "policy": policy, "seed": int(seed),
                      "start_score": validation["0"]["score"], "end_score": validation["60"]["score"]})
    return {
        "dataset_sha256": sha256(evaluation_file.read_bytes()).hexdigest(),
        "prompts": len(expected), "runs": runs, "groups": groups, "pairs": pairs, "gsm8k": gsm8k,
    }


def write_report(result, path):
    runs, groups, pairs, gsm8k = (result[key] for key in ("runs", "groups", "pairs", "gsm8k"))
    total = len(runs) * result["prompts"]
    failed = sum(run["environment_failed"] for run in runs)
    used_tool = sum(run["tool_used"] for run in runs)
    lines = [
        "# D24 模幂同域补评",
        "",
        "使用 Qwen2.5-0.5B-Instruct，在训练集同分布的 128 道独立模幂题上做贪心解码。"
        "训练和评估题重叠为 0。评估集生成种子为 20241125。",
        "",
        f"通过审计 {len(runs)}/18 个评估，共 {total} 条轨迹。"
        f"其中 {used_tool} 条调用了工具，故障注入为 0，自然环境失败为 {failed} 条。",
        "起点是原始基座的三次评估，终点使用 15 个现存的 step 60 checkpoint。"
        "训练结束后仅保留了 step 60 权重，step 20/40 没有同域结果。评估期间训练步数为 0。",
        "",
        "## 三种子平均表现",
        "",
        "奖励为严格正确 1、仅宽松正确 0.5、错误 0。Δ 基座按同评估种子计算，单位为百分点。",
        "",
        "| 训练故障配置 | 策略 | 奖励 | 严格正确率 | 宽松正确率 | 奖励 Δ 基座 | 奖励种子 SD |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for group in groups:
        label = "基座" if group["rate"] == "-" else group["rate"] + "%"
        score = group["score"]
        lines.append(f"| {label} | {group['policy']} | {score['mean']:.2%} | "
                     f"{group['strict_correct']['mean']:.2%} | {group['lenient_correct']['mean']:.2%} | "
                     f"{100 * score['mean_change_from_base']:+.2f} | {100 * score['seed_sd']:.2f} |")

    lines += [
        "",
        "## 同种子差异",
        "",
        "正值表示排除模式得分更高。两种策略以同一个基座分数为起点，因此基座校正后的策略差等于终点策略差。",
        "",
        "| 训练故障配置 | 种子 | mask_only Δ 基座 | exclude_min_k Δ 基座 | 终点奖励差 | 终点严格正确率差 | 终点宽松正确率差 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for pair in pairs:
        diff = pair["endpoint_exclude_minus_mask"]
        lines.append(f"| {pair['rate']}% | {pair['seed']} | {100 * pair['change_mask']['score']:+.2f} | "
                     f"{100 * pair['change_exclude']['score']:+.2f} | {100 * diff['score']:+.2f} | "
                     f"{100 * diff['strict_correct']:+.2f} | {100 * diff['lenient_correct']:+.2f} |")
    zero = [run["score"] for run in runs if run["rate"] == "0"]
    lines.append("")
    lines.append(f"0% 对照的终点奖励范围为 {min(zero):.2%}–{max(zero):.2%}，种子 SD 为 {100 * stdev(zero):.2f} 个百分点。")
    for rate in ("20", "65"):
        diffs = [pair["endpoint_exclude_minus_mask"]["score"] for pair in pairs if pair["rate"] == rate]
        lines.append(f"{rate}% 配置的平均终点奖励差为 {100 * mean(diffs):+.2f} 个百分点，"
                     f"排除模式 {sum(diff > 0 for diff in diffs)} 胜、{sum(diff == 0 for diff in diffs)} 平、"
                     f"{sum(diff < 0 for diff in diffs)} 负。")
    lines += [
        "20% 为主对照，65% 为压力测试。种子数为 3，差异和 0% 对照的波动仅作描述。",
        "",
        "## GSM8K 迁移评估",
        "",
        "下表复用原实验固定的 128 道 GSM8K 题，与模幂同域评估独立判读。",
        "",
        "| 训练故障配置 | mask_only 终点奖励 | exclude_min_k 终点奖励 | 终点奖励差 | 起点校正后差值 |",
        "|---|---:|---:|---:|---:|",
    ]
    for rate in ("0", "20", "65"):
        mask = [run for run in gsm8k if run["rate"] == rate and run["policy"] == "mask_only"]
        exclude = [run for run in gsm8k if run["rate"] == rate and run["policy"] == "exclude_min_k"]
        mask_end = mean(run["end_score"] for run in mask)
        if not exclude:
            lines.append(f"| {rate}% | {mask_end:.2%} | — | — | — |")
            continue
        exclude_end = mean(run["end_score"] for run in exclude)
        adjusted = mean(run["end_score"] - run["start_score"] for run in exclude) - mean(
            run["end_score"] - run["start_score"] for run in mask
        )
        lines.append(f"| {rate}% | {mask_end:.2%} | {exclude_end:.2%} | "
                     f"{100 * (exclude_end - mask_end):+.2f} | {100 * adjusted:+.2f} |")
    lines += [
        "",
        "## 复核入口",
        "",
        f"- 406 评估集 `artifacts/d24/modular_eval_128.parquet`，SHA-256 `{result['dataset_sha256']}`",
        "- 评估矩阵和汇总 `artifacts/d24/modular-eval/{plan.tsv,summary.json}`",
        "- 逐条生成和工具轨迹 `artifacts/d3/d24-modular-eval-*/{validation,tq_probe.jsonl}`",
        "- 原训练审计 `artifacts/d24/coverage-queue/*.audit.json`",
    ]
    path.write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    result = main(Path(sys.argv[1]).resolve())
    if len(sys.argv) > 2:
        write_report(result, Path(sys.argv[2]))
    print(json.dumps(result, indent=2))
