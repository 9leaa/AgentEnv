"""Validate the paired HDD runs and print the D21 results table."""

from collections import defaultdict
import json
from pathlib import Path
import re
from statistics import mean
import sys

from agentenv_bench.fake_llm import pct


def summarize(matrix_dir):
    matrix = Path(matrix_dir)
    expected = {(seed, scene, group) for seed in range(3) for scene in ("nofault", "mixed") for group in "ABC"}
    rows = {}
    workloads = defaultdict(set)
    for summary_path in matrix.glob("*/summary.json"):
        run_dir = summary_path.parent
        match = re.fullmatch(r"([ABC])_hdd_n(\d+)_(nofault|mixed)_s(\d+)", run_dir.name)
        if match is None:
            raise ValueError(f"Unexpected run: {run_dir}")
        group, trajectory_count, scenario, seed = match.groups()
        key = (int(seed), scenario, group)
        if key in rows or key not in expected:
            raise ValueError(f"Unexpected run: {run_dir}")
        summary = json.loads(summary_path.read_text())
        calls = [json.loads(line) for line in (run_dir / "calls.jsonl").open()]
        trajectory_ids = {call["traj_id"] for call in calls}
        bad_ids = {call["traj_id"] for call in calls if call["status"] in {"infra_error", "backpressure"}}
        if (len(calls), len(trajectory_ids), len(trajectory_ids - bad_ids), int(trajectory_count)) != (
            summary["n_calls"], summary["n_traj"], summary["effective_traj"], summary["n_traj"],
        ):
            raise ValueError(f"Raw calls disagree with summary: {run_dir}")
        schedule = (run_dir / "schedule.jsonl").read_bytes()
        plan = (run_dir / "fault_plan.json").read_bytes() if scenario == "mixed" else b""
        workloads[key[:2]].add((schedule, plan, summary["request_timeout"]))
        rows[key] = {**summary, "call_s_p95": pct([call["call_s"] for call in calls], 95)}

    if set(rows) != expected or any(len(variants) != 1 for variants in workloads.values()):
        raise ValueError(f"Missing runs or unmatched workloads: {sorted(expected - set(rows))}")

    def meter(samples, field):
        values = [float(row[field]) for row in samples]
        return f"{mean(values):.3f} [{min(values):.3f}, {max(values):.3f}]"

    print("| 场景 | 组 | 整批墙钟 (s) | 有效轨迹/秒 | 调用 p95 (s) |")
    print("|---|---|---:|---:|---:|")
    for scene in ("nofault", "mixed"):
        for group in "ABC":
            samples = [rows[(seed, scene, group)] for seed in range(3)]
            metrics = " | ".join(meter(samples, field) for field in ("wall_s", "effective_traj_per_s", "call_s_p95"))
            print(f"| {scene} | {group} | {metrics} |")


if __name__ == "__main__":
    summarize(sys.argv[1])
