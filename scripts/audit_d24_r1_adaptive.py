"""Summarize checkpoint evaluations and build the next adaptive training stage."""
from collections import Counter, defaultdict
import sys

import pyarrow.parquet as pq

from audit_d24_coverage import records
from stage_d24_r1_adaptive import DATA, ROOT, load_json, stream_schedule, write_json, write_parquet


def validation(run, step, fixed, probe):
    rows = records(run / f"validation/{step}.jsonl")
    traces = {r["key"]: r for r in records(run / "tq_probe.jsonl") if r["partition"] == "val" and r["step"] == step}
    assert len(rows) == len(traces) == 4 * (len(fixed) + len(probe)), (step, len(rows), len(traces))
    groups = defaultdict(list)
    call_histogram = Counter()
    for row in rows:
        trace = traces[row["uid"]]
        calls = trace["calls"]
        assert not any(call.get("injected") for call in calls)
        assert row["strict_correct"] in (0, 1)
        assert row["score"] == row["strict_correct"]
        groups[row["gts"]].append(int(row["strict_correct"]))
        call_histogram[len(calls)] += 1
    assert groups.keys() == fixed | probe and all(len(scores) == 4 for scores in groups.values())

    def summarize(ids):
        groups_in_set = [groups[key] for key in ids]
        return {
            "questions": len(ids),
            "strict_correct_rate": sum(map(sum, groups_in_set)) / (4 * len(ids)),
            "mixed_group_rate": sum(0 < sum(g) < 4 for g in groups_in_set) / len(ids),
        }

    summary = {
        "fixed": summarize(fixed),
        "fixed_by_category": {category: summarize({key for key in fixed if key.rsplit(":", 1)[0] == category})
                              for category in sorted({key.rsplit(":", 1)[0] for key in fixed})},
        "call_histogram": dict(sorted(call_histogram.items())),
    }
    if probe:
        summary["probe"] = summarize(probe)
    return {key: sum(scores) for key, scores in groups.items()}, summary


def audit_stage1(run):
    manifest = load_json(DATA / "manifest.json")
    fixed = set(manifest["fixed_eval_ids"])
    probe = set(manifest["probe_ids"])
    snapshots = {}
    admitted = {}
    for step in (0, 20, 40, 60):
        correct, summary = validation(run, step, fixed, probe)
        if step == 0:
            baseline = correct
        else:
            for key in sorted(probe):
                if baseline[key] == 0 and 0 < correct[key] < 4 and key not in admitted:
                    admitted[key] = {"step": step, "correct_out_of_four": correct[key]}
        snapshots[step] = summary
        snapshots[step]["correct_counts_by_prompt"] = correct
    scores = {step: item["fixed"]["strict_correct_rate"] for step, item in snapshots.items()}
    continued_by = []
    if scores[60] > max(scores[0], scores[40]):
        continued_by.append("fixed_strict_score_improved_at_step_60")
    if len(admitted) >= 8:
        continued_by.append("at_least_8_new_mixed_probe_prompts")
    pool = pq.read_table(DATA / "train_pool.parquet").to_pylist()
    probe_rows = pq.read_table(DATA / "probe.parquet").to_pylist()
    additions = [row for row in probe_rows if row["reward_model"]["ground_truth"] in admitted]
    assert len(additions) == len(admitted)
    decision = {"continuation_reasons": continued_by, "admitted": admitted, "snapshots": snapshots}
    if continued_by:
        decision["stage2"] = write_parquet("stage2", stream_schedule(pool + additions))
        validation_rows = pq.read_table(DATA / "validation.parquet").to_pylist()
        fixed_rows = [row for row in validation_rows if row["reward_model"]["ground_truth"] in fixed]
        decision["fixed_validation"] = write_parquet("fixed_validation", fixed_rows)
    write_json(DATA / "stage1-report.json", decision)
    print("CONTINUE" if continued_by else "STOP_AT_60")


def audit_stage2(run):
    manifest = load_json(DATA / "manifest.json")
    fixed = set(manifest["fixed_eval_ids"])
    report = {step: validation(run, step, fixed, set())[1] for step in (80, 100, 120)}
    write_json(DATA / "stage2-report.json", report)


if __name__ == "__main__":
    run = ROOT / "artifacts/d3" / sys.argv[2]
    {"stage1": audit_stage1, "stage2": audit_stage2}[sys.argv[1]](run)
