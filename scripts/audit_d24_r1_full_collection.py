"""Verify the R1 rollouts and count actual calls before offline grading."""

from collections import Counter, defaultdict
import json
from pathlib import Path
import sys

import pyarrow.parquet as pq

from audit_d24_coverage import records


def audit(dataset, run, prompts):
    items = pq.read_table(dataset).to_pylist()
    expected = {row["reward_model"]["ground_truth"]: row["prompt"][0]["content"].split("\n\nQuestion:\n", 1)[1]
                for row in items}
    marker, exit_code, run_id, *_ = (run / "status").read_text().split()
    assert (marker, exit_code) == ("EXIT", "0")
    assert "timing_s/step:" not in (run / f"gpu-train-{run_id}.log").read_text()
    rows = records(run / "validation/0.jsonl")
    val = records(run / "tq_probe.jsonl")
    traces = {row["key"]: row for row in val}
    assert len(rows) == len(val) == len(traces) == 4 * prompts
    assert Counter(row["gts"] for row in rows) == {key: 4 for key in expected}
    stats = defaultdict(Counter)
    for row in rows:
        key = row["gts"]
        assert expected[key] in row["input"], f"Truncated or mismatched input for {key}"
        trace = traces.pop(row["uid"])
        calls = trace["calls"]
        assert trace["step"] == 0 and trace["partition"] == "val" and "fault_assignment" not in trace
        assert len(calls) <= 5 and not any(call.get("injected") for call in calls)
        counts = stats[key.rsplit(":", 1)[0]]
        counts.update(responses=1, tool_used=bool(calls), total_calls=len(calls),
                      environment_failed=any(call["status"] in {"infra_error", "backpressure"} for call in calls))
    assert not traces
    return {"prompts": prompts, "responses": len(rows), "by_task": stats}


if __name__ == "__main__":
    print(json.dumps(audit(Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3])), indent=2))
