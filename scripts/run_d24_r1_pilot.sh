#!/usr/bin/env bash
set -euo pipefail

root=$(cd "$(dirname "$0")/.." && pwd)
cd "$root"
out=${1:-"$root/artifacts/d24/r1-pilot"}
tag=${2:-d24-r1-screen-pilot10}
prompts=${3:-10}
run="$root/artifacts/d3/$tag"
trap 'echo "FAILED line=$LINENO" > "$out/STATUS"' ERR

test -s "$out/pilot.parquet"
processes=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)
test -z "$processes"

echo RUNNING > "$out/STATUS"
MAX_RESPONSE_LENGTH=1024 bash scripts/run_d24_tool_eval.sh "$tag" 42 "" \
    "actor_rollout_ref.model.path=$root/models/Qwen3-1.7B-70d244cc" \
    ++data.apply_chat_template_kwargs.enable_thinking=false \
    actor_rollout_ref.actor.fsdp_config.model_dtype=bfloat16 \
    actor_rollout_ref.actor.fsdp_config.param_offload=true \
    actor_rollout_ref.actor.use_kl_loss=false \
    actor_rollout_ref.rollout.multi_turn.format=hermes \
    actor_rollout_ref.rollout.multi_turn.max_assistant_turns=6 \
    actor_rollout_ref.rollout.multi_turn.max_parallel_calls=1 \
    actor_rollout_ref.rollout.val_kwargs.n=4 actor_rollout_ref.rollout.val_kwargs.do_sample=true \
    actor_rollout_ref.rollout.val_kwargs.temperature=1.0 data.val_batch_size=5 \
    "data.val_files=['$out/pilot.parquet']" \
    "reward.custom_reward_function.path=$root/rewards/r1_pilot_numeric.py" "${@:4}"
third_party/verl/.venv/bin/python - "$run" "$out/pilot.parquet" "$prompts" > "$out/summary.json" <<'PY'
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys

import pyarrow.parquet as pq

run = Path(sys.argv[1])
prompts = int(sys.argv[3])
expected = {row["prompt"][0]["content"].split("\n\nQuestion:\n", 1)[1]:
            (row["data_source"], row["reward_model"]["ground_truth"])
            for row in pq.read_table(sys.argv[2]).to_pylist()}
rows = list(map(json.loads, (run / "validation/0.jsonl").read_text().splitlines()))
traces = list(map(json.loads, (run / "tq_probe.jsonl").read_text().splitlines()))
by_key = {row["key"]: row for row in traces}
assert len(rows) == len(traces) == len(by_key) == 4 * prompts
assert {row["uid"] for row in rows} == set(by_key)
assert all(row["step"] == 0 and row["partition"] == "val" and "fault_assignment" not in row
           and not any(call.get("injected") for call in row["calls"]) for row in traces)

groups = defaultdict(list)
calls = []
successes = []
types = defaultdict(Counter)
questions = Counter()
for row in rows:
    group = row["uid"].rsplit("_", 2)[0]
    question = row["input"].split("\n\nQuestion:\n", 1)[1].split("\nassistant\n", 1)[0].rstrip()
    category, answer = expected[question]
    assert answer == row["gts"]
    questions[question] += 1
    events = by_key[row["uid"]]["calls"]
    count = len(events)
    success = sum(call["status"] == "ok" for call in events)
    assert count <= 5
    groups[group].append((question, category, row["score"]))
    calls.append(count)
    successes.append(success)
    types[category].update(responses=1, strict_correct=row["strict_correct"], strict_format=row["has_strict_format"],
                           tool_used=int(count > 0), tool_calls=count, successful_tool_calls=success,
                           responses_with_two_successful_calls=int(success >= 2))
assert len(questions) == len(expected) == len(groups) == prompts and set(questions.values()) == {4}
for group in groups.values():
    assert len(group) == 4 and len({question for question, _, _ in group}) == 1
    types[group[0][1]]["prompts"] += 1
    types[group[0][1]]["groups_with_reward_variation"] += len({reward for _, _, reward in group}) > 1
status = (run / "status").read_text().split()
log = (run / f"gpu-train-{status[2]}.log").read_text()
assert status[:2] == ["EXIT", "0"] and "timing_s/step:" not in log
result = {"prompts": len(groups), "responses": len(rows),
          "strict_correct": sum(row["strict_correct"] for row in rows),
          "strict_format": sum(row["has_strict_format"] for row in rows),
          "tool_used": sum(count > 0 for count in calls),
          "tool_calls": sum(calls),
          "successful_tool_calls": sum(successes),
          "responses_with_two_successful_calls": sum(count >= 2 for count in successes),
          "calls_histogram": dict(sorted(Counter(calls).items())),
          "tool_statuses": dict(Counter(call["status"] for row in traces for call in row["calls"])),
          "tool_errors": dict(Counter(call["error"] for row in traces for call in row["calls"] if call.get("error"))),
          "groups_with_reward_variation": sum(row["groups_with_reward_variation"] for row in types.values()),
          "by_task": dict(sorted(types.items())),
          "environment_failed_responses": sum(any(call["status"] in {"infra_error", "backpressure"}
                                                 for call in row["calls"]) for row in traces)}
print(json.dumps(result, indent=2))
PY
echo AUDITED > "$out/STATUS"
